"""Flogcut - vehicle photo background removal and branding.

Run:  python app.py    then open http://localhost:5000
"""
import io, os, json, uuid, sqlite3, threading, queue, zipfile, base64, time
from datetime import datetime
from flask import (Flask, render_template, request, redirect, url_for, jsonify,
                   send_file, send_from_directory, abort, g, flash, session)
from datetime import timedelta
from werkzeug.security import generate_password_hash, check_password_hash
import secrets
from PIL import Image, ImageOps
import engine
import numpy as np
import plates as plate_tools

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
DIRS = {k: os.path.join(DATA, k) for k in ("originals", "masks", "renders", "backgrounds", "branding")}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)
DB = os.path.join(DATA, "studio.db")

app = Flask(__name__)
_key_file = os.path.join(DATA, "secret.key")
if not os.path.exists(_key_file):
    with open(_key_file, "w") as fh:
        fh.write(secrets.token_hex(32))
app.secret_key = open(_key_file).read().strip()
app.permanent_session_lifetime = timedelta(days=30)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

DEFAULTS = {
    "default_cut": "full", "default_crop": "1", "download_format": "jpg",
    "logo_file": "", "logo_on": "1", "logo_pos": "tr", "logo_size": "0.12",
    "active_bg": "", "company": "Motorflog Ltd",
    "default_shadow": "1.0", "default_shadow_size": "1.0", "output_size": "high",
    "default_pitch": "0", "default_yaw": "0", "default_roll": "0", "plate_rear": "white",
}


# ------------------------------------------------------------------ database

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def _close(_):
    d = g.pop("db", None)
    if d:
        d.close()


def raw_db():
    c = sqlite3.connect(DB, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    c = raw_db()
    c.executescript("""
    CREATE TABLE IF NOT EXISTS adverts(id INTEGER PRIMARY KEY, label TEXT, created TEXT,
        cut TEXT, crop INTEGER, background_id INTEGER);
    CREATE TABLE IF NOT EXISTS images(id INTEGER PRIMARY KEY, advert_id INTEGER, file TEXT,
        status TEXT, settings TEXT, error TEXT, position INTEGER);
    CREATE TABLE IF NOT EXISTS backgrounds(id INTEGER PRIMARY KEY, name TEXT, file TEXT,
        category TEXT, builtin INTEGER);
    CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY, v TEXT);
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE COLLATE NOCASE,
        name TEXT, pw_hash TEXT, is_admin INTEGER DEFAULT 0, active INTEGER DEFAULT 1, created TEXT);
    """)
    cols = [r[1] for r in c.execute("PRAGMA table_info(adverts)")]
    if "created_by" not in cols:
        c.execute("ALTER TABLE adverts ADD COLUMN created_by TEXT")
    for k, v in DEFAULTS.items():
        c.execute("INSERT OR IGNORE INTO settings VALUES(?,?)", (k, v))
    if not c.execute("SELECT 1 FROM backgrounds LIMIT 1").fetchone():
        for name, path in engine.make_builtin_backgrounds(DIRS["backgrounds"]):
            c.execute("INSERT INTO backgrounds(name,file,category,builtin) VALUES(?,?,?,1)",
                      (name, os.path.basename(path), "Studio"))
        first = c.execute("SELECT id FROM backgrounds ORDER BY id LIMIT 1").fetchone()[0]
        c.execute("UPDATE settings SET v=? WHERE k='active_bg'", (str(first),))
    # anything left mid-process when the app stopped goes back in the queue
    c.execute("UPDATE images SET status='queued' WHERE status='processing'")
    c.commit()
    c.close()


def get_settings(c=None):
    c = c or db()
    return {r["k"]: r["v"] for r in c.execute("SELECT k,v FROM settings")}


def set_setting(k, v):
    db().execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (k, str(v)))
    db().commit()


# ------------------------------------------------------------------ rendering

def load_logo(st):
    if st.get("logo_on") != "1" or not st.get("logo_file"):
        return None
    p = os.path.join(DIRS["branding"], st["logo_file"])
    return Image.open(p).convert("RGBA") if os.path.exists(p) else None


def background_for(c, advert, settings):
    bid = settings.get("background_id") or (advert["background_id"] if advert else None) \
        or get_settings(c).get("active_bg")
    if bid == "transparent":
        return None
    row = c.execute("SELECT file FROM backgrounds WHERE id=?", (bid,)).fetchone() if bid else None
    if not row:
        row = c.execute("SELECT file FROM backgrounds ORDER BY id LIMIT 1").fetchone()
    return Image.open(os.path.join(DIRS["backgrounds"], row["file"])) if row else None


def render_image(c, img_row):
    s = json.loads(img_row["settings"] or "{}")
    adv = c.execute("SELECT * FROM adverts WHERE id=?", (img_row["advert_id"],)).fetchone()
    st = get_settings(c)
    s.setdefault("logo_pos", st["logo_pos"])
    s["logo_size"] = float(st.get("logo_size", 0.12))
    s["output_size"] = st.get("output_size", "high")
    s["plate_logo"] = os.path.join(DIRS["branding"], st["logo_file"]) if st.get("logo_file") else None
    orig = Image.open(os.path.join(DIRS["originals"], img_row["file"]))
    mask = Image.open(os.path.join(DIRS["masks"], mask_name(img_row["file"]))).convert("L")
    bg = background_for(c, adv, s)
    s["transparent"] = bg is None
    out = engine.compose(orig, mask, s, bg, load_logo(st))
    base = os.path.join(DIRS["renders"], os.path.splitext(img_row["file"])[0])
    if out.mode == "RGBA":
        out.save(base + ".png")
        if os.path.exists(base + ".jpg"):
            os.remove(base + ".jpg")
    else:
        out.save(base + ".jpg", quality=95, subsampling=0)
        out.save(base + ".png") if st.get("download_format") == "png" else None
    return out


def mask_name(f):
    return os.path.splitext(f)[0] + ".png"


def render_path(file):
    base = os.path.join(DIRS["renders"], os.path.splitext(file)[0])
    for ext in (".jpg", ".png"):
        if os.path.exists(base + ext):
            return base + ext
    return None


# ------------------------------------------------------------ background worker

jobs = queue.Queue()


def worker():
    while True:
        image_id = jobs.get()
        c = raw_db()
        try:
            row = c.execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()
            if not row:
                continue
            c.execute("UPDATE images SET status='processing' WHERE id=?", (image_id,))
            c.commit()
            orig = ImageOps.exif_transpose(Image.open(os.path.join(DIRS["originals"], row["file"])))
            m = engine.make_mask(orig)
            Image.fromarray(m).save(os.path.join(DIRS["masks"], mask_name(row["file"])))
            render_image(c, row)
            c.execute("UPDATE images SET status='done', error=NULL WHERE id=?", (image_id,))
            c.execute("UPDATE settings SET v=CAST(v AS INTEGER)+1 WHERE k='images_processed'")
            c.commit()
        except Exception as e:  # keep the worker alive
            c.execute("UPDATE images SET status='error', error=? WHERE id=?", (str(e)[:500], image_id))
            c.commit()
        finally:
            c.close()
            jobs.task_done()


def requeue_pending():
    c = raw_db()
    for r in c.execute("SELECT id FROM images WHERE status='queued' ORDER BY id"):
        jobs.put(r["id"])
    c.close()


# ---------------------------------------------------------------------- pages

# ------------------------------------------------------------------- logins

OPEN_ENDPOINTS = {"login", "setup", "static"}


def current_user():
    if "uid" not in session:
        return None
    if "user" not in g:
        g.user = db().execute("SELECT * FROM users WHERE id=? AND active=1", (session["uid"],)).fetchone()
    return g.user


@app.before_request
def require_login():
    if request.endpoint in OPEN_ENDPOINTS:
        return
    if not db().execute("SELECT 1 FROM users LIMIT 1").fetchone():
        return redirect(url_for("setup"))
    if not current_user():
        session.clear()
        if request.path.startswith(("/img/", "/adverts/")) and request.method == "POST":
            return jsonify(error="Please log in again"), 401
        return redirect(url_for("login", next=request.path))


def admin_only():
    u = current_user()
    if not u or not u["is_admin"]:
        abort(403)


@app.route("/setup", methods=["GET", "POST"])
def setup():
    """First run: create the admin account."""
    if db().execute("SELECT 1 FROM users LIMIT 1").fetchone():
        return redirect(url_for("login"))
    err = None
    if request.method == "POST":
        u, n, p = request.form["username"].strip(), request.form.get("name", "").strip(), request.form["password"]
        if len(u) < 2 or len(p) < 8:
            err = "Username needs 2+ characters and password 8+ characters."
        elif p != request.form.get("password2"):
            err = "The passwords don't match."
        else:
            db().execute("INSERT INTO users(username,name,pw_hash,is_admin,created) VALUES(?,?,?,1,?)",
                         (u, n or u, generate_password_hash(p), datetime.now().isoformat(timespec="seconds")))
            db().commit()
            flash("Admin account created. Please log in.")
            return redirect(url_for("login"))
    return render_template("login.html", mode="setup", err=err)


@app.route("/login", methods=["GET", "POST"])
def login():
    err = None
    if request.method == "POST":
        row = db().execute("SELECT * FROM users WHERE username=? AND active=1",
                           (request.form["username"].strip(),)).fetchone()
        if row and check_password_hash(row["pw_hash"], request.form["password"]):
            session.clear()
            session.permanent = True
            session["uid"] = row["id"]
            nxt = request.args.get("next", "/")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
        err = "Wrong username or password."
        time.sleep(0.6)
    return render_template("login.html", mode="login", err=err)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/users", methods=["GET", "POST"])
def users():
    admin_only()
    c = db()
    if request.method == "POST":
        act = request.form.get("action")
        uid = request.form.get("id")
        me = current_user()["id"]
        if act == "add":
            u, p = request.form["username"].strip(), request.form["password"]
            if len(u) < 2 or len(p) < 8:
                flash("Username needs 2+ characters and password 8+ characters.")
            elif c.execute("SELECT 1 FROM users WHERE username=?", (u,)).fetchone():
                flash("That username is already taken.")
            else:
                c.execute("INSERT INTO users(username,name,pw_hash,is_admin,created) VALUES(?,?,?,?,?)",
                          (u, request.form.get("name", "").strip() or u, generate_password_hash(p),
                           1 if request.form.get("is_admin") else 0, datetime.now().isoformat(timespec="seconds")))
                flash(f"User {u} added.")
        elif act == "reset":
            p = request.form.get("password", "")
            if len(p) < 8:
                flash("New password needs 8+ characters.")
            else:
                c.execute("UPDATE users SET pw_hash=? WHERE id=?", (generate_password_hash(p), uid))
                flash("Password changed.")
        elif act in ("disable", "enable", "admin", "unadmin") and str(uid) != str(me):
            col, val = {"disable": ("active", 0), "enable": ("active", 1),
                        "admin": ("is_admin", 1), "unadmin": ("is_admin", 0)}[act]
            c.execute(f"UPDATE users SET {col}=? WHERE id=?", (val, uid))
        elif act == "delete" and str(uid) != str(me):
            c.execute("DELETE FROM users WHERE id=?", (uid,))
            flash("User deleted.")
        c.commit()
        return redirect(url_for("users"))
    return render_template("users.html", rows=c.execute("SELECT * FROM users ORDER BY username").fetchall())


@app.route("/account/password", methods=["POST"])
def change_own_password():
    u = current_user()
    if not check_password_hash(u["pw_hash"], request.form.get("current", "")):
        flash("Current password is wrong.")
    elif len(request.form.get("new", "")) < 8:
        flash("New password needs 8+ characters.")
    else:
        db().execute("UPDATE users SET pw_hash=? WHERE id=?", (generate_password_hash(request.form["new"]), u["id"]))
        db().commit()
        flash("Your password has been changed.")
    return redirect(url_for("settings"))


@app.context_processor
def inject():
    st = get_settings()
    return {"S": st, "model_ok": engine.model_available(), "me": current_user(),
            "nav": request.endpoint, "queued": jobs.qsize()}


def advert_cards(limit=None, offset=0, q=""):
    sql = """SELECT a.*, COUNT(i.id) n,
             SUM(CASE WHEN i.status IN ('queued','processing') THEN 1 ELSE 0 END) pending,
             MIN(i.file) cover FROM adverts a LEFT JOIN images i ON i.advert_id=a.id
             WHERE a.label LIKE ? GROUP BY a.id ORDER BY a.id DESC"""
    args = [f"%{q}%"]
    if limit:
        sql += " LIMIT ? OFFSET ?"
        args += [limit, offset]
    return db().execute(sql, args).fetchall()


@app.route("/")
def dashboard():
    c = db()
    stats = {
        "images": c.execute("SELECT COUNT(*) FROM images WHERE status='done'").fetchone()[0],
        "adverts": c.execute("SELECT COUNT(*) FROM adverts").fetchone()[0],
        "backgrounds": c.execute("SELECT COUNT(*) FROM backgrounds").fetchone()[0],
    }
    return render_template("dashboard.html", stats=stats, adverts=advert_cards(8),
                           backgrounds=backgrounds_list())


@app.route("/adverts")
def adverts():
    page = max(int(request.args.get("page", 1)), 1)
    q = request.args.get("q", "").strip()
    per = 12
    total = db().execute("SELECT COUNT(*) FROM adverts WHERE label LIKE ?", (f"%{q}%",)).fetchone()[0]
    return render_template("adverts.html", adverts=advert_cards(per, (page - 1) * per, q),
                           page=page, pages=max((total + per - 1) // per, 1), total=total, q=q)


@app.route("/adverts/new", methods=["POST"])
def create_advert():
    files = [f for f in request.files.getlist("photos") if f and f.filename]
    if not files:
        flash("Please choose at least one photo.")
        return redirect(request.referrer or url_for("dashboard"))
    c = db()
    label = request.form.get("label", "").strip() or "Untitled Advert"
    cut = request.form.get("cut", "full")
    crop = 1 if request.form.get("crop", "1") == "1" else 0
    bg = request.form.get("background_id") or None
    cur = c.execute("INSERT INTO adverts(label,created,cut,crop,background_id,created_by) VALUES(?,?,?,?,?,?)",
                    (label, datetime.now().isoformat(timespec="seconds"), cut, crop, bg, current_user()["name"]))
    aid = cur.lastrowid
    st = get_settings(c)
    ids = []
    for pos, f in enumerate(files):
        name = f"{uuid.uuid4().hex}.jpg"
        im = ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB")
        im.save(os.path.join(DIRS["originals"], name), quality=95)
        s = {"cut": cut, "crop": bool(crop), "image_type": "exterior", "logo_pos": st["logo_pos"],
             "scale": 1.0, "offset_x": 0, "offset_y": 0, "half_line": 0.55, "shadow": True,
             "shadow_strength": float(st.get("default_shadow", 1)), "shadow_size": float(st.get("default_shadow_size", 1)),
             "pitch": float(st.get("default_pitch", 0)), "yaw": float(st.get("default_yaw", 0)), "roll": float(st.get("default_roll", 0))}
        cur = c.execute("INSERT INTO images(advert_id,file,status,settings,position) VALUES(?,?,?,?,?)",
                        (aid, name, "queued", json.dumps(s), pos))
        ids.append(cur.lastrowid)
    c.commit()
    for i in ids:
        jobs.put(i)
    return redirect(url_for("view_advert", aid=aid))


@app.route("/adverts/<int:aid>")
def view_advert(aid):
    c = db()
    adv = c.execute("SELECT * FROM adverts WHERE id=?", (aid,)).fetchone() or abort(404)
    imgs = c.execute("SELECT * FROM images WHERE advert_id=? ORDER BY position,id", (aid,)).fetchall()
    images = [dict(r, settings=json.loads(r["settings"] or "{}")) for r in imgs]
    return render_template("advert.html", adv=adv, images=images, backgrounds=backgrounds_list())


@app.route("/adverts/<int:aid>/label", methods=["POST"])
def rename_advert(aid):
    db().execute("UPDATE adverts SET label=? WHERE id=?", (request.form.get("label", "Untitled Advert"), aid))
    db().commit()
    return redirect(url_for("view_advert", aid=aid))


@app.route("/adverts/<int:aid>/add", methods=["POST"])
def add_photos(aid):
    c = db()
    adv = c.execute("SELECT * FROM adverts WHERE id=?", (aid,)).fetchone() or abort(404)
    st = get_settings(c)
    start = c.execute("SELECT COALESCE(MAX(position),-1)+1 FROM images WHERE advert_id=?", (aid,)).fetchone()[0]
    ids = []
    for n, f in enumerate(f for f in request.files.getlist("photos") if f and f.filename):
        name = f"{uuid.uuid4().hex}.jpg"
        ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB").save(os.path.join(DIRS["originals"], name), quality=95)
        s = {"cut": adv["cut"], "crop": bool(adv["crop"]), "image_type": "exterior", "logo_pos": st["logo_pos"],
             "scale": 1.0, "offset_x": 0, "offset_y": 0, "half_line": 0.55, "shadow": True,
             "shadow_strength": float(st.get("default_shadow", 1)), "shadow_size": float(st.get("default_shadow_size", 1)),
             "pitch": float(st.get("default_pitch", 0)), "yaw": float(st.get("default_yaw", 0)), "roll": float(st.get("default_roll", 0))}
        ids.append(c.execute("INSERT INTO images(advert_id,file,status,settings,position) VALUES(?,?,?,?,?)",
                             (aid, name, "queued", json.dumps(s), start + n)).lastrowid)
    c.commit()
    for i in ids:
        jobs.put(i)
    return redirect(url_for("view_advert", aid=aid))


@app.route("/adverts/<int:aid>/background", methods=["POST"])
def advert_background(aid):
    """Change the background for every photo in this advert."""
    c = db()
    bid = request.form.get("background_id") or None
    c.execute("UPDATE adverts SET background_id=? WHERE id=?", (bid, aid))
    rows = c.execute("SELECT * FROM images WHERE advert_id=?", (aid,)).fetchall()
    for r in rows:
        s = json.loads(r["settings"]); s.pop("background_id", None)
        c.execute("UPDATE images SET settings=? WHERE id=?", (json.dumps(s), r["id"]))
    c.commit()
    for r in c.execute("SELECT * FROM images WHERE advert_id=? AND status='done'", (aid,)).fetchall():
        render_image(c, r)
    return redirect(url_for("view_advert", aid=aid))


@app.route("/adverts/<int:aid>/status")
def advert_status(aid):
    rows = db().execute("SELECT id,status,error FROM images WHERE advert_id=?", (aid,)).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/adverts/<int:aid>/download")
def download_advert(aid):
    c = db()
    adv = c.execute("SELECT * FROM adverts WHERE id=?", (aid,)).fetchone() or abort(404)
    fmt = request.args.get("fmt") or get_settings(c).get("download_format", "jpg")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        rows = c.execute("SELECT * FROM images WHERE advert_id=? AND status='done' ORDER BY position,id", (aid,))
        for n, r in enumerate(rows, 1):
            p = render_path(r["file"])
            if not p:
                continue
            im = Image.open(p)
            out = io.BytesIO()
            if fmt == "png":
                im.save(out, "PNG"); ext = "png"
            else:
                im.convert("RGB").save(out, "JPEG", quality=95, subsampling=0); ext = "jpg"
            z.writestr(f"{safe(adv['label'])}_{n:02d}.{ext}", out.getvalue())
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name=f"flogcut_{aid}.zip", mimetype="application/zip")


@app.route("/adverts/<int:aid>/delete", methods=["POST"])
def delete_advert(aid):
    c = db()
    for r in c.execute("SELECT file FROM images WHERE advert_id=?", (aid,)).fetchall():
        remove_image_files(r["file"])
    c.execute("DELETE FROM images WHERE advert_id=?", (aid,))
    c.execute("DELETE FROM adverts WHERE id=?", (aid,))
    c.commit()
    return redirect(url_for("adverts"))


def safe(s):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)[:60] or "advert"


def remove_image_files(f):
    for p in (os.path.join(DIRS["originals"], f), os.path.join(DIRS["masks"], mask_name(f)), render_path(f)):
        if p and os.path.exists(p):
            os.remove(p)


# --------------------------------------------------------------- image actions

@app.route("/img/<int:iid>/live")
def image_live(iid):
    """Fast low-res preview while dragging the angle pad (nothing is saved)."""
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    s = json.loads(r["settings"] or "{}")
    for k in ("pitch", "yaw", "roll", "scale", "offset_x", "offset_y"):
        if k in request.args:
            s[k] = float(request.args[k])
    adv = c.execute("SELECT * FROM adverts WHERE id=?", (r["advert_id"],)).fetchone()
    st = get_settings(c)
    s.setdefault("logo_pos", st["logo_pos"])
    s["logo_size"] = float(st.get("logo_size", 0.12))
    s["output_size"] = "preview"
    s["plate_logo"] = os.path.join(DIRS["branding"], st["logo_file"]) if st.get("logo_file") else None
    orig = Image.open(os.path.join(DIRS["originals"], r["file"]))
    full_w = orig.width
    orig.thumbnail((1400, 1400))
    if s.get("plates"):
        f = orig.width / full_w
        s["plates"] = [dict(p, quad=[[x * f, y * f] for x, y in p["quad"]]) for p in s["plates"]]
    mask = Image.open(os.path.join(DIRS["masks"], mask_name(r["file"]))).convert("L").resize(orig.size)
    bg = background_for(c, adv, s)
    s["transparent"] = bg is None
    out = engine.compose(orig, mask, s, bg, load_logo(st)).convert("RGB")
    b = io.BytesIO(); out.save(b, "JPEG", quality=80); b.seek(0)
    resp = send_file(b, mimetype="image/jpeg"); resp.headers["Cache-Control"] = "no-store"
    return resp


# ------------------------------------------------------------ number plates

def _plate_use(colour, st):
    return st.get("plate_rear", "white") if colour == "yellow" else "white"


def auto_plates_for(c, r):
    """Find the plate on one photo; returns how many were covered (0 = none / no plate showing)."""
    s = json.loads(r["settings"] or "{}")
    orig = ImageOps.exif_transpose(Image.open(os.path.join(DIRS["originals"], r["file"]))).convert("RGB")
    mp = os.path.join(DIRS["masks"], mask_name(r["file"]))
    mask = Image.open(mp).convert("L") if os.path.exists(mp) else Image.new("L", orig.size, 255)
    st = get_settings(c)
    found = plate_tools.detect_plates(orig, mask)
    s["plates"] = [dict(quad=plate_tools.refine_quad(orig, p["quad"]).tolist(), use=_plate_use(p["colour"], st)) for p in found]
    s["hide_plate"] = bool(s["plates"])
    c.execute("UPDATE images SET settings=? WHERE id=?", (json.dumps(s), r["id"]))
    c.commit()
    if r["status"] == "done":
        render_image(c, c.execute("SELECT * FROM images WHERE id=?", (r["id"],)).fetchone())
    return len(s["plates"]), s


@app.route("/img/<int:iid>/plates/auto", methods=["POST"])
def plates_auto(iid):
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    n, s = auto_plates_for(c, r)
    return jsonify(found=n, settings=s)


@app.route("/img/<int:iid>/plates/manual", methods=["POST"])
def plates_manual(iid):
    """Corners clicked by the user (original-photo pixels) - snapped to the plate's real edges."""
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    s = json.loads(r["settings"] or "{}")
    j = request.json or {}
    orig = ImageOps.exif_transpose(Image.open(os.path.join(DIRS["originals"], r["file"]))).convert("RGB")
    quad = plate_tools._order(j["quad"])
    if j.get("snap", True):
        quad = plate_tools.refine_quad(orig, quad)
    st = get_settings(c)
    use = j.get("use") or ("white" if j.get("end", "front") == "front" else st.get("plate_rear", "white"))
    s["plates"] = [dict(quad=np.asarray(quad).round(1).tolist(), use=use)]
    s["hide_plate"] = True
    c.execute("UPDATE images SET settings=? WHERE id=?", (json.dumps(s), iid))
    c.commit()
    render_image(c, c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone())
    return jsonify(ok=True, settings=s)


@app.route("/img/<int:iid>/plates/clear", methods=["POST"])
def plates_clear(iid):
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    s = json.loads(r["settings"] or "{}")
    s["plates"], s["hide_plate"] = [], False
    c.execute("UPDATE images SET settings=? WHERE id=?", (json.dumps(s), iid))
    c.commit()
    render_image(c, c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone())
    return jsonify(ok=True, settings=s)


@app.route("/adverts/<int:aid>/plates", methods=["POST"])
def plates_all(aid):
    c = db()
    rows = c.execute("SELECT * FROM images WHERE advert_id=? AND status='done'", (aid,)).fetchall()
    found = sum(1 for r in rows if auto_plates_for(c, r)[0] > 0)
    return jsonify(found=found, total=len(rows))


@app.route("/angle-default", methods=["POST"])
def angle_default():
    j = request.json or {}
    for k in ("pitch", "yaw", "roll"):
        set_setting("default_" + k, float(j.get(k, 0)))
    return jsonify(ok=True)


@app.route("/img/<int:iid>/<kind>")
def image_file(iid, kind):
    r = db().execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    if kind == "original":
        return send_from_directory(DIRS["originals"], r["file"])
    if kind == "mask":
        p = os.path.join(DIRS["masks"], mask_name(r["file"]))
        if not os.path.exists(p):
            abort(404)
        m = Image.open(p).convert("L")
        rgba = Image.new("RGBA", m.size, (255, 255, 255, 0))
        rgba.putalpha(m)
        b = io.BytesIO(); rgba.save(b, "PNG"); b.seek(0)
        return send_file(b, mimetype="image/png")
    p = render_path(r["file"])
    # Re-render if there's no cached image, or the cache predates the current
    # engine code (so a code update shows through on the next view automatically).
    try:
        code_mtime = max(os.path.getmtime(engine.__file__), os.path.getmtime(__file__))
    except OSError:
        code_mtime = 0
    if (not p) or os.path.getmtime(p) < code_mtime:
        render_image(db(), r)
        p = render_path(r["file"])
    if not p:
        abort(404)
    resp = send_file(p)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/cover/<int:aid>")
def cover(aid):
    r = db().execute("SELECT * FROM images WHERE advert_id=? AND status='done' ORDER BY position,id LIMIT 1",
                     (aid,)).fetchone()
    p = render_path(r["file"]) if r else None
    if r:
        try:
            code_mtime = max(os.path.getmtime(engine.__file__), os.path.getmtime(__file__))
        except OSError:
            code_mtime = 0
        if (not p) or os.path.getmtime(p) < code_mtime:
            render_image(db(), r)
            p = render_path(r["file"])
    if not p:
        abort(404)
    im = Image.open(p).convert("RGB"); im.thumbnail((480, 360))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80); b.seek(0)
    resp = send_file(b, mimetype="image/jpeg"); resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/img/<int:iid>/settings", methods=["POST"])
def image_settings(iid):
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    s = json.loads(r["settings"] or "{}")
    for k, v in (request.json or {}).items():
        if k == "hide_plate":
            s[k] = bool(v)
        elif k in ("cut", "image_type", "logo_pos", "background_id", "shadow_style"):
            s[k] = v
        elif k in ("crop", "shadow", "enhance"):
            s[k] = bool(v)
        elif k in ("scale", "offset_x", "offset_y", "half_line", "shadow_strength", "shadow_size", "pitch", "yaw", "roll"):
            s[k] = float(v)
    c.execute("UPDATE images SET settings=? WHERE id=?", (json.dumps(s), iid))
    c.commit()
    if r["status"] == "done":
        render_image(c, c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone())
    return jsonify(ok=True, settings=s, t=time.time())


@app.route("/img/<int:iid>/apply-all", methods=["POST"])
def apply_all(iid):
    """Copy this photo's look (cut, crop, logo position) to every photo in the advert."""
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    src = json.loads(r["settings"])
    for o in c.execute("SELECT * FROM images WHERE advert_id=?", (r["advert_id"],)).fetchall():
        s = json.loads(o["settings"])
        for k in ("cut", "crop", "logo_pos", "shadow", "half_line", "shadow_strength", "shadow_size", "enhance", "shadow_style", "pitch", "yaw", "roll"):
            s[k] = src.get(k, s.get(k))
        c.execute("UPDATE images SET settings=? WHERE id=?", (json.dumps(s), o["id"]))
    c.commit()
    for o in c.execute("SELECT * FROM images WHERE advert_id=? AND status='done'", (r["advert_id"],)).fetchall():
        render_image(c, o)
    return jsonify(ok=True)


@app.route("/img/<int:iid>/mask", methods=["POST"])
def save_mask(iid):
    """Save a touched-up mask from the brush editor (PNG data URL, alpha = keep)."""
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    data = request.json["png"].split(",", 1)[1]
    m = Image.open(io.BytesIO(base64.b64decode(data))).getchannel("A")
    orig = Image.open(os.path.join(DIRS["originals"], r["file"]))
    if m.size != orig.size:
        m = m.resize(orig.size, Image.LANCZOS)
    m.save(os.path.join(DIRS["masks"], mask_name(r["file"])))
    render_image(c, r)
    return jsonify(ok=True)


@app.route("/img/<int:iid>/reprocess", methods=["POST"])
def reprocess(iid):
    db().execute("UPDATE images SET status='queued' WHERE id=?", (iid,))
    db().commit()
    jobs.put(iid)
    return jsonify(ok=True)


@app.route("/img/<int:iid>/delete", methods=["POST"])
def delete_image(iid):
    c = db()
    r = c.execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone() or abort(404)
    remove_image_files(r["file"])
    c.execute("DELETE FROM images WHERE id=?", (iid,))
    c.commit()
    return jsonify(ok=True)


# ----------------------------------------------------------------- backgrounds

def backgrounds_list():
    return db().execute("SELECT * FROM backgrounds ORDER BY builtin DESC, id").fetchall()


@app.route("/backgrounds", methods=["GET", "POST"])
def backgrounds():
    c = db()
    if request.method == "POST":
        cat = request.form.get("category", "Custom")
        for f in request.files.getlist("files"):
            if not f or not f.filename:
                continue
            name = f"{uuid.uuid4().hex}.jpg"
            im = ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB")
            im.save(os.path.join(DIRS["backgrounds"], name), quality=93)
            label = request.form.get("name") or os.path.splitext(f.filename)[0]
            c.execute("INSERT INTO backgrounds(name,file,category,builtin) VALUES(?,?,?,0)", (label, name, cat))
        c.commit()
        return redirect(url_for("backgrounds"))
    cat = request.args.get("cat", "All")
    rows = backgrounds_list()
    cats = ["All"] + sorted({r["category"] for r in rows})
    if cat != "All":
        rows = [r for r in rows if r["category"] == cat]
    active = c.execute("SELECT * FROM backgrounds WHERE id=?", (get_settings(c).get("active_bg"),)).fetchone()
    return render_template("backgrounds.html", rows=rows, cats=cats, cat=cat, active=active)


@app.route("/backgrounds/<int:bid>/activate", methods=["POST"])
def activate_bg(bid):
    set_setting("active_bg", bid)
    return redirect(url_for("backgrounds"))


@app.route("/backgrounds/<int:bid>/delete", methods=["POST"])
def delete_bg(bid):
    c = db()
    r = c.execute("SELECT * FROM backgrounds WHERE id=?", (bid,)).fetchone()
    if r and str(bid) != get_settings(c).get("active_bg"):
        p = os.path.join(DIRS["backgrounds"], r["file"])
        if os.path.exists(p):
            os.remove(p)
        c.execute("DELETE FROM backgrounds WHERE id=?", (bid,))
        c.commit()
    else:
        flash("You can't delete the active background. Pick another one first.")
    return redirect(url_for("backgrounds"))


@app.route("/bg/<path:f>")
def bg_file(f):
    return send_from_directory(DIRS["backgrounds"], f)


# -------------------------------------------------------------------- branding

@app.route("/branding", methods=["GET", "POST"])
def branding():
    if request.method == "POST":
        f = request.files.get("logo")
        if f and f.filename:
            name = f"logo_{uuid.uuid4().hex[:8]}.png"
            ImageOps.exif_transpose(Image.open(f.stream)).convert("RGBA").save(os.path.join(DIRS["branding"], name))
            set_setting("logo_file", name)
        for k in ("logo_on", "logo_pos", "logo_size"):
            if k in request.form:
                set_setting(k, request.form[k])
        if request.form.get("rerender"):
            rerender_all()
            flash("Branding updated on all existing photos.")
        return redirect(url_for("branding"))
    return render_template("branding.html")


@app.route("/branding/remove", methods=["POST"])
def remove_logo():
    set_setting("logo_file", "")
    return redirect(url_for("branding"))


@app.route("/branding/preview")
def branding_preview():
    st = get_settings()
    c = db()
    bg = background_for(c, None, {})
    canvas = engine._cover(bg.convert("RGBA"), engine.OUT_W, engine.OUT_H) if bg else \
        Image.new("RGBA", (engine.OUT_W, engine.OUT_H), (240, 240, 240, 255))
    pos = request.args.get("pos", st["logo_pos"])
    size = float(request.args.get("size", st["logo_size"]))
    on = request.args.get("on", st["logo_on"])
    logo = load_logo({**st, "logo_on": on})
    out = engine._place_logo(canvas, logo, pos, size).convert("RGB").resize((800, 600))
    b = io.BytesIO(); out.save(b, "JPEG", quality=85); b.seek(0)
    return send_file(b, mimetype="image/jpeg")


@app.route("/brand/<path:f>")
def brand_file(f):
    return send_from_directory(DIRS["branding"], f)


def rerender_all():
    c = db()
    for r in c.execute("SELECT * FROM images WHERE status='done'").fetchall():
        try:
            render_image(c, r)
        except Exception:
            pass


# -------------------------------------------------------------------- settings

@app.route("/settings", methods=["GET", "POST"])
def settings():
    if request.method == "POST":
        for k in ("default_cut", "default_crop", "download_format", "company", "default_shadow", "default_shadow_size", "output_size", "plate_rear"):
            if k == "output_size" and k in request.form and request.form[k] != get_settings().get(k):
                set_setting(k, request.form[k]); rerender_all(); continue
            if k in request.form:
                set_setting(k, request.form[k])
        flash("Settings saved.")
        return redirect(url_for("settings"))
    return render_template("settings.html")


init_db()
c0 = raw_db(); c0.execute("INSERT OR IGNORE INTO settings VALUES('images_processed','0')"); c0.commit(); c0.close()
threading.Thread(target=worker, daemon=True).start()
requeue_pending()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Flogcut running - open http://localhost:{port}\n"
          f"  AI model: {'installed' if engine.model_available() else 'NOT installed - run download_model.py'}\n")
    app.run(host="0.0.0.0", port=port, threaded=True)
