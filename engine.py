"""Flogcut image engine: AI cut-out + compositing.

Cut-out uses the BiRefNet model (MIT licence) through onnxruntime.
Put the model file at models/birefnet.onnx (download_model.py does this).
If the model is missing, a basic OpenCV fallback is used so the app still
runs, but quality will be poor - always install the model for real use.
"""
import os
import numpy as np
import cv2
import plates as plate_tools
from PIL import Image, ImageFilter, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("FLOGCUT_MODEL", os.path.join(BASE, "models", "birefnet.onnx"))
OUT_W, OUT_H = 1600, 1200  # 4:3 output, same as the Motorcut downloads

_session = None


def model_available():
    return os.path.exists(MODEL_PATH)


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        _session = ort.InferenceSession(MODEL_PATH, providers=providers)
    return _session


def _birefnet_mask(img):
    sess = _get_session()
    inp = sess.get_inputs()[0]
    size = 1024
    x = np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    out = sess.run(None, {inp.name: x})[-1]
    pred = out[0, 0]
    if pred.min() < 0 or pred.max() > 1:  # logits -> probability
        pred = 1.0 / (1.0 + np.exp(-pred))
    pred = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-6)
    m = cv2.resize(pred, img.size, interpolation=cv2.INTER_LINEAR)
    return (m * 255).clip(0, 255).astype(np.uint8)


def _grabcut_mask(img):
    """Low-quality fallback used only when the AI model is not installed."""
    a = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = a.shape[:2]
    s = 800 / max(h, w)
    small = cv2.resize(a, (int(w * s), int(h * s)))
    sh, sw = small.shape[:2]
    mask = np.zeros((sh, sw), np.uint8)
    rect = (int(sw * 0.06), int(sh * 0.12), int(sw * 0.88), int(sh * 0.8))
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    m = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(m, (5, 5), 0)


def clean_mask(m):
    """Remove only tiny specks. Separate pieces (hanging bumpers, loose trim)
    are deliberately KEPT - we never keep 'only the biggest blob'."""
    binary = (m > 127).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    min_area = m.size * 0.0004
    out = m.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            out[labels == i] = 0
    return out


def make_mask(img):
    img = ImageOps.exif_transpose(img)
    m = _birefnet_mask(img) if model_available() else _grabcut_mask(img)
    return clean_mask(m)


# ---------------------------------------------------------------- quality

def output_size(original, mode):
    """standard = 1600x1200, high = 2400x1800, max = as big as the photo allows (4:3)."""
    if mode == "preview":
        return 800, 600
    if mode == "standard":
        return 1600, 1200
    if mode == "max":
        w = max(1600, min(original.width, int(original.height * 4 / 3)))
        w -= w % 4
        return w, w * 3 // 4
    return 2400, 1800


def enhance(img):
    """Gentle auto-tone: lift shadows, add a touch of contrast, colour and clarity.
    Kept subtle so paint colour and damage stay true to life."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.6)
    a = np.clip((a - lo) / max(hi - lo, 1e-3), 0, 1)
    a = a ** 0.95  # slight brighten
    lab = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.08, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return Image.fromarray(out)


def decontaminate(img, m):
    """Cut the vehicle out with clean edges: semi-transparent edge pixels take
    their colour from the car instead of the old background (no halo/fringe)."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    alpha = m.astype(np.float32) / 255.0
    solid = (alpha > 0.96).astype(np.float32)
    k = max(int(min(m.shape) * 0.004), 3)
    num = cv2.blur(rgb * solid[..., None], (k * 2 + 1, k * 2 + 1))
    den = cv2.blur(solid, (k * 2 + 1, k * 2 + 1))[..., None]
    fg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), rgb)
    edge = ((alpha > 0.02) & (alpha < 0.96))[..., None]
    rgb = np.where(edge, fg, rgb)
    # tighten the soft edge very slightly to remove any last fringe
    alpha = np.clip((alpha - 0.08) / 0.92, 0, 1)
    out = np.dstack([rgb, alpha * 255]).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _resize_sharp(im, k):
    size = (max(int(im.width * k), 1), max(int(im.height * k), 1))
    out = im.resize(size, Image.LANCZOS)
    if k < 1.0:  # restore crispness lost when shrinking
        rgb = out.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
        rgb.putalpha(out.getchannel("A"))
        out = rgb
    return out


# ---------------------------------------------------------------- compositing

def _cover(bg, w, h):
    bw, bh = bg.size
    s = max(w / bw, h / bh)
    bg = bg.resize((int(bw * s + 0.5), int(bh * s + 0.5)), Image.LANCZOS)
    l, t = (bg.width - w) // 2, (bg.height - h) // 2
    return bg.crop((l, t, l + w, t + h))


def _bbox(mask):
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def ground_line(canvas, H, default=0.60):
    """Estimate the fraction down the frame where the floor meets the back wall.

    Real scenes have a horizon: a smoother, plainer wall above and a more
    textured floor (tarmac, tiles) below, usually with a brightness step too.
    We scan a central band for the row with the strongest wall->floor change
    and sit the car on that line so it looks like it's standing in the scene.
    Falls back to `default` for flat/plain images where no clear line exists.
    """
    if canvas is None:
        return default
    a = np.asarray(canvas.convert("RGB"), np.float32).mean(axis=2)   # H x W grey
    bri = a.mean(axis=1)                                             # per-row brightness
    tex = a.std(axis=1)                                              # per-row horizontal texture
    r0, r1 = int(H * 0.35), int(H * 0.80)
    win = max(int(H * 0.05), 8)
    best, best_r = -1.0, int(H * default)
    for r in range(r0, r1):
        ab, bb = bri[r - win:r].mean(), bri[r:r + win].mean()
        at, bt = tex[r - win:r].mean(), tex[r:r + win].mean()
        score = abs(bb - ab) / 45.0 + max(bt - at, 0.0) / 35.0       # brightness step + floor texture
        if score > best:
            best, best_r = score, r
    if best < 0.25:                                                  # no convincing line
        return default
    return float(min(max(best_r / H, 0.40), 0.78))


def _lower_hull(xs, ys):
    """Ground line: the line along the bottom of the tyres (lower convex hull)."""
    pts = list(zip(xs.tolist(), ys.tolist()))
    hull = []
    for p in pts:  # keep points with the largest y (lowest on screen)
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = zip(*hull)
    return np.interp(xs, hx, hy)


def _shadow(size, car_alpha, strength=1.0, spread=1.0):
    """Solid studio shadow like Motorcut's: dark and even directly under the
    vehicle (sills to the ground, tyre to tyre), fading softly outwards.
    strength: 0 = none, 1 = normal, 2+ = heavy.   spread: how far it fades out."""
    w, h = size
    a = np.asarray(car_alpha, dtype=np.float32) / 255.0
    solid = a > 0.5
    cols = np.where(solid.any(axis=0))[0]
    if len(cols) == 0 or strength <= 0:
        return Image.fromarray(np.zeros((h, w), np.uint8))
    x0, x1 = cols.min(), cols.max()
    cw = max(x1 - x0, 1)
    xs = np.arange(x0, x1 + 1)
    bottom = (h - 1 - np.argmax(solid[::-1, x0:x1 + 1], axis=0)).astype(np.float32)
    ground = _lower_hull(xs, bottom)

    yy = np.arange(h, dtype=np.float32)[:, None]
    fall = cw * 0.03 * spread                       # how far it fades below the ground line
    body = np.zeros((h, w), np.float32)
    top = bottom - cw * 0.01                         # tuck slightly under the body
    inside = (yy >= top[None, :]) & (yy <= ground[None, :])
    below = np.exp(-np.clip(yy - ground[None, :], 0, None) / fall) * (yy > ground[None, :])
    body[:, x0:x1 + 1] = np.where(inside, 1.0, below)
    # stretch a little past the front and rear of the vehicle
    body = cv2.GaussianBlur(body, (0, 0), sigmaX=max(cw * 0.02 * spread, 2), sigmaY=max(cw * 0.008 * spread, 1.5))

    # tight contact shadow where tyres meet the floor
    contact = np.zeros((h, w), np.float32)
    for x, b, g in zip(xs, bottom, ground):
        if g - b < cw * 0.006:
            contact[int(b) - 2:int(b) + max(int(cw * 0.004), 2), x] = 1.0
    contact = cv2.GaussianBlur(contact, (0, 0), max(cw * 0.004, 1.2))

    # broad soft pool so the car sits on the floor
    amb = np.zeros((h, w), np.float32)
    gy = int(ground.max())
    cv2.ellipse(amb, (int((x0 + x1) / 2), gy - int(cw * 0.02)),
                (int(cw * 0.56 * min(spread, 1.5)), int(cw * 0.06 * spread)), 0, 0, 360, 1.0, -1)
    amb = cv2.GaussianBlur(amb, (0, 0), max(cw * 0.04 * spread, 2))

    sh = body * 0.8 + contact * 0.6 + amb * 0.25
    sh = 1 - np.exp(-sh * strength * 1.4)
    return Image.fromarray((np.clip(sh, 0, 0.92) * 255).astype(np.uint8))


def real_shadow(original, m, size_k=1.0):
    """Lift the car's real shadow off the original photo.

    Compares the ground around the car with the clean ground further away:
    wherever the ground is darker near the car, that's the car's shadow.
    Returns a 0-1 darkness map in the original photo's coordinates."""
    g = cv2.cvtColor(np.asarray(original.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    car = (m > 30).astype(np.uint8)
    ys, xs = np.where(car > 0)
    if len(xs) == 0:
        return np.zeros((h, w), np.float32)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cw, ch = x1 - x0, y1 - y0
    # only look at the ground: lower part of the car's height down to below the tyres
    top = int(y0 + ch * 0.45)
    region = np.zeros((h, w), np.uint8)
    region[top:min(h, int(y1 + ch * 0.35)), max(0, int(x0 - cw * 0.25)):min(w, int(x1 + cw * 0.25))] = 1
    carz = cv2.dilate(car, np.ones((7, 7), np.uint8))
    ground = (region > 0) & (carz == 0)
    if ground.sum() < 500:
        return np.zeros((h, w), np.float32)
    # smooth out asphalt texture
    sig = max(cw * 0.006, 2)
    gs = cv2.GaussianBlur(g * ground, (0, 0), sig) / np.maximum(cv2.GaussianBlur(ground.astype(np.float32), (0, 0), sig), 1e-3)
    # clean ground brightness for each row (ground gets lighter/darker with distance)
    ref = np.zeros(h, np.float32)
    rows = np.where(ground.any(axis=1))[0]
    for r in rows:
        v = gs[r][ground[r]]
        ref[r] = np.percentile(v, 80)
    ref = cv2.GaussianBlur(ref[:, None], (0, 0), max(ch * 0.05, 3)).ravel()
    dark = np.clip(1 - gs / np.maximum(ref[:, None], 1), 0, 1) * ground
    dark = np.clip(dark / 0.55, 0, 1)  # 55% darker than clean ground = full shadow
    # keep only dark patches that touch the car (drops ground seams, stains, other cars' shadows)
    blobs = (dark > 0.12).astype(np.uint8)
    n, lab = cv2.connectedComponents(blobs, connectivity=8)
    touch = cv2.dilate(car, np.ones((15, 15), np.uint8)) > 0
    keep_ids = np.unique(lab[touch & (blobs > 0)])
    keep = np.isin(lab, keep_ids[keep_ids > 0])
    dark = dark * cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3)
    # fade out with distance from the car so far-off stains/lines are ignored
    dist = cv2.distanceTransform((1 - car).astype(np.uint8), cv2.DIST_L2, 5)
    fade = np.exp(-dist / (cw * 0.12 * size_k))
    out = cv2.GaussianBlur(dark * fade, (0, 0), max(cw * 0.008 * size_k, 2))
    return out.astype(np.float32)


def _place_logo(canvas, logo, pos, size_frac):
    if logo is None or pos == "hidden":
        return canvas
    W, H = canvas.size
    lw = max(int(W * size_frac), 20)
    lh = int(logo.height * lw / logo.width)
    lg = logo.resize((lw, lh), Image.LANCZOS)
    m = int(W * 0.03)
    x = {"tl": m, "tc": (W - lw) // 2, "tr": W - lw - m}.get(pos, W - lw - m)
    canvas.alpha_composite(lg, (x, m)) if canvas.mode == "RGBA" else canvas.paste(lg, (x, m), lg)
    return canvas


_PLATE_CACHE = {}


def plate_images(logo_path=None):
    key = (logo_path, os.path.getmtime(logo_path) if logo_path and os.path.exists(logo_path) else 0)
    if key not in _PLATE_CACHE:
        lg = Image.open(logo_path) if logo_path and os.path.exists(logo_path) else None
        _PLATE_CACHE.clear()
        _PLATE_CACHE[key] = {"white": plate_tools.make_plate("white", lg), "yellow": plate_tools.make_plate("yellow", lg)}
    return _PLATE_CACHE[key]


def compose(original, mask, s, background=None, logo=None):
    """Build the finished advert photo.

    s (settings dict): cut 'full'|'half', image_type 'exterior'|'interior',
    crop bool, logo_pos 'tl'|'tc'|'tr'|'hidden', logo_size float,
    scale float, offset_x/offset_y (fraction of width/height),
    half_line (0-1, fraction down the vehicle where the real floor starts),
    shadow bool, transparent bool.
    """
    original = ImageOps.exif_transpose(original).convert("RGB")
    if s.get("hide_plate") and s.get("plates"):
        original = plate_tools.apply_plates(original, s["plates"], plate_images(s.get("plate_logo")), expand=0.012)
    W, H = output_size(original, s.get("output_size", "high"))
    logo_pos, logo_size = s.get("logo_pos", "tr"), float(s.get("logo_size", 0.12))

    if s.get("image_type") == "interior":
        canvas = _cover(original, W, H).convert("RGBA")
        return _place_logo(canvas, logo, logo_pos, logo_size).convert("RGB")

    m = np.asarray(mask, dtype=np.uint8)
    car = decontaminate(original, m)
    x0, y0, x1, y1 = _bbox(m)
    transparent = bool(s.get("transparent")) or background is None
    scale_user = float(s.get("scale", 1.0))
    ox, oy = float(s.get("offset_x", 0)) * W, float(s.get("offset_y", 0)) * H

    if s.get("cut") == "half":
        # Keep the real floor: original pixels below the floor line stay,
        # everything above it (except the vehicle) becomes the new background.
        frame = _cover(original, W, H).convert("RGBA")
        sc = max(W / original.width, H / original.height)
        cut_l = (original.width * sc - W) / 2
        cut_t = (original.height * sc - H) / 2
        mm = _cover(Image.fromarray(m), W, H)
        line = int((y0 + (y1 - y0) * float(s.get("half_line", 0.55))) * sc - cut_t)
        keep = np.asarray(mm, np.float32) / 255.0
        ramp = np.clip((np.arange(H)[:, None] - line) / max(H * 0.04, 1) + 0.5, 0, 1)
        keep = np.maximum(keep, np.broadcast_to(ramp, keep.shape))
        bg = _cover(background.convert("RGBA"), W, H) if not transparent else Image.new("RGBA", (W, H), (0, 0, 0, 0))
        frame.putalpha(Image.fromarray((keep * 255).astype(np.uint8)))
        bg.alpha_composite(frame)
        canvas = bg
        if s.get("crop", True):
            bx0, by0 = x0 * sc - cut_l, y0 * sc - cut_t
            bx1, by1 = x1 * sc - cut_l, y1 * sc - cut_t
            cw = (bx1 - bx0) / 0.86
            ch = cw * H / W
            cx, cy = (bx0 + bx1) / 2, by1 - ch * 0.86 + ch / 2
            if ch < (by1 - by0) / 0.8:
                ch = (by1 - by0) / 0.8
                cw = ch * W / H
            box = (int(cx - cw / 2), int(cy - ch / 2), int(cx + cw / 2), int(cy + ch / 2))
            canvas = canvas.crop(box).resize((W, H), Image.LANCZOS)
        return _finish(canvas, logo, logo_pos, logo_size, transparent)

    # Full cut: vehicle cut out and placed on the new background so it sits
    # on the background's own floor line, like a real car in the scene.
    bg_cover = _cover(background.convert("RGBA"), W, H) if not transparent else None
    # Where the floor meets the back wall (0-1 down). User can pin it per
    # background via bg_ground; otherwise we detect it, or fall back for plain bg.
    g = s.get("bg_ground")
    g = float(g) if g not in (None, "") else ground_line(bg_cover, H)
    # Sit the wheels low on the floor so the car fills the frame like a real
    # listing photo, but always grounded on the background's own floor line
    # (clamped so it never floats high or runs off the bottom).
    tyre = min(max(g + (1 - g) * 0.72, 0.85), 0.90)
    avail_h = max((tyre - 0.055) * H, H * 0.25)   # headroom above the roof

    piece = car.crop((x0, y0, x1, y1)) if s.get("crop", True) else car
    target_w = W * 0.82                     # fill the frame naturally
    k = target_w / piece.width
    if piece.height * k > avail_h:          # don't let a tall vehicle hit the ceiling
        k = avail_h / piece.height
    k *= scale_user
    piece = _resize_sharp(piece, k)
    piece = orient(piece, float(s.get("pitch", 0)), float(s.get("yaw", 0)), float(s.get("roll", 0)))
    px = int((W - piece.width) / 2 + ox)
    py = int(tyre * H - piece.height + oy)   # bottom of the wheels on the floor line

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    layer.alpha_composite(piece, (max(px, 0), max(py, 0)), (max(-px, 0), max(-py, 0)))
    canvas = bg_cover if bg_cover is not None else Image.new("RGBA", (W, H), (0, 0, 0, 0))
    strength = float(s.get("shadow_strength", 1.0)) if s.get("shadow", True) else 0.0
    if strength > 0:
        sh = _shadow((W, H), layer.getchannel("A"), strength, float(s.get("shadow_size", 1.0)))
        dark = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        dark.putalpha(sh)
        canvas.alpha_composite(dark)
    canvas.alpha_composite(layer)
    return _finish(canvas, logo, logo_pos, logo_size, transparent)


def _persp_coeffs(src, dst):
    """Coefficients for PIL PERSPECTIVE that map output (dst) points back to input (src)."""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(A, float), np.array(b, float)).tolist()


def _trim(im):
    bb = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    return im.crop(bb) if bb else im


def orient(piece, pitch=0.0, yaw=0.0, roll=0.0):
    """Simulated camera angle on a flat cut-out.
    pitch  -1..1 : + looks down from higher (more roof), - from lower
    yaw    -1..1 : + swings the right-hand end away, - the left-hand end
    roll   degrees: rotates clockwise (+) / anticlockwise (-)"""
    if abs(pitch) < 1e-3 and abs(yaw) < 1e-3 and abs(roll) < 1e-3:
        return piece
    w, h = piece.size
    pad = int(max(w, h) * 0.25)
    big = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    big.alpha_composite(piece, (pad, pad))
    W2, H2 = big.size
    tl, tr, br, bl = [pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]
    src = [tuple(tl), tuple(tr), tuple(br), tuple(bl)]
    k = 0.22
    # pitch: narrow the far edge and squash height a little
    if pitch > 0:
        tl[0] += w * k * pitch; tr[0] -= w * k * pitch
        tl[1] += h * 0.12 * pitch; tr[1] += h * 0.12 * pitch
    elif pitch < 0:
        bl[0] += w * k * -pitch; br[0] -= w * k * -pitch
        bl[1] -= h * 0.06 * -pitch; br[1] -= h * 0.06 * -pitch
        tl[1] += h * 0.06 * -pitch; tr[1] += h * 0.06 * -pitch
    # yaw: shorten the far side and draw it in
    if yaw > 0:
        tr[1] += h * k * yaw; br[1] -= h * k * yaw * 0.5
        tr[0] -= w * 0.1 * yaw; br[0] -= w * 0.1 * yaw
    elif yaw < 0:
        tl[1] += h * k * -yaw; bl[1] -= h * k * -yaw * 0.5
        tl[0] += w * 0.1 * -yaw; bl[0] += w * 0.1 * -yaw
    dst = [tuple(tl), tuple(tr), tuple(br), tuple(bl)]
    out = big
    if dst != src:
        out = big.transform((W2, H2), Image.PERSPECTIVE, _persp_coeffs(src, dst), Image.BICUBIC)
    if abs(roll) > 1e-3:
        out = out.rotate(-roll, resample=Image.BICUBIC, expand=True)
    return _trim(out)


def _finish(canvas, logo, pos, size, transparent):
    canvas = _place_logo(canvas, logo, pos, size)
    return canvas if transparent else canvas.convert("RGB")


# ------------------------------------------------------- built-in backgrounds

def make_builtin_backgrounds(folder):
    """Generate a few plain studio backgrounds (our own, no copyright issues)."""
    os.makedirs(folder, exist_ok=True)
    specs = {
        "White Studio": ((246, 246, 246), (226, 226, 228), (200, 200, 204)),
        "Grey Studio": ((205, 207, 211), (170, 172, 176), (135, 137, 141)),
        "Dark Studio": ((60, 62, 66), (40, 41, 44), (25, 26, 28)),
        "Warm Showroom": ((238, 232, 224), (214, 204, 190), (176, 166, 154)),
    }
    made = []
    for name, (wall, floor_far, floor_near) in specs.items():
        path = os.path.join(folder, name.lower().replace(" ", "_") + ".jpg")
        if not os.path.exists(path):
            W, H = 2400, 1800
            hz = int(H * 0.58)
            a = np.zeros((H, W, 3), np.float32)
            t = np.linspace(0, 1, hz)[:, None]
            a[:hz] = np.array(wall) * (1 - 0.06 * t[..., None]) * np.ones((1, W, 1))
            t2 = np.linspace(0, 1, H - hz)[:, None, None]
            a[hz:] = (np.array(floor_far) * (1 - t2) + np.array(floor_near) * t2) * np.ones((1, W, 1))
            # soft light pool on the floor + vignette
            yy, xx = np.mgrid[0:H, 0:W]
            pool = np.exp(-(((xx - W / 2) / (W * 0.38)) ** 2 + ((yy - H * 0.82) / (H * 0.16)) ** 2))
            a[hz:] += (pool[hz:, :, None] * 18)
            vig = 1 - 0.18 * (((xx - W / 2) / (W / 2)) ** 2)
            a *= vig[..., None]
            img = Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
            img.save(path, quality=93)
        made.append((name, path))
    return made
