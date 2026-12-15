"""Number-plate finding and Motorflog plate overlay."""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter


def _order(pts):
    """Order 4 corners TL, TR, BR, BL with the plate's long edges as top/bottom."""
    pts = np.array(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    p = pts[np.argsort(ang)]  # clockwise in image coords, starting near "left"
    # make edge p0-p1 a long edge
    if np.linalg.norm(p[1] - p[0]) < np.linalg.norm(p[2] - p[1]):
        p = np.roll(p, -1, axis=0)
    # top edge = the long edge with smaller mean y
    if (p[0][1] + p[1][1]) > (p[2][1] + p[3][1]):
        p = np.roll(p, 2, axis=0)
    # ensure TL is left of TR
    if p[0][0] > p[1][0]:
        p = np.array([p[1], p[0], p[3], p[2]])
    return p.astype(np.float32)


def _quad_ok(quad, hull_area):
    q = np.array(quad, np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.int32)):
        return False
    qa = cv2.contourArea(q)
    if qa <= 0 or not (0.75 <= qa / max(hull_area, 1) <= 1.35):
        return False
    top, bot = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    lft, rgt = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    if min(top, bot) < 0.55 * max(top, bot) or min(lft, rgt) < 0.45 * max(lft, rgt):
        return False
    ar = (top + bot) / max(lft + rgt, 1)
    return 1.6 <= ar <= 7.5


def _text_like(gray, q, plate_h):
    """Check the plate area contains a row of dark characters."""
    q = np.array(q, np.float32)
    w, h = 260, 56
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    p = cv2.warpPerspective(gray, M, (w, h))
    inner = p[4:-4, 4:-4]
    thr = min(110, int(np.percentile(inner, 70)) - 40)
    dark = (inner < thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    chars = [i for i in range(1, n) if 0.25 * h <= st[i, cv2.CC_STAT_HEIGHT] <= 0.9 * h and st[i, cv2.CC_STAT_WIDTH] < 0.4 * w]
    return len(chars)


def detect_plates(img, mask, max_plates=2):
    """Find UK number plates (white or yellow with dark characters) on the vehicle.
    Returns [{quad:[[x,y]*4] TL,TR,BR,BL, colour, score}] in image coordinates."""
    rgb = np.asarray(img.convert("RGB"))
    H, W = rgb.shape[:2]
    m = np.asarray(mask.convert("L").resize((W, H)))
    ys, xs = np.where(m > 127)
    if len(xs) == 0:
        return []
    bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
    cw, ch = bx1 - bx0, by1 - by0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    car = cv2.erode((m > 127).astype(np.uint8), np.ones((5, 5), np.uint8))
    lower = np.zeros_like(car)
    lower[int(by0 + ch * 0.42):, :] = 1
    region = car & lower
    white = (hsv[..., 1] < 70) & (hsv[..., 2] > 135)
    yellow = (hsv[..., 0] >= 15) & (hsv[..., 0] <= 38) & (hsv[..., 1] > 80) & (hsv[..., 2] > 110)
    cands = []
    for colour, cm in (("white", white), ("yellow", yellow)):
        b = (cm & (region > 0)).astype(np.uint8) * 255
        kx = max(3, int(cw * 0.012))
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, max(3, kx // 2))))
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < cw * ch * 0.0015 or area > cw * ch * 0.06:
                continue
            hull = cv2.convexHull(c)
            ha = cv2.contourArea(hull)
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(hull)
            if rw < rh:
                rw, rh = rh, rw
            if rh < 8 or not (1.4 <= rw / rh <= 7.5) or not (0.06 <= rw / cw <= 0.45):
                continue
            if area / max(ha, 1) < 0.6 or ha / max(rw * rh, 1) < 0.6:
                continue
            peri = cv2.arcLength(hull, True)
            quad = None
            try:  # best-fit 4-sided shape (handles plates seen at an angle)
                ap = cv2.approxPolyN(hull, 4, ensure_convex=True)
                if ap is not None and len(ap.reshape(-1, 2)) == 4:
                    qn = _order(ap.reshape(4, 2))
                    if _quad_ok(qn, ha):
                        quad = qn
            except Exception:
                pass
            for eps in (() if quad is not None else (0.02, 0.03, 0.045, 0.06)):
                ap = cv2.approxPolyDP(hull, eps * peri, True)
                if len(ap) == 4 and _quad_ok(_order(ap.reshape(4, 2)), ha):
                    quad = _order(ap.reshape(4, 2))
                    break
            if quad is None:
                quad = _order(cv2.boxPoints(cv2.minAreaRect(hull)))
                if not _quad_ok(quad, ha):
                    continue
            # safe mode: only near-straight plates (front/rear shots). Angled ones are placed by hand.
            top_ang = abs(np.degrees(np.arctan2(quad[1][1] - quad[0][1], quad[1][0] - quad[0][0])))
            topw, sideh = np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[3] - quad[0])
            if top_ang > 12 or not (2.8 <= topw / max(sideh, 1) <= 6.5):
                continue
            nchar = _text_like(gray, quad, rh)
            if nchar < 3:
                continue
            score = area / max(ha, 1) + ha / max(rw * rh, 1) + min(nchar, 9) / 9 + (1 - abs(rw / rh - 4.5) / 4)
            cands.append((score, colour, quad, (cx, cy)))
    cands.sort(key=lambda c: -c[0])
    out = []
    for sc, colour, quad, (cx, cy) in cands:
        if any(abs(cx - ox) < cw * 0.15 and abs(cy - oy) < ch * 0.15 for _, _, _, (ox, oy) in out):
            continue
        out.append((sc, colour, quad, (cx, cy)))
        if len(out) >= max_plates:
            break
    # a car photo shows one end, so keep a second plate only if it's nearly as convincing
    if len(out) == 2 and out[1][0] < out[0][0] * 0.9:
        out = out[:1]
    return [dict(quad=q.round(1).tolist(), colour=col, score=round(float(s), 2)) for s, col, q, _ in out]


def make_plate(colour="white", logo=None, width=1040):
    """Motorflog clip-on plate (UK plate shape 520x111mm)."""
    import os
    S = 2
    w, h = width * S, int(width * 111 / 520) * S
    bg = (250, 250, 247) if colour == "white" else (247, 204, 30)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(h * 0.09)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=r, fill=bg + (255,), outline=(40, 40, 40, 255), width=max(2, int(h * 0.012)))
    pad = int(h * 0.08)
    x = pad * 2
    if logo is not None:
        lg = logo.convert("RGBA")
        bb = lg.getchannel("A").getbbox()
        if bb:
            lg = lg.crop(bb)
        lh = h - pad * 2
        lw = int(lg.width * lh / lg.height)
        im.alpha_composite(lg.resize((lw, lh), Image.LANCZOS), (x, pad))
        x += lw + pad * 2
    base = "/usr/share/fonts/truetype/google-fonts/ofl/"
    f1 = ImageFont.truetype(base + "anton/Anton-Regular.ttf", int(h * 0.5))
    f2 = ImageFont.truetype(base + "montserrat/Montserrat[wght].ttf", int(h * 0.13))
    try:
        f2.set_variation_by_axes([700])
    except Exception:
        pass
    area_w = w - x - pad * 2
    cx = x + area_w / 2
    t1 = "MOTORFLOG"
    tw = d.textlength(t1, font=f1)
    if tw > area_w:
        f1 = ImageFont.truetype(base + "anton/Anton-Regular.ttf", int(h * 0.5 * area_w / tw))
        tw = d.textlength(t1, font=f1)
    d.text((cx - tw / 2, h * 0.08), t1, font=f1, fill=(22, 22, 26, 255))
    t2 = "SELL YOUR MOTOR FOR MORE"
    sp = h * 0.012
    tw2 = sum(d.textlength(ch, font=f2) + sp for ch in t2) - sp
    xx = cx - tw2 / 2
    for ch in t2:
        d.text((xx, h * 0.72), ch, font=f2, fill=(186, 140, 60, 255))
        xx += d.textlength(ch, font=f2) + sp
    return im.resize((w // S, h // S), Image.LANCZOS)


def apply_plates(img, plates, plate_imgs, expand=0.06):
    """Warp the plate image onto each detected quad (slightly larger so it fully covers the real plate)."""
    out = img.convert("RGBA")
    W, H = out.size
    for p in plates:
        q = np.array(p["quad"], np.float32)
        c = q.mean(0)
        q = c + (q - c) * (1 + expand)
        pl = plate_imgs.get(p.get("use", "white"), plate_imgs["white"])
        # shrink the artwork close to its final size first, so lettering stays smooth
        tw = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
        if tw * 1.5 < pl.width:
            nw = int(tw * 1.5)
            pl = pl.resize((nw, max(1, int(pl.height * nw / pl.width))), Image.LANCZOS)
        # match the photo's lighting a little (plates are never pure white in real photos)
        ref = np.asarray(img.convert("L").crop((int(q[:, 0].min()), int(q[:, 1].min()), int(q[:, 0].max()) + 1, int(q[:, 1].max()) + 1)), np.float32)
        light = float(np.clip(np.percentile(ref, 92) / 245.0, 0.72, 1.0)) if ref.size else 1.0
        arr = np.asarray(pl).astype(np.float32)
        arr[..., :3] *= light
        pl = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGBA")
        pw, ph = pl.size
        src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
        M = cv2.getPerspectiveTransform(src, q)
        warped = cv2.warpPerspective(np.asarray(pl), M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        wi = Image.fromarray(warped, "RGBA")
        # soft contact shadow so it sits on the car
        sh = wi.getchannel("A").filter(ImageFilter.GaussianBlur(3)).point(lambda v: int(v * 0.35))
        dark = Image.new("RGBA", (W, H), (0, 0, 0, 255)); dark.putalpha(sh)
        out.alpha_composite(dark, (1, 2))
        out.alpha_composite(wi)
    return out.convert("RGB")


def _fit_line(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 4:
        return None
    k, b = np.polyfit(xs, ys, 1)
    for _ in range(3):  # drop outliers (lettering, clips, reflections)
        res = np.abs(ys - (k * xs + b))
        keep = res <= max(1.5, np.percentile(res, 70) * 1.5)
        if keep.sum() < 4:
            break
        xs, ys = xs[keep], ys[keep]
        k, b = np.polyfit(xs, ys, 1)
    return k, b


def refine_quad(img, quad):
    """Snap a rough plate quad (clicked or detected) to the plate's real edges by
    measuring the bright plate surface column by column (top/bottom) and row by row (sides)."""
    rgb = np.asarray(img.convert("RGB"))
    Hh, Ww = rgb.shape[:2]
    q = _order(quad)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ph = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    pw = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    if ph < 6 or pw < 15:
        return q
    inside = np.zeros((Hh, Ww), np.uint8)
    cv2.fillConvexPoly(inside, q.astype(np.int32), 1)
    vin = hsv[..., 2][inside > 0]
    vthr = max(120, np.percentile(vin, 60) * 0.72)
    surf = ((hsv[..., 1] < 75) & (hsv[..., 2] > vthr)) | \
           ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 38) & (hsv[..., 1] > 80) & (hsv[..., 2] > 100))
    gap = max(3, int(ph * 0.35))
    margin = int(ph * 0.45)

    def run_through(vals, centre):
        idx = np.where(vals)[0]
        if len(idx) == 0:
            return None
        groups = [[idx[0], idx[0]]]
        for i in idx[1:]:
            if i - groups[-1][1] <= gap:
                groups[-1][1] = i
            else:
                groups.append([i, i])
        best = [g for g in groups if g[0] - gap <= centre <= g[1] + gap]
        return max(best, key=lambda g: g[1] - g[0]) if best else None

    # top & bottom edges: scan columns
    tx, ty, bx_, by_ = [], [], [], []
    for t in np.linspace(0.08, 0.92, 40):
        top = q[0] + (q[1] - q[0]) * t
        bot = q[3] + (q[2] - q[3]) * t
        x = int(round((top[0] + bot[0]) / 2))
        y0 = int(max(0, min(top[1], bot[1]) - margin)); y1 = int(min(Hh - 1, max(top[1], bot[1]) + margin))
        if not (0 <= x < Ww) or y1 - y0 < 4:
            continue
        g = run_through(surf[y0:y1 + 1, x], int((top[1] + bot[1]) / 2) - y0)
        if g is None or g[0] == 0 or g[1] >= y1 - y0 or (g[1] - g[0]) < ph * 0.5 or (g[1] - g[0]) > ph * 1.6:
            continue
        tx.append(x); ty.append(y0 + g[0]); bx_.append(x); by_.append(y0 + g[1])
    # sides: scan along lines parallel to the plate's long edges (handles slanted plates)
    lx, ly, rx, ry = [], [], [], []
    for t in np.linspace(0.2, 0.8, 14):
        L = q[0] + (q[3] - q[0]) * t
        R = q[1] + (q[2] - q[1]) * t
        d = R - L
        n = int(np.linalg.norm(d) * 1.3) + 1
        ss = np.linspace(-0.15, 1.15, n)
        px = L[0] + d[0] * ss
        py = L[1] + d[1] * ss
        ok = (px >= 0) & (px < Ww) & (py >= 0) & (py < Hh)
        vals = np.zeros(n, bool)
        vals[ok] = surf[py[ok].astype(int), px[ok].astype(int)]
        g = run_through(vals, int(n / 2))
        if g is None or (g[1] - g[0]) < n * 0.45:
            continue
        if g[0] > 0:
            lx.append(px[g[0]]); ly.append(py[g[0]])
        if g[1] < n - 1:
            rx.append(px[g[1]]); ry.append(py[g[1]])
    T, B = _fit_line(tx, ty), _fit_line(bx_, by_)
    Lf, Rf = _fit_line(ly, lx), _fit_line(ry, rx)  # x as a function of y
    if not (T and B):
        return q
    # if a side can't be measured (e.g. it runs into a bright background), keep the clicked side
    if not Lf:
        Lf = ((q[3][0] - q[0][0]) / max(q[3][1] - q[0][1], 1e-3), q[0][0] - (q[3][0] - q[0][0]) / max(q[3][1] - q[0][1], 1e-3) * q[0][1])
    if not Rf:
        Rf = ((q[2][0] - q[1][0]) / max(q[2][1] - q[1][1], 1e-3), q[1][0] - (q[2][0] - q[1][0]) / max(q[2][1] - q[1][1], 1e-3) * q[1][1])

    def meet(h, v):  # h: y = k x + b ; v: x = k2 y + b2
        k, b = h; k2, b2 = v
        y = (k * b2 + b) / (1 - k * k2)
        return [k2 * y + b2, y]
    nq = _order(np.array([meet(T, Lf), meet(T, Rf), meet(B, Rf), meet(B, Lf)], np.float32))
    a_old, a_new = cv2.contourArea(q), cv2.contourArea(nq)
    if a_old > 0 and 0.55 < a_new / a_old < 1.8 and np.linalg.norm(nq.mean(0) - q.mean(0)) < pw * 0.3:
        return nq
    return q
