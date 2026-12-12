"""
Pack 2 - 50 surreal / abstract effects (polar worlds, crystals, painterly looks,
motion-only vision, retro screens, reveals, particles, feedback paint ...).
Their goal: the room becomes UNRECOGNIZABLE but the result looks interesting.

fx(frame_bgr, strength 1..100) -> frame_bgr   (same size, uint8, 3 channels)
"""
from collections import deque

import cv2
import numpy as np

from .horror_effects import (_R, _ri, _st, _gray, _g3, _small, _static, _cached, _ident,
                             _rm, _vignette, _radial, _roll_bands, _lut_stops, _now, _guard)


def _quant(img, q):
    q = max(2, int(q))
    return ((img.astype(np.int16) // q) * q + q // 2).clip(0, 255).astype(np.uint8)


def _hsv_bgr(h, s=255, v=255):
    c = cv2.cvtColor(np.uint8([[[int(h) % 180, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


# =====================================================================
#  1 - 8   Coordinate-system worlds
# =====================================================================
# 1
def fx_polar_warp(f, s):
    t = s / 100
    h, w = f.shape[:2]
    R = min(h, w) * (0.55 + 0.45 * (1 - t))
    out = cv2.warpPolar(f, (w, h), (w / 2, h / 2), R,
                        cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR | cv2.WARP_FILL_OUTLIERS)
    return np.roll(out, int(_now() * 60 * (0.3 + t)) % h, axis=0)


# 2
def fx_logpolar_tunnel(f, s):
    t = s / 100
    h, w = f.shape[:2]
    R = float(np.hypot(w, h) / 2)
    lp = cv2.warpPolar(f, (w, h), (w / 2, h / 2), R, cv2.INTER_LINEAR | cv2.WARP_POLAR_LOG)
    lp = np.roll(lp, (int(_now() * (30 + 120 * t)) % h, int(w * (0.04 + 0.12 * t) * np.sin(_now() * 0.7))), axis=(0, 1))
    return cv2.warpPolar(lp, (w, h), (w / 2, h / 2), R,
                         cv2.INTER_LINEAR | cv2.WARP_POLAR_LOG | cv2.WARP_INVERSE_MAP)


# 3
def fx_mandala(f, s):
    t = s / 100
    n = 3 + int(7 * t)
    rot = _now() * 0.4

    def build(xs, ys, w, h):
        dx, dy = xs - w / 2, ys - h / 2
        r = np.sqrt(dx * dx + dy * dy)
        a = np.arctan2(dy, dx) + rot
        seg = 2 * np.pi / n
        a = np.abs((a % seg) - seg / 2) + 0.4
        return w / 2 + r * np.cos(a), h / 2 + r * np.sin(a)

    return _rm(f, build, k=4)


# 4
def fx_mirror_tiles(f, s):
    t = s / 100
    h, w = f.shape[:2]
    n = 2 + int(4 * t)
    th, tw = h // n + 1, w // n + 1
    sm = cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA)
    sm = np.roll(sm, (int(_now() * 20) % th, int(_now() * 30) % tw), axis=(0, 1))
    v = [sm, sm[:, ::-1], sm[::-1], sm[::-1, ::-1]]
    rows = [np.hstack([v[(i % 2) * 2 + (j % 2)] for j in range(n)]) for i in range(n)]
    return np.ascontiguousarray(np.vstack(rows)[:h, :w])


# 5
def fx_tiny_planet(f, s):
    t = s / 100
    h, w = f.shape[:2]
    src = np.roll(cv2.flip(f, 0), int(_now() * 40) % w, axis=1)
    R = min(h, w) / 2 * (1.0 - 0.35 * t)
    out = cv2.warpPolar(src, (w, h), (w / 2, h / 2), R,
                        cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP)
    _, stars = cv2.threshold(_static(h, w), 253, 255, cv2.THRESH_TOZERO)
    return cv2.add(out, _g3(stars))


# 6 / 7  crystals
def _crystal(f, name, n, glass):
    h, w = f.shape[:2]
    st = _st(name, (h, w, n))
    gh, gw = max(8, h // 4), max(8, w // 4)
    if "pts" not in st:
        st["pts"] = np.column_stack([_R.uniform(0, gw, n), _R.uniform(0, gh, n)])
    p = st["pts"]
    p += _R.normal(0, 0.4, p.shape)
    p[:, 0] = np.clip(p[:, 0], 0, gw - 1)
    p[:, 1] = np.clip(p[:, 1], 0, gh - 1)
    seeds = np.ones((gh, gw), np.uint8)
    seeds[p[:, 1].astype(int), p[:, 0].astype(int)] = 0
    _, lab = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    sm = cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA)
    lf = lab.ravel()
    cnt = np.bincount(lf).astype(np.float32)
    cnt[cnt == 0] = 1
    means = np.stack([np.bincount(lf, weights=sm[..., c].ravel(), minlength=len(cnt)) / cnt
                      for c in range(3)], axis=1)
    col = means[lab].astype(np.uint8)
    if glass:
        hsv = cv2.cvtColor(col, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.6)
        hsv[..., 2] = cv2.convertScaleAbs(hsv[..., 2], alpha=1.2)
        col = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out = cv2.resize(col, (w, h), interpolation=cv2.INTER_NEAREST)
    if glass:
        edge = ((lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))).astype(np.uint8) * 255
        edge = cv2.dilate(cv2.resize(edge, (w, h), interpolation=cv2.INTER_NEAREST), None)
        out = cv2.bitwise_and(out, out, mask=255 - edge)
    return out


def fx_crystallize(f, s):
    return _crystal(f, "crys", int(450 - 380 * s / 100), False)


def fx_stained_glass(f, s):
    return _crystal(f, "glass", int(220 - 170 * s / 100), True)


# 8
def fx_oil_paint(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = _small(f, 3)
    for _ in range(2):
        sm = cv2.bilateralFilter(sm, 7, 30 + 70 * t, 6)
    sm = _quant(cv2.medianBlur(sm, 5), 24 + 40 * t)
    out = cv2.resize(sm, (w, h), interpolation=cv2.INTER_CUBIC)
    e = cv2.Canny(cv2.GaussianBlur(_gray(sm), (3, 3), 0), 40, 100)
    e = cv2.resize(e, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.subtract(out, cv2.merge([e // 2] * 3))


# =====================================================================
#  9 - 13   Painterly / print
# =====================================================================
# 9
def fx_pencil_ghost(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = _gray(_small(f, 2))
    bl = cv2.GaussianBlur(255 - g, (0, 0), 5 + 10 * t)
    sk = cv2.resize(cv2.divide(g, 255 - bl, scale=256), (w, h))
    out = cv2.min(sk, np.roll(sk, (_ri(-6, 7), _ri(-6, 7)), axis=(0, 1)))
    out = cv2.addWeighted(cv2.convertScaleAbs(out, alpha=1.2, beta=-25), 0.92, _static(h, w), 0.08, 0)
    return cv2.merge((cv2.convertScaleAbs(out, alpha=0.9), cv2.convertScaleAbs(out, alpha=0.95), out))


# 10
def fx_comic_ink(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = cv2.bilateralFilter(_small(f, 2), 5, 40, 5)
    poster = _quant(sm, 64 - 24 * t)
    lines = cv2.adaptiveThreshold(cv2.medianBlur(_gray(sm), 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, int(5 + 4 * t))
    out = cv2.convertScaleAbs(cv2.bitwise_and(poster, _g3(lines)), alpha=1.15)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# 11
def fx_halftone_dots(f, s):
    t = s / 100
    h, w = f.shape[:2]
    c = max(6, int(w / (110 - 70 * t)))
    gh, gw = h // c, w // c
    sm = cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA)
    lv = np.clip((_gray(sm).astype(np.int32) * 10) // 255, 0, 10)

    def make():
        tiles = np.zeros((11, c, c), np.uint8)
        for l in range(11):
            r = int(round(np.sqrt(l / 10) * c * 0.72))
            if r > 0:
                cv2.circle(tiles[l], (c // 2, c // 2), r, 255, -1, cv2.LINE_AA)
        return tiles

    m = _cached(("halft", c), make)[lv].transpose(0, 2, 1, 3).reshape(gh * c, gw * c)
    col = cv2.convertScaleAbs(cv2.resize(sm, (gw * c, gh * c), interpolation=cv2.INTER_NEAREST), alpha=1.5)
    out = cv2.multiply(col, _g3(np.ascontiguousarray(m)), scale=1 / 255)
    return cv2.copyMakeBorder(out, 0, h - gh * c, 0, w - gw * c, cv2.BORDER_CONSTANT)


# 12
def fx_gradient_rainbow(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = cv2.GaussianBlur(_gray(_small(f, 2)), (3, 3), 0).astype(np.float32)
    mag, ang = cv2.cartToPolar(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1),
                               angleInDegrees=True)
    hue = ((ang / 2 + _now() * 30) % 180).astype(np.uint8)
    val = np.clip(mag * (0.6 + 2.5 * t), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge((hue, np.full_like(hue, 255), val)), cv2.COLOR_HSV2BGR)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# 13
def fx_emboss_void(f, s):
    t = s / 100
    h, w = f.shape[:2]
    k = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32) * (1 + 2 * t)
    e = np.clip(cv2.filter2D(_gray(f), cv2.CV_16S, k) + 128, 0, 255).astype(np.uint8)
    lut = _cached(("cold",), lambda: _lut_stops([(0, (60, 0, 0)), (128, (160, 110, 90)), (255, (255, 240, 230))]))
    return cv2.addWeighted(cv2.LUT(_g3(e), lut), 0.9, _static(h, w, True), 0.1, 0)


# =====================================================================
#  14 - 20   Space warps
# =====================================================================
# 14
def fx_heat_haze(f, s):
    t = s / 100
    ph = _now()
    A = 3 + 25 * t

    def build(xs, ys, w, h):
        return (xs + A * np.sin(ys * 0.045 + ph * 3) * np.sin(xs * 0.01 + ph),
                ys + A * 0.6 * np.sin(xs * 0.03 - ph * 2 + ys * 0.01))

    return _rm(f, build)


# 15
def fx_ripple_pond(f, s):
    t = s / 100
    ph = _now()
    A = 6 + 40 * t

    def build(xs, ys, w, h):
        mx, my = xs.copy(), ys.copy()
        for i in range(3):
            cx = w * (0.5 + 0.35 * np.sin(ph * 0.5 + i * 2.1))
            cy = h * (0.5 + 0.35 * np.cos(ph * 0.4 + i * 1.7))
            dx, dy = xs - cx, ys - cy
            r = np.sqrt(dx * dx + dy * dy) + 1e-3
            d = A * np.sin(r * 0.05 - ph * 5 + i) * np.exp(-r / (min(h, w) * 0.6))
            mx += dx / r * d
            my += dy / r * d
        return mx, my

    return _rm(f, build, k=4)


# 16
def fx_black_hole(f, s):
    t = s / 100
    h, w = f.shape[:2]
    Rm = min(h, w) * (0.25 + 0.2 * t)
    ph = _now()
    spin = (2 + 6 * t) * (1 + 0.3 * np.sin(ph))

    def build(xs, ys, w, h):
        dx, dy = xs - w / 2, ys - h / 2
        r = np.sqrt(dx * dx + dy * dy) + 1e-3
        a = np.arctan2(dy, dx) + spin * np.exp(-(r / (Rm * 1.6)) ** 2) + ph * 0.3
        rs = r * (1 + 0.6 * (Rm / (r + Rm * 0.3)) ** 2)
        return w / 2 + rs * np.cos(a), h / 2 + rs * np.sin(a)

    def masks():
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot(x - w / 2, y - h / 2)
        dark = (np.clip((r - Rm * 0.16) / (Rm * 0.06), 0, 1) * 255).astype(np.uint8)
        ring = np.exp(-((r - Rm * 0.28) / (Rm * 0.07)) ** 2)
        return cv2.merge([dark] * 3), np.dstack([ring * 30, ring * 140, ring * 255]).astype(np.uint8)

    dark, glow = _cached(("bh", h, w, int(Rm)), masks)
    out = cv2.multiply(_rm(f, build, k=4), dark, scale=1 / 255)
    return cv2.add(out, glow)


# 17
def fx_bulge_chaos(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("bulge", f.shape)
    n = 3 + int(4 * t)
    if "p" not in st or len(st["p"]) != n:
        st["p"] = _R.uniform([0, 0], [w, h], (n, 2))
        st["v"] = _R.normal(0, 6, (n, 2))
        st["k"] = _R.choice([-1, 1], n) * _R.uniform(0.5, 0.9, n) * (0.6 + 0.8 * t)
        st["R"] = _R.uniform(0.15, 0.35, n) * min(h, w)
    p, v = st["p"], st["v"]
    p += v
    for i in range(n):
        if not 0 < p[i, 0] < w:
            v[i, 0] *= -1
        if not 0 < p[i, 1] < h:
            v[i, 1] *= -1

    def build(xs, ys, w, h):
        mx, my = xs.copy(), ys.copy()
        for i in range(n):
            dx, dy = xs - p[i, 0], ys - p[i, 1]
            e = np.exp(-(dx * dx + dy * dy) / st["R"][i] ** 2 * 1.5) * st["k"][i]
            mx -= dx * e
            my -= dy * e
        return mx, my

    return _rm(f, build, k=4)


# 18
def fx_glass_orbs(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("orbs", f.shape)
    n = 4 + int(6 * t)
    if "p" not in st or len(st["p"]) != n:
        st["p"] = _R.uniform([0, 0], [w, h], (n, 2))
        st["v"] = _R.normal(0, 3, (n, 2))
        st["R"] = _R.uniform(0.1, 0.22, n) * min(h, w)
    p, v, Rs = st["p"], st["v"], st["R"]
    p += v
    for i in range(n):
        if not 0 < p[i, 0] < w:
            v[i, 0] *= -1
        if not 0 < p[i, 1] < h:
            v[i, 1] *= -1

    def build(xs, ys, w, h):
        mx, my = xs.copy(), ys.copy()
        for i in range(n):
            dx, dy = xs - p[i, 0], ys - p[i, 1]
            d = np.sqrt(dx * dx + dy * dy)
            k = -0.9 * (1 - 0.5 * (d / Rs[i]) ** 2)
            ins = d < Rs[i]
            mx = np.where(ins, p[i, 0] + dx * k, mx)
            my = np.where(ins, p[i, 1] + dy * k, my)
        return mx, my

    out = _rm(f, build, k=4)
    for i in range(n):
        c, R = (int(p[i, 0]), int(p[i, 1])), int(Rs[i])
        cv2.circle(out, c, R, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.ellipse(out, (c[0] - int(R * 0.35), c[1] - int(R * 0.4)), (max(1, int(R * 0.25)), max(1, int(R * 0.12))),
                    -35, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    return out


# 19
def fx_rubber_sheet(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("rubber", f.shape)
    gh, gw = max(3, h // 140), max(3, w // 140)

    def nf():
        return (_R.random((2, gh, gw)).astype(np.float32) - 0.5) * 2

    if "a" not in st:
        st["a"], st["b"], st["k"] = nf(), nf(), 0.0
    st["k"] += 0.025 + 0.03 * t
    if st["k"] >= 1:
        st["a"], st["b"], st["k"] = st["b"], nf(), 0.0
    fld = st["a"] * (1 - st["k"]) + st["b"] * st["k"]
    A = 30 + 220 * t
    dx = cv2.resize(fld[0] * A, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(fld[1] * A, (w, h), interpolation=cv2.INTER_CUBIC)
    mx, my = _ident(h, w)
    return cv2.remap(f, mx + dx, my + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# 20
def fx_row_melt(f, s):
    t = s / 100
    h, w = f.shape[:2]
    ph = _now()
    A = 10 + 120 * t
    ys = np.arange(h, dtype=np.float32)
    xs = np.arange(w, dtype=np.float32)
    sh = A * np.sin(ys * 0.02 + ph * 1.5) * (0.3 + ys / h) + 0.4 * A * np.sin(ys * 0.11 + ph * 2.3)
    col = 0.5 + 0.5 * np.sin(xs * 0.012 + ph)
    mx, my = _ident(h, w)
    sag = ((ys / h)[:, None] * (h * 0.25 * (0.3 + t)) * col[None, :]).astype(np.float32)
    return cv2.remap(f, mx + sh[:, None], my - sag, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# =====================================================================
#  21 - 28   Time & motion
# =====================================================================
# 21
def fx_rgb_time_split(f, s):
    t = s / 100
    st = _st("rgbt", f.shape)
    hist = st.setdefault("h", deque(maxlen=14))
    hist.append(f)
    n, d = len(hist), 1 + int(5 * t)
    b = cv2.split(hist[-1])[0]
    g = cv2.split(hist[max(0, n - 1 - d)])[1]
    r = cv2.split(hist[max(0, n - 1 - 2 * d)])[2]
    amp = int(5 + 40 * t)
    return cv2.convertScaleAbs(cv2.merge((np.roll(b, -amp, 1), g, np.roll(r, amp, 1))), alpha=1.25, beta=-15)


# 22
def fx_motion_neon(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("mneon", f.shape)
    g = cv2.GaussianBlur(_gray(_small(f, 2)), (5, 5), 0)
    prev, st["p"] = st.get("p"), g
    if prev is None:
        return np.zeros_like(f)
    d = cv2.dilate(cv2.convertScaleAbs(cv2.absdiff(g, prev), alpha=4 + 8 * t), None)
    col = np.array(_hsv_bgr(_now() * 40), np.float32) / 255
    neon = (cv2.GaussianBlur(d, (0, 0), 2)[..., None] * col).astype(np.uint8)
    e = cv2.Canny(g, 50, 120)
    out = cv2.resize(cv2.add(neon, cv2.merge((e // 3, e // 6, e // 10))), (w, h))
    return cv2.addWeighted(out, 0.92, _static(h, w, True), 0.04, 0)


# 23
def fx_spectral_motion(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("smot", f.shape)
    g = cv2.GaussianBlur(_gray(_small(f, 2)), (5, 5), 0)
    prev, st["p"] = st.get("p"), g
    acc = st.get("acc")
    if prev is None:
        st["acc"] = np.zeros(g.shape, np.float32)
        return np.zeros_like(f)
    acc = acc * (0.80 + 0.15 * t) + cv2.absdiff(g, prev).astype(np.float32) * (2 + 4 * t)
    st["acc"] = acc
    a = np.clip(acc, 0, 255).astype(np.uint8)
    out = cv2.multiply(cv2.applyColorMap(a, cv2.COLORMAP_TURBO), _g3(np.clip(a * 3, 0, 255).astype(np.uint8)),
                       scale=1 / 255)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# 24
def fx_movement_only(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("movonly", f.shape)
    sm = _small(f, 2)
    bg = st.get("bg")
    if bg is None:
        bg = st["bg"] = sm.astype(np.float32)
    d = np.max(cv2.absdiff(sm, cv2.convertScaleAbs(bg)), axis=2)
    cv2.accumulateWeighted(sm, bg, 0.02 + 0.05 * (1 - t))
    m = cv2.threshold(cv2.GaussianBlur(d, (7, 7), 0), 20 - int(8 * t), 255, cv2.THRESH_BINARY)[1]
    m = cv2.resize(cv2.dilate(m, None, iterations=2), (w, h), interpolation=cv2.INTER_NEAREST)
    out = cv2.convertScaleAbs(_static(h, w, True), alpha=0.18)
    cv2.copyTo(f, m, out)
    return out


# 25
def fx_long_exposure(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("longexp", f.shape)
    sm = _small(f, 2).astype(np.float32)
    sh, sw = sm.shape[:2]
    acc = st.get("acc")
    if acc is None:
        acc = sm.copy()
    M = cv2.getRotationMatrix2D((sw / 2, sh / 2), 0.3 * np.sin(_now()) * t, 1.01 + 0.03 * t)
    acc = cv2.warpAffine(acc, M, (sw, sh), borderMode=cv2.BORDER_REFLECT)
    cv2.accumulateWeighted(sm, acc, 0.12 - 0.09 * t)
    st["acc"] = acc
    return cv2.resize(cv2.convertScaleAbs(acc), (w, h), interpolation=cv2.INTER_LINEAR)


# 26
def fx_droste_tunnel(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = _small(f, 2)
    sh, sw = sm.shape[:2]
    M = cv2.getRotationMatrix2D((sw / 2, sh / 2), (4 + 20 * t) * np.sin(_now() * 0.8), 0.72)
    mask = cv2.warpAffine(np.full((sh, sw), 255, np.uint8), M, (sw, sh))
    acc = sm
    for _ in range(5 + int(3 * t)):
        nxt = sm.copy()
        cv2.copyTo(cv2.warpAffine(acc, M, (sw, sh), flags=cv2.INTER_LINEAR), mask, nxt)
        acc = nxt
    return cv2.resize(acc, (w, h), interpolation=cv2.INTER_LINEAR)


# 27
def fx_video_wall(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("vwall", f.shape)
    hist = st.setdefault("h", deque(maxlen=12))
    hist.append(f)
    n = 3 + int(3 * t)
    if "v" not in st or st["n"] != n or _R.random() < 0.04:
        st["v"], st["n"] = _R.integers(0, 8, (n, n)), n
    xs = np.linspace(0, w, n + 1).astype(int)
    ys = np.linspace(0, h, n + 1).astype(int)
    out = np.empty_like(f)
    for i in range(n):
        for j in range(n):
            th, tw = ys[i + 1] - ys[i], xs[j + 1] - xs[j]
            v = st["v"][i, j]
            tile = cv2.resize(hist[0] if v == 6 else f, (tw, th), interpolation=cv2.INTER_LINEAR)
            if v == 1:
                tile = tile[:, ::-1]
            elif v == 2:
                tile = tile[::-1]
            elif v == 3:
                tile = 255 - tile
            elif v == 4:
                g = _gray(tile)
                tile = cv2.merge((g // 6, g // 4, g))
            elif v == 5:
                tile = tile[..., ::-1]
            elif v == 7:
                tile = _mosaic_small(tile)
            out[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = tile
    return out


def _mosaic_small(tile):
    h, w = tile.shape[:2]
    sm = cv2.resize(tile, (max(2, w // 12), max(2, h // 12)), interpolation=cv2.INTER_AREA)
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)


# 28
def fx_slot_machine(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("slot", f.shape)
    K = 8 + int(24 * t)
    if "sp" not in st or len(st["sp"]) != K:
        st["sp"] = _R.uniform(-30, 30, K) * (0.3 + t)
        st["off"] = np.zeros(K)
    st["off"] += st["sp"]
    lock = _R.random(K) < 0.02
    st["sp"][lock] = _R.uniform(-30, 30, int(lock.sum())) * (0.3 + t)
    out = f.copy()
    for i in range(K):
        x0, x1 = i * w // K, (i + 1) * w // K
        out[:, x0:x1] = np.roll(f[:, x0:x1], int(st["off"][i]) % h, axis=0)
    return out


# =====================================================================
#  29 - 38   Colour / material looks
# =====================================================================
# 29
def fx_sorted_skyline(f, s):
    t = s / 100
    h, w = f.shape[:2]
    rows = np.nonzero(_R.random(h) < (0.05 + 0.4 * t) * _R.uniform(0.6, 1.3))[0]
    out = f.copy()
    if len(rows):
        idx = np.argsort(_gray(f)[rows], axis=1)
        if _R.random() < 0.5:
            idx = idx[:, ::-1]
        out[rows] = np.take_along_axis(f[rows], idx[..., None], axis=1)
    return out


# 30
def fx_watercolor_bleed(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = cv2.GaussianBlur(cv2.bilateralFilter(_small(f, 3), 7, 50, 7), (0, 0), 1.5 + 2 * t)
    out = cv2.resize(_quant(sm, 32 + 40 * t), (w, h), interpolation=cv2.INTER_CUBIC)
    blot = _cached(("wcb", h, w), lambda: (cv2.resize(_R.random((h // 60 + 2, w // 60 + 2)).astype(np.float32),
                                                       (w, h), interpolation=cv2.INTER_CUBIC) * 64 + 191
                                           ).clip(0, 255).astype(np.uint8))
    blot = np.roll(blot, (int(_now() * 8) % h, int(_now() * 12) % w), axis=(0, 1))
    out = cv2.addWeighted(out, 0.75, np.full_like(out, 245), 0.25, 0)
    return cv2.multiply(out, _g3(blot), scale=1 / 255)


# 31
def fx_topo_lines(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = cv2.GaussianBlur(_gray(_small(f, 2)), (0, 0), 2)
    levels = 8 + int(14 * t)
    q = (((g.astype(np.int32) + int(_now() * 25)) % 256) * levels // 256).astype(np.int32)
    line = ((q != np.roll(q, 1, 0)) | (q != np.roll(q, 1, 1))).astype(np.uint8)
    hue = (q * 180 // levels).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge((hue, np.full_like(hue, 230), (60 + line * 195).astype(np.uint8))),
                       cv2.COLOR_HSV2BGR)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# 32
def fx_psy_hue_spin(f, s):
    t = s / 100
    h, w = f.shape[:2]
    ph = _now()
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    off = 60 * (0.3 + t) * (np.sin(xs * 0.012 + ph * 1.2)[None, :] + np.sin(ys * 0.015 - ph)[:, None]) + ph * 40
    hsv[..., 0] = ((hsv[..., 0].astype(np.float32) + off) % 180).astype(np.uint8)
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=2)
    hsv[..., 2] = cv2.convertScaleAbs(hsv[..., 2], alpha=1.3)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# 33
def fx_duotone_drift(f, s):
    t = s / 100
    h, w = f.shape[:2]
    hue = int(_now() * 20) % 180
    lut = _lut_stops([(0, _hsv_bgr(hue, 255, 60)), (255, _hsv_bgr(hue + 90, 200, 255))])
    g = cv2.convertScaleAbs(_gray(f), alpha=1.4, beta=-30)
    if t > 0.4:
        q = 256 // max(2, int(8 - 6 * t))
        g = (g // q) * q
    return cv2.addWeighted(cv2.LUT(_g3(g), lut), 0.9, _static(h, w, True), 0.1, 0)


# 34
def fx_inferno_flow(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("infl", f.shape)
    g = _gray(_small(f, 2)).astype(np.float32)
    heat = st.get("hh")
    if heat is None:
        heat = np.zeros_like(g)
    d = 0.90 + 0.06 * t
    heat = cv2.GaussianBlur(np.roll(heat, -2, axis=0), (0, 0), 1.3) + _R.normal(0, 3, g.shape).astype(np.float32)
    heat = np.clip(heat * d + g * (1 - d) * 1.1, 0, 255)
    st["hh"] = heat
    lut = _cached(("fire",), lambda: _lut_stops([(0, (0, 0, 0)), (70, (0, 0, 160)), (140, (0, 120, 255)),
                                                 (210, (0, 230, 255)), (255, (255, 255, 255))]))
    return cv2.resize(cv2.LUT(_g3(heat.astype(np.uint8)), lut), (w, h), interpolation=cv2.INTER_LINEAR)


# 35
def fx_frostbite(f, s):
    t = s / 100
    h, w = f.shape[:2]
    lut = _cached(("frost",), lambda: _lut_stops([(0, (60, 15, 0)), (110, (190, 120, 50)), (210, (255, 225, 180)),
                                                  (255, (255, 255, 255))]))
    g = _gray(f)
    g = cv2.addWeighted(g, 1.6, cv2.GaussianBlur(g, (0, 0), 3), -0.6, 0)
    out = cv2.LUT(_g3(g), lut)
    fr = cv2.resize(_R.integers(0, 256, (h // 5 + 1, w // 5 + 1), dtype=np.uint8), (w, h),
                    interpolation=cv2.INTER_NEAREST)
    fr = cv2.threshold(cv2.GaussianBlur(fr, (5, 5), 0), int(200 - 120 * t), 255, cv2.THRESH_TOZERO)[1]
    return cv2.add(out, cv2.multiply(_g3(fr), _radial(h, w), scale=1 / 255))


# 36
def fx_sumi_ink(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = _gray(_small(f, 2))
    x = np.arange(256)
    lut = _cached(("sumi",), lambda: np.select([x < 60, x < 120, x < 180], [30, 95, 170], 238).astype(np.uint8))
    g = cv2.GaussianBlur(cv2.LUT(g, lut), (0, 0), 2 + 3 * t)
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.9), cv2.convertScaleAbs(g, alpha=0.95), g))
    out = cv2.addWeighted(out, 0.94, _g3(_static(h, w)), 0.06, 0)
    cv2.rectangle(out, (w - 70, h - 70), (w - 30, h - 30), (30, 30, 200), -1)
    return out


# 37
def fx_gameboy_dither(f, s):
    t = s / 100
    h, w = f.shape[:2]
    cell = max(2, int(w / (170 - 110 * t)))
    gh, gw = h // cell, w // cell
    g = cv2.resize(_gray(f), (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    B = _cached(("b4",), lambda: np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
                                          np.float32) / 16 - 0.5)
    th = np.tile(B, (gh // 4 + 1, gw // 4 + 1))[:gh, :gw]
    idx = np.clip(np.rint(g * 3 + th * (0.8 + 0.8 * t)), 0, 3).astype(np.int32)
    pal = np.array([(15, 56, 15), (48, 98, 48), (15, 172, 139), (15, 188, 155)], np.uint8)
    return cv2.resize(pal[idx], (w, h), interpolation=cv2.INTER_NEAREST)


# 38
def fx_teletext(f, s):
    t = s / 100
    h, w = f.shape[:2]
    cw = max(6, int(w / (90 - 50 * t)))
    ch = int(cw * 1.4)
    gh, gw = h // ch + 1, w // cw + 1
    sm = cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32)
    q = ((sm > 110 + (_R.random((gh, gw, 1)) - 0.5) * (40 + 160 * t)) * 255).astype(np.uint8)
    big = np.ascontiguousarray(cv2.resize(q, (gw * cw, gh * ch), interpolation=cv2.INTER_NEAREST)[:h, :w])

    def make():
        m = np.full((h, w), 255, np.uint8)
        m[::ch] = 70
        m[:, ::cw] = 70
        return cv2.merge([m] * 3)

    return cv2.multiply(big, _cached(("ttx", h, w, cw), make), scale=1 / 255)


# =====================================================================
#  39 - 46   Reveals / scanners / particles
# =====================================================================
# 39
def fx_radar_sweep(f, s):
    t = s / 100
    h, w = f.shape[:2]
    gh, gw = max(8, h // 4), max(8, w // 4)

    def theta():
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        return np.arctan2(yy - gh / 2, xx - gw / 2)

    sweep = (_now() * (0.8 + 1.5 * t)) % (2 * np.pi) - np.pi
    inten = np.exp(-((sweep - _cached(("theta", gh, gw), theta)) % (2 * np.pi)) * 1.2)
    inten = cv2.resize((inten * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    g = cv2.multiply(cv2.convertScaleAbs(_gray(f), alpha=1.3), inten, scale=1 / 255)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.25), g, cv2.convertScaleAbs(g, alpha=0.3)))

    def rings():
        r = np.zeros((h, w, 3), np.uint8)
        for k in range(1, 5):
            cv2.circle(r, (w // 2, h // 2), int(min(h, w) * k / 8), (30, 120, 40), 1, cv2.LINE_AA)
        cv2.line(r, (0, h // 2), (w, h // 2), (30, 120, 40), 1)
        cv2.line(r, (w // 2, 0), (w // 2, h), (30, 120, 40), 1)
        return r

    return cv2.add(out, _cached(("rings", h, w), rings))


# 40
def fx_sonar_rings(f, s):
    t = s / 100
    h, w = f.shape[:2]
    gh, gw = h // 4, w // 4
    ph = _now()

    def dist():
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        return np.hypot(yy - gh / 2, xx - gw / 2)

    wave = np.sin(_cached(("dist", gh, gw), dist) * (0.35 - 0.1 * t) - ph * 5)
    m = cv2.resize((np.clip((wave - (0.6 - 0.5 * t)) * 4, 0, 1) * 255).astype(np.uint8), (w, h))
    mi = cv2.resize((np.clip((-wave - 0.85) * 8, 0, 1) * 255).astype(np.uint8), (w, h))
    out = cv2.add(cv2.multiply(f, _g3(m), scale=1 / 255), cv2.multiply(255 - f, _g3(mi), scale=1 / 255))
    return cv2.add(out, _g3(cv2.convertScaleAbs(_static(h, w), alpha=0.05)))


# 41
def fx_barcode_reveal(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("barc", f.shape)
    if "b" not in st or _R.random() < 0.01:
        st["b"] = np.cumsum(_R.integers(4, 10 + int(60 * (1 - t)), 400))
    b = st["b"]
    idx = np.searchsorted(b, (np.arange(w) + int(_now() * (40 + 200 * t))) % b[-1], side="right")
    col = ((idx % 2) * 255).astype(np.uint8)
    m = np.ascontiguousarray(np.broadcast_to(col, (h, w)))
    out = np.zeros_like(f)
    cv2.copyTo(cv2.convertScaleAbs(cv2.flip(f, 0), alpha=0.25), 255 - m, out)
    cv2.copyTo(f, m, out)
    return out


# 42
def fx_blinds_shift(f, s):
    t = s / 100
    h, w = f.shape[:2]
    ph = _now()
    bh = max(4, h // (10 + int(30 * t)))
    ys = np.arange(h)
    slat = ys // bh
    odd = slat % 2 == 1
    shift = np.where(odd, (30 + 200 * t) * np.sin(ph * 1.5 + slat), -(15 + 80 * t) * np.cos(ph + slat)).astype(np.float32)
    myrow = np.where(odd, slat * bh + (bh - 1 - ys % bh), ys).astype(np.float32)
    mx, _ = _ident(h, w)
    out = cv2.remap(f, mx + shift[:, None], np.ascontiguousarray(np.broadcast_to(myrow[:, None], (h, w))),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    if t > 0.3:
        out[odd] = 255 - out[odd]
    return out


# 43
def fx_dust_disintegrate(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("dust", f.shape)
    now = _now()
    st.setdefault("t0", now)
    p = (now - st["t0"]) / (7 - 4 * t)
    if p > 1.25:
        st["t0"], p = now, 0.0
    p = min(p, 1.0)
    R1, R2 = _static(h, w), _static(h, w)
    xr = _cached(("xr", w), lambda: (np.arange(w, dtype=np.float32) / w)[None, :])
    gone = ((R1 < (p * 1.8 - xr * 0.8) * 255).astype(np.uint8)) * 255
    mx, my = _ident(h, w)
    jit = (R2.astype(np.float32) - 128) * 0.25 * p
    parts = cv2.remap(f, mx - (140 * p + 20) - jit, my + 50 * p, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = cv2.bitwise_and(f, f, mask=255 - gone)
    cv2.copyTo(parts, cv2.bitwise_and(gone, (R2 < 90).astype(np.uint8) * 255), out)
    return out


# 44
def fx_zoom_echo_rainbow(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = _small(f, 2)
    sh, sw = sm.shape[:2]
    out = np.zeros_like(sm)
    for k in range(5):
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), k * (1 + 4 * t) * np.sin(_now()), 1 + (0.05 + 0.12 * t) * k)
        wp = cv2.warpAffine(sm, M, (sw, sh), borderMode=cv2.BORDER_REFLECT)
        col = np.array(_hsv_bgr(k * 36 + _now() * 30, 200, 255), np.float32) / 255 * (1 - 0.12 * k)
        out = cv2.max(out, (wp * col).astype(np.uint8))
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# 45
def fx_solar_flare(f, s):
    t = s / 100
    h, w = f.shape[:2]
    k = 1.0 + 3 * t
    v = np.arange(256) / 255.0
    lut = np.zeros((256, 1, 3), np.uint8)
    for c in range(3):
        lut[:, 0, c] = (255 * np.abs(np.sin((v * k + _now() * 0.2 * (c + 1) + c * 0.7) * np.pi))).astype(np.uint8)
    out = cv2.LUT(f, lut)
    bloom = cv2.resize(cv2.GaussianBlur(_small(out, 6), (0, 0), 3), (w, h))
    return cv2.addWeighted(out, 0.8, bloom, 0.5, 0)


# 46
def fx_scribble_edges(f, s):
    t = s / 100
    h, w = f.shape[:2]
    e = cv2.Canny(cv2.GaussianBlur(_gray(_small(f, 2)), (3, 3), 0), int(80 - 40 * t), int(180 - 70 * t))
    chans = [cv2.dilate(np.roll(e, (_ri(-3, 4), _ri(-3, 4)), axis=(0, 1)), None, iterations=1 + int(t * 1.5))
             for _ in range(3)]
    out = cv2.resize(cv2.merge(chans), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.add(out, cv2.convertScaleAbs(f, alpha=0.08))


# =====================================================================
#  47 - 50   Systems
# =====================================================================
# 47
def fx_photo_finish(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("pfin", f.shape)
    sw = int(3 + 10 * t)
    buf = st.get("buf")
    if buf is None:
        buf = st["buf"] = f.copy()
    cx = min(w - sw, max(0, w // 2 + int(np.sin(_now() * 1.3) * w * 0.2 * t)))
    buf[:, :-sw] = buf[:, sw:].copy()
    buf[:, -sw:] = f[:, cx:cx + sw]
    return buf.copy()


# 48
def fx_lego_bricks(f, s):
    t = s / 100
    h, w = f.shape[:2]
    c = max(8, int(w / (80 - 45 * t)))
    gh, gw = h // c + 1, w // c + 1
    sm = cv2.convertScaleAbs(_quant(cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA), 64), alpha=1.25)
    big = cv2.resize(sm, (gw * c, gh * c), interpolation=cv2.INTER_NEAREST)

    def make():
        tile = np.full((c, c), 200, np.uint8)
        cv2.circle(tile, (c // 2, c // 2), max(2, c // 3), 225, -1, cv2.LINE_AA)
        cv2.circle(tile, (c // 2, c // 2), max(2, c // 3) + 1, 130, 1, cv2.LINE_AA)
        tile[0, :] = 255
        tile[:, 0] = 255
        tile[-1, :] = 110
        tile[:, -1] = 110
        return cv2.merge([np.tile(tile, (gh, gw))] * 3)

    return np.ascontiguousarray(cv2.multiply(big, _cached(("lego", h, w, c), make), scale=1 / 215)[:h, :w])


# 49
def fx_game_of_life(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("life", f.shape)
    gh, gw = max(8, h // 4), max(8, w // 4)
    if "a" not in st:
        st["a"] = np.zeros((gh, gw), np.uint8)
        st["age"] = np.zeros((gh, gw), np.int32)
    sm = cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA)
    e = cv2.Canny(cv2.GaussianBlur(_gray(sm), (3, 3), 0), 60, 140) > 0
    a = st["a"] | (e & (_R.random((gh, gw)) < 0.15 + 0.45 * t)).astype(np.uint8)
    nb = cv2.filter2D(a, -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32))
    new = (((a == 1) & ((nb == 2) | (nb == 3))) | ((a == 0) & (nb == 3))).astype(np.uint8)
    st["age"] = np.where(new == 1, st["age"] + 1, 0)
    st["a"] = new
    hue = ((st["age"] * 6 + int(_now() * 30)) % 180).astype(np.uint8)
    cells = cv2.cvtColor(cv2.merge((hue, np.full_like(hue, 255), new * 255)), cv2.COLOR_HSV2BGR)
    out = cv2.add(cells, cv2.convertScaleAbs(sm, alpha=0.12))
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)


# 50
def fx_flow_field_paint(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("flowp", f.shape)
    sm = _small(f, 2)
    sh, sw = sm.shape[:2]
    gh, gw = max(3, sh // 40), max(3, sw // 40)

    def nf():
        return (_R.random((2, gh, gw)).astype(np.float32) - 0.5) * 2

    if "a" not in st:
        st["a"], st["b"], st["k"] = nf(), nf(), 0.0
    st["k"] += 0.03
    if st["k"] >= 1:
        st["a"], st["b"], st["k"] = st["b"], nf(), 0.0
    fld = (st["a"] * (1 - st["k"]) + st["b"] * st["k"]) * (2 + 10 * t)
    prev = st.get("prev")
    if prev is None:
        st["prev"] = sm
        return f
    mx, my = _ident(sh, sw)
    wp = cv2.remap(prev, mx + cv2.resize(fld[0], (sw, sh), interpolation=cv2.INTER_CUBIC),
                   my + cv2.resize(fld[1], (sw, sh), interpolation=cv2.INTER_CUBIC),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    k2 = 0.8 + 0.18 * t
    out = cv2.addWeighted(sm, 1 - k2, wp, k2, 0)
    st["prev"] = out
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


# =====================================================================
_RAW = {
    "Polar Warp": fx_polar_warp,
    "Log-Polar Tunnel": fx_logpolar_tunnel,
    "Mandala": fx_mandala,
    "Mirror Tiles": fx_mirror_tiles,
    "Tiny Planet": fx_tiny_planet,
    "Crystallize": fx_crystallize,
    "Stained Glass": fx_stained_glass,
    "Oil Paint": fx_oil_paint,
    "Pencil Ghost": fx_pencil_ghost,
    "Comic Ink": fx_comic_ink,
    "Halftone Dots": fx_halftone_dots,
    "Gradient Rainbow": fx_gradient_rainbow,
    "Emboss Void": fx_emboss_void,
    "Heat Haze": fx_heat_haze,
    "Ripple Pond": fx_ripple_pond,
    "Black Hole": fx_black_hole,
    "Bulge Chaos": fx_bulge_chaos,
    "Glass Orbs": fx_glass_orbs,
    "Rubber Sheet": fx_rubber_sheet,
    "Row Melt": fx_row_melt,
    "RGB Time Split": fx_rgb_time_split,
    "Motion Neon": fx_motion_neon,
    "Spectral Motion": fx_spectral_motion,
    "Movement Only": fx_movement_only,
    "Long Exposure": fx_long_exposure,
    "Droste Tunnel": fx_droste_tunnel,
    "Video Wall Chaos": fx_video_wall,
    "Slot Machine": fx_slot_machine,
    "Sorted Skyline": fx_sorted_skyline,
    "Watercolor Bleed": fx_watercolor_bleed,
    "Topo Lines": fx_topo_lines,
    "Psy Hue Spin": fx_psy_hue_spin,
    "Duotone Drift": fx_duotone_drift,
    "Inferno Flow": fx_inferno_flow,
    "Frostbite": fx_frostbite,
    "Sumi-e Ink": fx_sumi_ink,
    "Gameboy Dither": fx_gameboy_dither,
    "Teletext": fx_teletext,
    "Radar Sweep": fx_radar_sweep,
    "Sonar Rings": fx_sonar_rings,
    "Barcode Reveal": fx_barcode_reveal,
    "Blinds Shift": fx_blinds_shift,
    "Dust Disintegrate": fx_dust_disintegrate,
    "Zoom Echo Rainbow": fx_zoom_echo_rainbow,
    "Solar Flare": fx_solar_flare,
    "Scribble Edges": fx_scribble_edges,
    "Photo Finish": fx_photo_finish,
    "Lego Bricks": fx_lego_bricks,
    "Game Of Life": fx_game_of_life,
    "Flow Field Paint": fx_flow_field_paint,
}

SURREAL_EFFECTS = {name: _guard(fx) for name, fx in _RAW.items()}
assert len(SURREAL_EFFECTS) == 50
