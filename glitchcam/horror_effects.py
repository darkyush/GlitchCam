"""
50 scary / noisy / glitchy effects whose goal is to make the surrounding
environment UNRECOGNIZABLE (scrambling, noise, crushing, displacement, decay...).

Every effect has the signature   fx(frame_bgr, strength 1..100) -> frame_bgr
(same size, uint8, 3 channels).  They are tuned for a live preview (720p safe):
heavy work is done on down-scaled copies and noise banks are cached.
"""
import time
from collections import deque

import cv2
import numpy as np

_R = np.random.default_rng()
_S = {}      # per-effect state
_NB = {}     # static-noise banks
_CACHE = {}  # misc caches (luts, grids, masks)


# =====================================================================
#  Helpers
# =====================================================================
def _now():
    return time.monotonic()


def _ri(a, b):
    """random int in [a, b) that never raises when b <= a."""
    a, b = int(a), int(b)
    return int(_R.integers(a, b)) if b > a else a


def _st(name, shape):
    s = _S.get(name)
    if s is None or s.get("shape") != shape:
        s = {"shape": shape}
        _S[name] = s
    return s


def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def _g3(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _small(f, k):
    h, w = f.shape[:2]
    return cv2.resize(f, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)


def _static(h, w, color=False):
    """Full-range static from a small cached bank, randomly rolled each call."""
    key = (h, w, color)
    bank = _NB.get(key)
    if bank is None:
        if len(_NB) > 8:
            _NB.clear()
        shp = (h, w, 3) if color else (h, w)
        bank = [_R.integers(0, 256, shp, dtype=np.uint8) for _ in range(4)]
        _NB[key] = bank
    n = bank[_ri(0, len(bank))]
    return np.roll(n, (_ri(0, h), _ri(0, w)), axis=(0, 1))


def _cached(key, make):
    v = _CACHE.get(key)
    if v is None:
        if len(_CACHE) > 60:
            _CACHE.clear()
        v = _CACHE[key] = make()
    return v


def _ident(h, w):
    """Identity remap maps (float32, full-res)."""
    def make():
        mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return mx, my
    return _cached(("ident", h, w), make)


def _grid(h, w, k):
    def make():
        xs = np.linspace(0, w - 1, max(2, w // k), dtype=np.float32)
        ys = np.linspace(0, h - 1, max(2, h // k), dtype=np.float32)
        return np.meshgrid(xs, ys)
    return _cached(("grid", h, w, k), make)


def _rm(f, build, k=8, border=cv2.BORDER_REFLECT):
    """Geometry warp. build(xs, ys, w, h) runs on a coarse grid in full-res pixel units."""
    h, w = f.shape[:2]
    xs, ys = _grid(h, w, k)
    mx, my = build(xs, ys, w, h)
    mx = cv2.resize(mx.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(my.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=border)


def _vignette(out, p=1.0):
    h, w = out.shape[:2]

    def make():
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        v = np.clip(1 - 0.5 * p * (x * x + y * y), 0, 1)
        return cv2.merge([(v * 255).astype(np.uint8)] * 3)

    m = _cached(("vig", h, w, round(p, 1)), make)
    return cv2.multiply(out, m, scale=1 / 255)


def _radial(h, w):
    def make():
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        r2 = x * x + y * y
        m = (np.clip((r2 - 0.25) * 1.4, 0, 1) * 255).astype(np.uint8)
        return cv2.merge([m] * 3)
    return _cached(("rad", h, w), make)


def _roll_bands(out, n, maxshift, maxh=None):
    """In-place horizontal tearing of random bands."""
    h, w = out.shape[:2]
    maxh = maxh or max(4, h // 12)
    maxshift = max(1, int(maxshift))
    for _ in range(int(n)):
        y = _ri(0, h)
        bh = _ri(2, maxh)
        out[y:y + bh] = np.roll(out[y:y + bh], _ri(-maxshift, maxshift + 1), axis=1)
    return out


def _lut_stops(stops):
    pos = [p for p, _ in stops]
    lut = np.zeros((256, 1, 3), np.uint8)
    for c in range(3):
        lut[:, 0, c] = np.interp(np.arange(256), pos, [col[c] for _, col in stops]).astype(np.uint8)
    return lut


def _mosaic(f, k):
    h, w = f.shape[:2]
    k = max(1, int(k))
    if k == 1:
        return f
    sm = cv2.resize(f, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)


# =====================================================================
#  1 - 10   Noise / scramble family
# =====================================================================
# 1
def fx_static_storm(f, s):
    t = s / 100
    h, w = f.shape[:2]
    a = 0.5 + 0.45 * t
    out = cv2.addWeighted(f, 1 - a, _static(h, w, True), a, 0)
    if _R.random() < 0.1 + 0.2 * t:
        _roll_bands(out, 3 + int(10 * t), w // 6)
    return out


# 2
def fx_tile_scramble(f, s):
    t = s / 100
    h, w = f.shape[:2]
    ts = max(12, min(h, w) // (6 + int(14 * t)))
    gh, gw = (h + ts - 1) // ts, (w + ts - 1) // ts
    n = gh * gw
    st = _st("tilescr", (h, w, ts))
    if "idx" not in st or _R.random() < 0.25:
        idx = np.arange(n)
        sel = _R.choice(n, max(2, int(n * (0.3 + 0.7 * t))), replace=False)
        idx[sel] = idx[_R.permutation(sel)]
        st["idx"] = idx
    out = f.copy()
    for i, j in enumerate(st["idx"]):
        j = int(j)
        if i == j:
            continue
        y, x = divmod(i, gw)
        y2, x2 = divmod(j, gw)
        tile = f[y2 * ts:(y2 + 1) * ts, x2 * ts:(x2 + 1) * ts]
        dst = out[y * ts:(y + 1) * ts, x * ts:(x + 1) * ts]
        hh, ww = min(tile.shape[0], dst.shape[0]), min(tile.shape[1], dst.shape[1])
        dst[:hh, :ww] = tile[:hh, :ww]
    return out


# 3
def fx_void_noise(f, s):
    t = s / 100
    h, w = f.shape[:2]
    if _R.random() < 0.05:
        g = np.zeros((h, w), np.uint8)
    else:
        g = cv2.convertScaleAbs(_gray(f), alpha=0.12 + 0.12 * (1 - t))
    _, sp = cv2.threshold(_static(h, w), int(251 - 25 * t), 255, cv2.THRESH_TOZERO)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.5), cv2.convertScaleAbs(g, alpha=0.5), g))
    out = cv2.add(out, _g3(sp))
    return _vignette(out, 2.0)


# 4
def fx_drip_smear(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("drip", f.shape)
    if "n" not in st:
        st["n"] = _R.random(w).astype(np.float32)
    st["n"] = np.clip(st["n"] + _R.normal(0, 0.04 + 0.06 * t, w).astype(np.float32), 0, 1)
    o = (np.convolve(st["n"], np.ones(9, np.float32) / 9, "same") ** 2 * h * (0.15 + 0.7 * t)).astype(np.float32)
    mx, my = _ident(h, w)
    out = cv2.remap(f, mx, my - o[None, :], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(out, 0.85, _static(h, w, True), 0.15, -10)


# 5
def fx_edge_ghost(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = cv2.GaussianBlur(_gray(_small(f, 3)), (3, 3), 0)
    e = cv2.dilate(cv2.Canny(g, int(60 - 30 * t), int(150 - 50 * t)), None)
    e = cv2.resize(e, (w, h), interpolation=cv2.INTER_NEAREST)
    e = np.roll(e, (_ri(-4, 5), _ri(-8, 9)), axis=(0, 1))
    out = cv2.merge((e // 8, e // 5, e))
    return cv2.add(out, _g3(cv2.convertScaleAbs(_static(h, w), alpha=0.12 + 0.22 * t)))


# 6
def fx_datamosh_smear(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("moshsm", f.shape)
    prev = st.get("prev")
    if prev is None or _R.random() < 0.004:
        st["prev"] = f
        return f
    sm = prev.copy()
    for _ in range(4 + int(10 * t)):
        y = _ri(0, h)
        bh = _ri(h // 30, h // 5)
        sm[y:y + bh] = np.roll(sm[y:y + bh], (_ri(-6, 7), _ri(-14, 15)), axis=(0, 1))
    a = 0.28 - 0.22 * t
    out = cv2.addWeighted(f, a, sm, 1 - a, 0)
    st["prev"] = out
    return out


# 7
def fx_bitcrush_color(f, s):
    t = s / 100
    h, w = f.shape[:2]
    lv = 3 if t < 0.5 else 2
    lut = _cached(("crush", lv), lambda: np.array(
        [(v * lv // 256) * 255 // (lv - 1) for v in range(256)], np.uint8))
    out = cv2.LUT(cv2.convertScaleAbs(f, alpha=1.6, beta=-40), lut)
    if _R.random() < 0.3:
        c = _ri(0, 3)
        out[..., c] = 255 - out[..., c]
    _roll_bands(out, 2 + int(8 * t), w // 8)
    return cv2.addWeighted(out, 0.85, _static(h, w, True), 0.15, 0)


# 8
def fx_cursed_mosaic(f, s):
    t = s / 100
    h, w = f.shape[:2]
    cs = int(10 + 40 * t)
    sm = cv2.resize(f, (max(2, w // cs), max(2, h // cs)), interpolation=cv2.INTER_AREA)
    gh, gw = sm.shape[:2]
    m = _R.random((gh, gw))
    p = 0.08 + 0.4 * t
    a = m < p * 0.5
    b = (m >= p * 0.5) & (m < p)
    sm[a] = _R.integers(0, 256, (int(a.sum()), 3), dtype=np.uint8)
    sm[b] = 255 - sm[b]
    if _R.random() < 0.3:
        sm = np.roll(sm, (_ri(-1, 2), _ri(-2, 3)), axis=(0, 1))
    return cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)


# 9
def fx_scan_tear(f, s):
    t = s / 100
    h, w = f.shape[:2]
    out = f.copy()
    stat = _static(h, w, True)
    for _ in range(6 + int(30 * t)):
        y = _ri(0, h)
        bh = _ri(2, 6 + int(h * 0.08 * (0.3 + t)))
        sh = _ri(-w // 3, w // 3 + 1)
        r = _R.random()
        if r < 0.5:
            out[y:y + bh] = np.roll(out[y:y + bh], sh, axis=1)
        elif r < 0.85:
            c = _ri(0, 3)
            out[y:y + bh, :, c] = np.roll(out[y:y + bh, :, c], sh, axis=1)
        else:
            out[y:y + bh] = stat[y:y + bh]
    return out


# 10
def fx_row_scramble(f, s):
    t = s / 100
    h = f.shape[0]
    idx = np.arange(h)
    y = 0
    while y < h:
        bh = _ri(3, 12 + int(90 * t))
        if _R.random() < 0.35 + 0.6 * t:
            _R.shuffle(idx[y:y + bh])
        y += bh
    return f[idx]


# =====================================================================
#  11 - 20   Signal / analog horror
# =====================================================================
# 11
def fx_column_scramble(f, s):
    t = s / 100
    h, w = f.shape[:2]
    idx = np.arange(w)
    x = 0
    while x < w:
        bw = _ri(3, 12 + int(120 * t))
        if _R.random() < 0.35 + 0.6 * t:
            _R.shuffle(idx[x:x + bw])
        x += bw
    mx, my = _ident(h, w)
    mapx = np.broadcast_to(idx.astype(np.float32)[None, :], (h, w)).copy()
    return cv2.remap(f, mapx, my, cv2.INTER_NEAREST)


# 12
def fx_channel_chaos(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("chchaos", f.shape)
    if "perm" not in st or _R.random() < 0.12:
        st["perm"] = [int(v) for v in _R.permutation(3)]
    amp = int(4 + 50 * t)
    ch = cv2.split(f)
    parts = [np.roll(ch[st["perm"][i]], (_ri(-amp // 3, amp // 3 + 1), _ri(-amp, amp + 1)), axis=(0, 1))
             for i in range(3)]
    out = cv2.convertScaleAbs(cv2.merge(parts), alpha=1.4 + t, beta=-40)
    return cv2.addWeighted(out, 0.88, _static(h, w, True), 0.12, 0)


# 13
def fx_hex_dump(f, s):
    t = s / 100
    h, w = f.shape[:2]
    cw = max(4, w // 160)
    ch = cw * 2
    gh, gw = h // ch + 1, w // cw + 1
    g = cv2.resize(_gray(f), (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    r = _R.random((gh, gw)).astype(np.float32)
    v = np.clip(g * (0.5 - 0.35 * t) + r * (0.5 + 0.35 * t), 0, 1)
    v = np.where(v > 0.35, v, 0)
    cell = np.empty((gh, gw, 3), np.float32)
    cell[..., 0] = v * 0.35
    cell[..., 1] = v
    cell[..., 2] = v * 0.3
    rr = _R.random(gh) < 0.05
    cell[rr, :, 2] = v[rr]
    cell[rr, :, 1] = v[rr] * 0.1
    return cv2.resize((cell * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)


# 14
def fx_dead_channel(f, s):
    t = s / 100
    h, w = f.shape[:2]
    n = _static(h, w)
    out = cv2.merge((cv2.convertScaleAbs(n, alpha=0.95), cv2.convertScaleAbs(n, alpha=0.85),
                     cv2.convertScaleAbs(n, alpha=0.7)))
    y = int(((_now() * 0.35) % 1) * h)
    bh = h // 5
    out[y:y + bh] = cv2.convertScaleAbs(out[y:y + bh], alpha=0.55)
    a = 0.04 + 0.22 * (1 - t)
    return cv2.addWeighted(out, 1 - a, cv2.convertScaleAbs(f, alpha=0.8), a, -20)


# 15
def fx_analog_horror(f, s):
    t = s / 100
    h, w = f.shape[:2]
    y, cr, cb = cv2.split(cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb))
    k = int(15 + 80 * t) | 1
    cr = np.roll(cv2.blur(cr, (k, 1)), int(10 + 40 * t), axis=1)
    cb = np.roll(cv2.blur(cb, (k, 1)), -int(10 + 40 * t), axis=1)
    flat = np.full_like(cr, 128)
    cr = cv2.addWeighted(cr, 0.45, flat, 0.55, 0)
    cb = cv2.addWeighted(cb, 0.45, flat, 0.55, 0)
    y = cv2.GaussianBlur(cv2.convertScaleAbs(y, alpha=1.25 + 0.5 * t, beta=-45), (0, 0), 0.8 + 2.5 * t)
    out = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
    y0 = int(((_now() * 0.2) % 1) * h)
    bh = _ri(12, 40)
    out[y0:y0 + bh] = np.roll(out[y0:y0 + bh], 30, axis=1)
    out[y0:y0 + 3] = 230
    return cv2.addWeighted(out, 0.85, _static(h, w, True), 0.07 + 0.1 * t, 0)


# 16
def fx_tracking_error(f, s):
    t = s / 100
    h, w = f.shape[:2]
    mx, my = _ident(h, w)
    y0 = int(h * (0.78 - 0.4 * t))
    sh = np.zeros(h, np.float32)
    ys = np.arange(y0, h, dtype=np.float32)
    k = (ys - y0) / max(1, h - y0)
    sh[y0:] = k * k * (40 + 160 * t) * np.sin(ys * 0.07 + _now() * 6) + _R.normal(0, 6 + 14 * t, len(ys))
    sh[:h // 12] = 6 * np.sin(np.arange(h // 12) * 0.3 + _now() * 9)
    out = cv2.remap(f, mx + sh[:, None], my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    bh = h // 25
    out[y0:y0 + bh] = _static(h, w, True)[y0:y0 + bh]
    return out


# 17
def fx_dread_fog(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = cv2.GaussianBlur(_small(f, 8), (0, 0), 2 + 4 * t)
    bl = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    st = _st("fog", f.shape)
    gh, gw = max(3, h // 90), max(3, w // 90)
    if "a" not in st:
        st["a"] = _R.random((gh, gw)).astype(np.float32)
        st["b"] = _R.random((gh, gw)).astype(np.float32)
        st["k"] = 0.0
    st["k"] += 0.03
    if st["k"] >= 1:
        st["a"], st["b"], st["k"] = st["b"], _R.random((gh, gw)).astype(np.float32), 0.0
    field = st["a"] * (1 - st["k"]) + st["b"] * st["k"]
    fog = (np.clip(cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1) * 255).astype(np.uint8)
    base = cv2.addWeighted(_gray(bl), 0.55 - 0.3 * t, fog, 0.5 + 0.3 * t, 0)
    out = cv2.merge((cv2.convertScaleAbs(base, alpha=0.8), base, cv2.convertScaleAbs(base, alpha=0.85)))
    out = cv2.addWeighted(out, 0.9, _static(h, w, True), 0.1, 0)
    return _vignette(out, 2.0)


# 18
def fx_depth_void(f, s):
    t = s / 100
    h, w = f.shape[:2]
    gamma = round(2.0 + 2.5 * t, 1)
    lut = _cached(("gam", gamma), lambda: (255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8))
    g = cv2.convertScaleAbs(cv2.LUT(_gray(f), lut), alpha=2.2)
    g = cv2.convertScaleAbs(g, alpha=_R.uniform(0.3, 1.6))
    _, n = cv2.threshold(_static(h, w), 252 - int(15 * t), 255, cv2.THRESH_TOZERO)
    out = cv2.add(cv2.merge((cv2.convertScaleAbs(g, alpha=0.4), cv2.convertScaleAbs(g, alpha=0.5), g)), _g3(n))
    return _vignette(out, 2.5)


# 19
def fx_threshold_static(f, s):
    t = s / 100
    h, w = f.shape[:2]
    n = _static(h, w).astype(np.int16) - 128
    v = _gray(f).astype(np.int16) + (n * (0.8 + 1.6 * t)).astype(np.int16)
    m = (v > 128).astype(np.uint8) * 255
    if _R.random() < 0.08:
        m = 255 - m
    return cv2.merge((cv2.convertScaleAbs(m, alpha=0.9), cv2.convertScaleAbs(m, alpha=0.9), m))


# 20
def fx_rorschach(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = cv2.GaussianBlur(cv2.resize(_gray(f), (max(8, w // 6), max(8, h // 6)), interpolation=cv2.INTER_AREA),
                          (0, 0), 3 + 3 * t)
    thr, _ = cv2.threshold(sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, m = cv2.threshold(sm, float(np.clip(thr + _R.uniform(-20, 20), 5, 250)), 255, cv2.THRESH_BINARY_INV)
    gw = m.shape[1] // 2 * 2
    half = m[:, :gw // 2]
    m = np.hstack([half, half[:, ::-1]])
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
    m = cv2.threshold(cv2.GaussianBlur(m, (0, 0), 3), 128, 255, cv2.THRESH_BINARY)[1]
    p = cv2.convertScaleAbs(255 - m, alpha=0.85)
    if t > 0.5:   # blood-ink variant
        out = cv2.merge((p, p, cv2.max(p, cv2.convertScaleAbs(m, alpha=0.6))))
    else:
        out = cv2.merge((p, cv2.convertScaleAbs(p, alpha=0.97), cv2.convertScaleAbs(p, alpha=0.9)))
    return cv2.addWeighted(out, 0.93, _static(h, w, True), 0.07, 0)


# =====================================================================
#  21 - 30   Creatures / organic horror / destruction
# =====================================================================
# 21
def fx_watching_eyes(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("eyes", f.shape)
    eyes = st.setdefault("e", [])
    if _R.random() < 0.15 + 0.6 * t and len(eyes) < 5 + int(35 * t):
        r = _ri(int(min(h, w) * 0.02) + 4, int(min(h, w) * 0.09) + 6)
        eyes.append([_ri(r, w - r), _ri(r, h - r), r, 0, _ri(20, 80)])
    out = cv2.convertScaleAbs(f, alpha=0.22)
    out = cv2.add(out, _g3(cv2.convertScaleAbs(_static(h, w), alpha=0.07)))
    alive = []
    for e in eyes:
        x, y, r, age, life = e
        op = np.sin(np.pi * age / life)
        ry = max(1, int(r * 0.55 * min(1.0, op * 3)))
        cv2.ellipse(out, (x, y), (r, ry), 0, 0, 360, (225, 230, 235), -1, cv2.LINE_AA)
        iris = max(1, int(min(ry, r * 0.45)))
        ix = x + _ri(-r // 5, r // 5 + 1)
        cv2.circle(out, (ix, y), iris, (20, 20, 170), -1, cv2.LINE_AA)
        cv2.circle(out, (ix, y), max(1, iris // 2), (0, 0, 0), -1, cv2.LINE_AA)
        cv2.ellipse(out, (x, y), (r, ry), 0, 0, 360, (0, 0, 0), 2, cv2.LINE_AA)
        e[3] += 1
        if e[3] < life:
            alive.append(e)
    st["e"] = alive
    return out


# 22
def fx_vein_crawl(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("veins", f.shape)
    veins = st.setdefault("v", [])
    maxn = 4 + int(20 * t)
    while len(veins) < maxn:
        side = _ri(0, 4)
        if side == 0:
            x, y, a = _ri(0, w), 0, np.pi / 2
        elif side == 1:
            x, y, a = _ri(0, w), h - 1, -np.pi / 2
        elif side == 2:
            x, y, a = 0, _ri(0, h), 0.0
        else:
            x, y, a = w - 1, _ri(0, h), np.pi
        veins.append({"p": [(x, y)], "a": a + _R.uniform(-0.6, 0.6), "w": _ri(1, 4 + int(3 * t))})
    out = cv2.add(cv2.convertScaleAbs(f, alpha=0.45), (0, 0, int(15 + 40 * t), 0))
    for v in list(veins):
        x, y = v["p"][-1]
        for _ in range(2):
            v["a"] += _R.normal(0, 0.35)
            x += int(np.cos(v["a"]) * 8)
            y += int(np.sin(v["a"]) * 8)
            v["p"].append((x, y))
        if len(v["p"]) > 90:
            del v["p"][:2]
        pts = np.array(v["p"], np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, (10, 10, 150), v["w"], cv2.LINE_AA)
        cv2.polylines(out, [pts], False, (20, 20, 235), 1, cv2.LINE_AA)
        if _R.random() < 0.03 and len(veins) < maxn * 2:
            veins.append({"p": [(x, y)], "a": v["a"] + _R.uniform(-1, 1), "w": 1})
        if not (-20 < x < w + 20 and -20 < y < h + 20):
            veins.remove(v)
    return out


# 23
def fx_stretch_streaks(f, s):
    t = s / 100
    h, w = f.shape[:2]
    base = _mosaic(f, 3 + int(8 * t))
    out = base.copy()
    for _ in range(8 + int(60 * t)):
        if _R.random() < 0.7:
            y = _ri(0, h)
            bh = _ri(1, 2 + int(h * 0.04))
            x0 = _ri(0, w)
            x1 = min(w, x0 + _ri(w // 10, w // 2 + 1))
            out[y:y + bh, x0:x1] = base[y:y + bh, x0:x0 + 1]
        else:
            x = _ri(0, w)
            bw = _ri(1, 2 + int(w * 0.02))
            y0 = _ri(0, h)
            y1 = min(h, y0 + _ri(h // 10, h // 2 + 1))
            out[y0:y1, x:x + bw] = base[y0:y0 + 1, x:x + bw]
    return cv2.addWeighted(out, 0.85, _static(h, w, True), 0.15, 0)


# 24
def fx_pixel_rain(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("prain", f.shape)
    n = 40 + int(160 * t)
    if "x" not in st or len(st["x"]) != n:
        st["x"] = _R.integers(0, w, n)
        st["y"] = _R.uniform(0, h * 1.5, n)
        st["sp"] = _R.uniform(15, 70, n)
        st["L"] = _R.integers(h // 8, h // 2, n)
    out = cv2.convertScaleAbs(f, alpha=0.18)
    stat = _static(h, w)
    for i in range(n):
        x, y, L = int(st["x"][i]), int(st["y"][i]), int(st["L"][i])
        y0, y1 = max(0, y - L), min(h, y)
        if y1 > y0:
            seg = stat[y0:y1, x:x + 3]
            out[y0:y1, x:x + 3, 2] = seg
            out[y0:y1, x:x + 3, 1] = seg // 4
            out[y0:y1, x:x + 3, 0] = seg // 6
        st["y"][i] += st["sp"][i]
        if st["y"][i] - L > h:
            st["x"][i] = _ri(0, w)
            st["y"][i] = 0
            st["sp"][i] = _R.uniform(15, 70)
            st["L"][i] = _ri(h // 8, h // 2)
    return out


# 25
def fx_bloom_burn(f, s):
    t = s / 100
    h, w = f.shape[:2]
    out = cv2.convertScaleAbs(f, alpha=(1.3 + 2.0 * t) * _R.uniform(0.85, 1.15), beta=-20 + 40 * t)
    bloom = cv2.resize(cv2.GaussianBlur(_small(out, 6), (0, 0), 3 + 4 * t), (w, h))
    out = cv2.addWeighted(out, 0.55, bloom, 0.9, 0)
    b, g, r = cv2.split(out)
    k = int(4 + 30 * t)
    out = cv2.merge((np.roll(b, -k, 1), g, np.roll(r, k, 1)))
    return cv2.addWeighted(out, 0.92, _static(h, w, True), 0.08 + 0.1 * t, 0)


# 26
def fx_inverted_dread(f, s):
    t = s / 100
    h, w = f.shape[:2]
    k = 2 + 4 * round(t, 1)

    def make():
        x = np.arange(256) / 255.0
        y = np.clip((x - 0.5) * k + 0.5, 0, 1)
        return (255 * y * y * (3 - 2 * y)).astype(np.uint8)

    g = cv2.LUT(255 - _gray(f), _cached(("scurve", round(t, 1)), make))
    out = cv2.merge((g, cv2.convertScaleAbs(g, alpha=0.85), cv2.convertScaleAbs(g, alpha=0.6)))
    out[::3] = cv2.convertScaleAbs(out[::3], alpha=0.6)
    out = cv2.addWeighted(out, 0.82, _static(h, w, True), 0.18, 0)
    return np.roll(out, (_ri(-3, 4), _ri(-6, 7)), axis=(0, 1))


# 27
def fx_frame_stutter(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("stut", f.shape)
    hist = st.setdefault("h", deque(maxlen=24))
    hist.append(f)
    held = st.get("hold", 0) > 0
    if held:
        st["hold"] -= 1
        out = st["frame"]
    elif _R.random() < 0.08 + 0.3 * t:
        st["hold"] = _ri(2, 8 + int(10 * t))
        st["frame"] = out = hist[_ri(0, len(hist))]
        held = True
    else:
        out = f
        if _R.random() < 0.25 + 0.4 * t:
            out = _roll_bands(f.copy(), 4 + int(12 * t), w // 5)
    if held:
        out = np.roll(out, (_ri(-8, 9), _ri(-30, 31)), axis=(0, 1))
        out = cv2.addWeighted(out, 0.82, _static(h, w, True), 0.18, 0)
    return out


# 28
def fx_slitscan_horror(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("slit", f.shape)
    hist = st.setdefault("h", deque(maxlen=16))
    hist.append(f)
    n = 24
    out = f.copy()
    for i in range(n):
        x0, x1 = i * w // n, (i + 1) * w // n
        lag = int(abs(np.sin(i * 0.35 + _now() * 2)) * (len(hist) - 1) * (0.3 + 0.7 * t))
        out[:, x0:x1] = np.roll(hist[-1 - lag][:, x0:x1], int((10 + 80 * t) * np.sin(i * 0.5 + _now() * 3)), axis=0)
    return cv2.addWeighted(out, 0.9, _static(h, w, True), 0.1, 0)


# 29
def fx_scream_zoom(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("scream", f.shape)
    if st.get("b", 0) <= 0 and _R.random() < 0.04 + 0.12 * t:
        st["b"] = _ri(4, 10 + int(10 * t))
    b = st.get("b", 0)
    if b <= 0:
        return _vignette(cv2.convertScaleAbs(np.roll(f, (_ri(-2, 3), _ri(-3, 4)), axis=(0, 1)), alpha=0.7), 1.5)
    st["b"] = b - 1
    sm = _small(f, 2)
    sh, sw = sm.shape[:2]
    acc = np.zeros(sm.shape, np.float32)
    z = 0.04 + 0.25 * t * min(1.0, b / 6)
    for u in np.linspace(0, 1, 6):
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), 0, 1 + z * u)
        cv2.accumulate(cv2.warpAffine(sm, M, (sw, sh), borderMode=cv2.BORDER_REFLECT), acc)
    out = cv2.resize(cv2.convertScaleAbs(acc, alpha=1 / 6), (w, h))
    out = cv2.convertScaleAbs(out, alpha=1.5, beta=-30)
    if _R.random() < 0.5:
        out = cv2.addWeighted(out, 0.6, np.full_like(out, (0, 0, 255)), 0.4, 0)
    return cv2.addWeighted(out, 0.85, _static(h, w, True), 0.15, 0)


# 30
def fx_feedback_tunnel(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("fbt", f.shape)
    prev = st.get("prev")
    if prev is None:
        st["prev"] = f
        return f
    M = cv2.getRotationMatrix2D((w / 2 + _R.normal(0, 2), h / 2), (0.4 + 2.2 * t) * np.sin(_now()),
                                1.015 + 0.05 * t)
    wp = cv2.warpAffine(prev, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    k = 0.55 + 0.4 * t
    out = cv2.addWeighted(f, 1 - k, wp, k, 0)
    if _R.random() < 0.06:
        out = cv2.merge((out[..., 1], out[..., 2], out[..., 0]))
    out = cv2.addWeighted(out, 0.97, _static(h, w, True), 0.03, 0)
    st["prev"] = out
    return out


# =====================================================================
#  31 - 40   Geometry / pattern destruction
# =====================================================================
# 31
def fx_fractured_mirror(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("fract", f.shape)
    if "strips" not in st or _R.random() < 0.08 + 0.1 * t:
        strips, x = [], 0
        while x < w:
            sw = _ri(8, max(12, int(w * (0.15 - 0.09 * t))))
            strips.append((x, min(w, x + sw), _ri(0, 4), _ri(-h // 4, h // 4 + 1)))
            x += sw
        st["strips"] = strips
    out = f.copy()
    for x0, x1, mode, dy in st["strips"]:
        p = f[:, x0:x1]
        if mode == 1:
            p = p[:, ::-1]
        elif mode == 2:
            p = p[::-1]
        elif mode == 3:
            p = 255 - p[::-1, ::-1]
        out[:, x0:x1] = np.roll(p, dy, axis=0)
    return out


# 32
def fx_dither_dread(f, s):
    t = s / 100
    h, w = f.shape[:2]

    def make():
        b = np.array([[0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26],
                      [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
                      [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25],
                      [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21]], np.int16)
        return np.tile(b * 4, (h // 8 + 1, w // 8 + 1))[:h, :w]

    thr = _cached(("bayer", h, w), make)
    g = cv2.convertScaleAbs(_gray(f), alpha=1.3, beta=-20).astype(np.int16)
    if t > 0.3:
        g += ((_static(h, w).astype(np.int16) - 128) * (2 * t)).astype(np.int16)
    m = (g > thr).astype(np.uint8) * 255
    out = cv2.merge((cv2.convertScaleAbs(m, alpha=0.8), cv2.convertScaleAbs(m, alpha=0.86),
                     cv2.convertScaleAbs(m, alpha=0.92)))
    return cv2.add(out, (5, 0, 55, 0))


# 33
def fx_glyph_corrupt(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("glyph", f.shape)
    if "pats" not in st or _R.random() < 0.1:
        pats = np.zeros((10, 64), np.uint8)
        for lvl in range(10):
            pats[lvl, _R.permutation(64)[:int(lvl / 9 * 64 * 0.8)]] = 1
        st["pats"] = pats.reshape(10, 8, 8)
    gh, gw = h // 8, w // 8
    g = cv2.resize(_gray(f), (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    lv = np.clip(g * 9 + _R.normal(0, 1 + 3 * t, g.shape), 0, 9).astype(np.int32)
    m = st["pats"][lv].transpose(0, 2, 1, 3).reshape(gh * 8, gw * 8) * 255
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    if _R.random() < 0.05:
        return cv2.merge((cv2.convertScaleAbs(m, alpha=0.1), cv2.convertScaleAbs(m, alpha=0.1), m))
    return cv2.merge((cv2.convertScaleAbs(m, alpha=0.3), m, cv2.convertScaleAbs(m, alpha=0.35)))


# 34
def fx_hallucination(f, s):
    t = s / 100
    h, w = f.shape[:2]
    gh, gw = h // 24 + 2, w // 24 + 2
    A = 15 + 110 * t
    dx = cv2.resize((_R.random((gh, gw)).astype(np.float32) - 0.5) * 2 * A, (w, h))
    dy = cv2.resize((_R.random((gh, gw)).astype(np.float32) - 0.5) * 2 * A, (w, h))
    mx, my = _ident(h, w)
    out = cv2.remap(f, mx + dx, my + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    k = int(3 + 10 * t)
    b, g, r = cv2.split(out)
    return cv2.merge((np.roll(b, -k, 1), g, np.roll(r, k, 1)))


# 35
def fx_burnt_film(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = cv2.convertScaleAbs(_gray(f), alpha=1.2, beta=-10)
    fl = _R.uniform(0.7, 1.15)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.45 * fl), cv2.convertScaleAbs(g, alpha=0.75 * fl),
                     cv2.convertScaleAbs(g, alpha=1.0 * fl)))
    for _ in range(3 + int(14 * t)):
        x = _ri(0, w)
        y0 = _ri(0, h)
        out[y0:y0 + _ri(h // 6, h), x:x + 1] = 235 if _R.random() < 0.6 else 15
    for _ in range(2 + int(8 * t)):
        cv2.circle(out, (_ri(0, w), _ri(0, h)), _ri(3, 6 + int(h * 0.04)), (10, 20, 35), -1)
    st = _st("burn", f.shape)
    holes = st.setdefault("h", [])
    if len(holes) < 1 + int(3 * t) and _R.random() < 0.08:
        holes.append([_ri(0, w), _ri(0, h), 4])
    for hole in list(holes):
        x, y, r = hole
        cv2.circle(out, (x, y), r + 14, (10, 60, 180), 10, cv2.LINE_AA)
        cv2.circle(out, (x, y), r + 6, (0, 150, 255), 4, cv2.LINE_AA)
        cv2.circle(out, (x, y), r, (0, 0, 0), -1, cv2.LINE_AA)
        hole[2] += 3 + int(6 * t)
        if hole[2] > max(h, w):
            holes.remove(hole)
    return cv2.addWeighted(out, 0.88, _static(h, w, True), 0.12, 0)


# 36
def fx_cctv_death(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("cctv", f.shape)
    if st.get("freeze", 0) > 0:
        st["freeze"] -= 1
        src = st["fr"]
    else:
        src = st["fr"] = f
        if _R.random() < 0.03 + 0.12 * t:
            st["freeze"] = _ri(3, 15)
    k = 3 + int(4 * t)
    sm = cv2.resize(_gray(src), (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA)
    g = cv2.convertScaleAbs(cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST), alpha=0.7, beta=20)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.55), cv2.convertScaleAbs(g, alpha=0.9),
                     cv2.convertScaleAbs(g, alpha=0.65)))
    stat = _static(h, w, True)
    for _ in range(2 + int(8 * t)):
        y = _ri(0, h)
        out[y:y + 1] = stat[y:y + 1]
    if _R.random() < 0.05 + 0.2 * t:
        _roll_bands(out, 8, w // 4)
    sc = max(0.5, h / 700)
    cv2.putText(out, time.strftime("CAM 07  %d-%m-%Y  %H:%M:%S"), (20, h - 24),
                cv2.FONT_HERSHEY_SIMPLEX, sc, (230, 230, 230), 1 + int(sc), cv2.LINE_AA)
    if int(_now() * 2) % 2:
        cv2.circle(out, (int(30 * sc) + 10, int(36 * sc) + 6), int(9 * sc) + 2, (0, 0, 230), -1, cv2.LINE_AA)
        cv2.putText(out, "REC", (int(52 * sc) + 14, int(46 * sc) + 6), cv2.FONT_HERSHEY_SIMPLEX, sc,
                    (230, 230, 230), 1 + int(sc), cv2.LINE_AA)
    return _vignette(out, 1.4)


# 37
def fx_blackout_strobe(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("strobe", f.shape)
    if st.get("left", 0) <= 0:
        r = _R.random()
        if r < 0.3 + 0.3 * t:
            st["mode"] = 0
        elif r < 0.8:
            st["mode"] = 1
        elif r < 0.92:
            st["mode"] = 2
        else:
            st["mode"] = 3
        st["left"] = _ri(1, 3 + int(4 * (1 - t)))
    st["left"] -= 1
    mode = st["mode"]
    if mode == 0:
        return cv2.convertScaleAbs(_static(h, w, True), alpha=0.04)
    if mode == 1:
        out = cv2.convertScaleAbs(np.roll(f, (_ri(-6, 7), _ri(-40, 41)), axis=(0, 1)), alpha=0.35)
        return _roll_bands(out, 6, w // 5)
    if mode == 2:
        return cv2.addWeighted(_static(h, w, True), 0.7, 255 - f, 0.3, 0)
    g = 255 - _gray(f)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.1), cv2.convertScaleAbs(g, alpha=0.2), g))
    return _roll_bands(out, 20, w // 3)


# 38
def fx_fluted_glass(f, s):
    t = s / 100
    ph = _now() * 2
    A = 10 + 70 * t
    P = max(16, int(90 - 70 * t))

    def build(xs, ys, w, h):
        strip = np.floor(xs / P)
        loc = xs / P - strip
        return (strip * P + (1 - loc) * P + A * np.sin(strip * 1.7 + ph),
                ys + A * 0.5 * np.sin(strip * 0.9 + ph * 1.3))

    return _rm(f, build)


# 39
def fx_shatter_cells(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("shatter", f.shape)
    gh, gw = max(4, h // 4), max(4, w // 4)
    n = 18 + int(40 * t)
    if "lab" not in st or st.get("n") != n or _R.random() < 0.04:
        sx = _R.uniform(0, gw, n).astype(np.float32)
        sy = _R.uniform(0, gh, n).astype(np.float32)
        X, Y = np.meshgrid(np.arange(gw, dtype=np.float32), np.arange(gh, dtype=np.float32))
        d = (X[..., None] - sx) ** 2 + (Y[..., None] - sy) ** 2
        st["lab"] = d.argmin(axis=2)
        st["n"] = n
        st["dx"] = np.zeros(n, np.float32)
        st["dy"] = np.zeros(n, np.float32)
    A = 8 + 60 * t
    st["dx"] = 0.8 * st["dx"] + 0.2 * _R.normal(0, A, n).astype(np.float32)
    st["dy"] = 0.8 * st["dy"] + 0.2 * _R.normal(0, A, n).astype(np.float32)
    lab = st["lab"]
    mx, my = _ident(h, w)
    mxs = cv2.resize(st["dx"][lab], (w, h), interpolation=cv2.INTER_NEAREST) + mx
    mys = cv2.resize(st["dy"][lab], (w, h), interpolation=cv2.INTER_NEAREST) + my
    out = cv2.remap(f, mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    edge = ((lab != np.roll(lab, 1, 0)) | (lab != np.roll(lab, 1, 1))).astype(np.uint8) * 255
    edge = cv2.resize(edge, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(out, out, mask=255 - edge)


# 40
def fx_pixel_rot(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("rot", f.shape)
    gh, gw = max(4, h // 6), max(4, w // 6)
    m = st.get("m")
    if m is None or m.shape != (gh, gw):
        m = np.zeros((gh, gw), np.uint8)
    for _ in range(_ri(0, 2 + int(3 * t))):
        m[_ri(0, gh), _ri(0, gw)] = 255
    spread = _R.random((gh, gw)) < (0.06 + 0.2 * t)
    m = np.where(spread, cv2.dilate(m, np.ones((3, 3), np.uint8)), m).astype(np.uint8)
    if m.mean() / 255 > 0.7:
        m[:] = 0
    st["m"] = m
    big = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    rot = cv2.convertScaleAbs(_static(h, w, True), alpha=0.5)
    out = f.copy()
    cv2.copyTo(rot, big, out)
    return out


# =====================================================================
#  41 - 50   Lens / time / palette / text
# =====================================================================
# 41
def fx_lens_rot(f, s):
    t = s / 100
    h, w = f.shape[:2]
    k = 0.3 + 1.2 * t
    pulse = 0.8 + 0.2 * np.sin(_now() * 2)

    def build(xs, ys, w, h):
        nx, ny = (xs - w / 2) / (w / 2), (ys - h / 2) / (h / 2)
        d = 1 + k * (nx * nx + ny * ny) * pulse
        return w / 2 + nx * (w / 2) * d, h / 2 + ny * (h / 2) * d

    out = _rm(f, build)
    bl = cv2.resize(cv2.GaussianBlur(_small(out, 4), (0, 0), 2 + 3 * t), (w, h))
    m = _radial(h, w)
    out = cv2.add(cv2.multiply(out, 255 - m, scale=1 / 255), cv2.multiply(bl, m, scale=1 / 255))
    out = cv2.addWeighted(out, 0.85, np.full_like(out, (20, 90, 70)), 0.15, 0)
    return _vignette(out, 2.0)


# 42
def fx_radial_smear(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = _small(f, 2)
    sh, sw = sm.shape[:2]
    acc = np.zeros(sm.shape, np.float32)
    ang = (1 + 6 * t) * np.sin(_now() * 1.7)
    z = 0.03 + 0.22 * t
    for u in np.linspace(0, 1, 6):
        M = cv2.getRotationMatrix2D((sw / 2, sh / 2), ang * u, 1 + z * u)
        cv2.accumulate(cv2.warpAffine(sm, M, (sw, sh), borderMode=cv2.BORDER_REFLECT), acc)
    out = cv2.resize(cv2.convertScaleAbs(acc, alpha=1 / 6), (w, h))
    return cv2.addWeighted(out, 0.9, _static(h, w, True), 0.1, 0)


# 43
def fx_entropy_decay(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("entropy", f.shape)
    now = _now()
    if "t0" not in st:
        st["t0"] = now
    period = 14 - 9 * t
    p = (now - st["t0"]) / period
    if p >= 1:
        st["t0"], st["flash"], p = now, 3, 0.0
    out = _mosaic(f, 1 + int(p * 12)).copy()
    _roll_bands(out, int(p * 30), max(1, int(w * p * 0.4)))
    a = 0.8 * p ** 1.5
    out = cv2.addWeighted(out, 1 - a, _static(h, w, True), a, 0)
    if p > 0.6:
        k = min(1.0, (p - 0.6) * 2.5)
        out = cv2.addWeighted(out, 1 - k, _g3(_gray(out)), k, 0)
    if st.get("flash", 0) > 0:
        st["flash"] -= 1
        out = 255 - out
    return out


# 44
def fx_cursed_palette(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("cpal", f.shape)
    if "lut" not in st or _now() > st["next"]:
        cols = []
        for i, v in enumerate((10, 120, 200, 255)):
            sat = 255 if i < 3 else _ri(0, 120)
            c = cv2.cvtColor(np.uint8([[[_ri(0, 180), sat, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
            cols.append(tuple(int(x) for x in c))
        st["lut"] = _lut_stops(list(zip((0, 85, 170, 255), cols)))
        st["next"] = _now() + _R.uniform(0.15, 0.7)
    levels = max(3, int(6 - 3 * t))
    q = 256 // levels
    g = (cv2.convertScaleAbs(_gray(f), alpha=1.5, beta=-30) // q) * q
    out = cv2.LUT(_g3(g.astype(np.uint8)), st["lut"])
    return cv2.addWeighted(out, 0.88, _static(h, w, True), 0.12, 0)


# 45
def fx_null_signal(f, s):
    t = s / 100
    h, w = f.shape[:2]
    out = np.zeros_like(f)
    for _ in range(2 + int(10 * t)):
        y = _ri(0, h)
        bh = _ri(1, 2 + int(h * 0.03))
        x0 = _ri(0, w // 2)
        x1 = _ri(x0 + w // 8, w + 1)
        out[y:y + bh, x0:x1] = cv2.convertScaleAbs(np.roll(f[y:y + bh, x0:x1], _ri(-40, 41), axis=1),
                                                   alpha=_R.uniform(0.5, 1.6))
    for _ in range(_ri(0, 2 + int(3 * t))):
        out[_ri(0, h):][:1] = _ri(120, 256)
    return cv2.add(out, _g3(cv2.convertScaleAbs(_static(h, w), alpha=0.05 + 0.06 * t)))


# 46
def fx_spectral_blotch(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("blot", f.shape)
    gh, gw = max(3, h // 110), max(3, w // 110)
    if "a" not in st:
        st["a"] = _R.random((gh, gw)).astype(np.float32)
        st["b"] = _R.random((gh, gw)).astype(np.float32)
        st["k"] = 0.0
    st["k"] += 0.03
    if st["k"] >= 1:
        st["a"], st["b"], st["k"] = st["b"], _R.random((gh, gw)).astype(np.float32), 0.0
    field = st["a"] * (1 - st["k"]) + st["b"] * st["k"]
    big = (np.clip(cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1) * 255).astype(np.uint8)
    m = cv2.threshold(big, int((0.62 - 0.25 * t) * 255), 255, cv2.THRESH_BINARY)[1]
    b, g, r = cv2.split(255 - f)
    inside = cv2.addWeighted(cv2.merge((r, b, g)), 0.55, _static(h, w, True), 0.45, 0)
    out = cv2.convertScaleAbs(f, alpha=0.25)
    cv2.copyTo(inside, m, out)
    return out


# 47
def fx_infrared_corruption(f, s):
    t = s / 100
    h, w = f.shape[:2]
    a = 0.3 + 0.5 * t
    g = cv2.addWeighted(_gray(f), 1 - a, _static(h, w), a, 0)
    out = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    return _roll_bands(out, 3 + int(15 * t), w // 5)


# 48
_WORDS = ("RUN", "BEHIND YOU", "DON'T LOOK", "IT SEES YOU", "HELP ME", "LEAVE", "WAKE UP", "NOT ALONE")


def fx_subliminal_words(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("words", f.shape)
    if st.get("left", 0) > 0:
        st["left"] -= 1
    elif _R.random() < 0.03 + 0.1 * t:
        st.update(left=_ri(1, 4), word=_WORDS[_ri(0, len(_WORDS))], fx=_R.random(), fy=_R.random(),
                  scale=_R.uniform(1.5, 4) * h / 720, red=_R.random() < 0.5, inv=_R.random() < 0.3)
    g = cv2.convertScaleAbs(_gray(f), alpha=0.35)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.7), cv2.convertScaleAbs(g, alpha=0.8), g))
    out = cv2.addWeighted(out, 0.82, _static(h, w, True), 0.18, 0)
    if st.get("left", 0) > 0:
        if st["inv"]:
            out = 255 - out
        th = max(2, int(st["scale"] * 2))
        (tw, tht), _ = cv2.getTextSize(st["word"], cv2.FONT_HERSHEY_DUPLEX, st["scale"], th)
        x = max(5, int((w - tw) * st["fx"]))
        y = max(tht + 5, int(h * (0.15 + 0.75 * st["fy"])))
        cv2.putText(out, st["word"], (x + 4, y + 4), cv2.FONT_HERSHEY_DUPLEX, st["scale"], (0, 0, 0), th + 2, cv2.LINE_AA)
        col = (20, 20, 220) if st["red"] else (235, 235, 245)
        cv2.putText(out, st["word"], (x, y), cv2.FONT_HERSHEY_DUPLEX, st["scale"], col, th, cv2.LINE_AA)
    return out


# 49
def fx_inverted_ghost(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("ighost", f.shape)
    hist = st.setdefault("h", deque(maxlen=14))
    hist.append(f)
    a = 0.35 + 0.4 * t
    out = cv2.addWeighted(f, 1 - a, cv2.bitwise_not(cv2.flip(hist[0], -1)), a, -20)
    out = cv2.addWeighted(out, 0.8, cv2.flip(hist[len(hist) // 2], 1), 0.2, 0)
    return cv2.addWeighted(out, 0.5, _g3(_gray(out)), 0.5, 0)


# 50
def fx_jpeg_death(f, s):
    t = s / 100
    h, w = f.shape[:2]
    sm = _small(f, 2)
    ok, buf = cv2.imencode(".jpg", sm, [cv2.IMWRITE_JPEG_QUALITY, max(1, int(14 - 12 * t))])
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else sm
    if dec is None or dec.shape != sm.shape:
        dec = sm
    sh = dec.shape[0]
    for _ in range(2 + int(18 * t)):
        y = _ri(0, sh // 16) * 16
        dec[y:y + 16] = np.roll(dec[y:y + 16], _ri(-6, 7) * 16, axis=1)
    return cv2.resize(dec, (w, h), interpolation=cv2.INTER_NEAREST)


# =====================================================================
#  Registry (names appear in the Effect drop-down)
# =====================================================================
_RAW = {
    "Static Storm": fx_static_storm,
    "Tile Scramble": fx_tile_scramble,
    "Void Noise": fx_void_noise,
    "Drip Smear": fx_drip_smear,
    "Edge Ghost": fx_edge_ghost,
    "Datamosh Smear": fx_datamosh_smear,
    "Bitcrush Color": fx_bitcrush_color,
    "Cursed Mosaic": fx_cursed_mosaic,
    "Scan Tear": fx_scan_tear,
    "Row Scramble": fx_row_scramble,
    "Column Scramble": fx_column_scramble,
    "Channel Chaos": fx_channel_chaos,
    "Hex Dump": fx_hex_dump,
    "Dead Channel": fx_dead_channel,
    "Analog Horror": fx_analog_horror,
    "Tracking Error": fx_tracking_error,
    "Dread Fog": fx_dread_fog,
    "Depth Void": fx_depth_void,
    "Threshold Static": fx_threshold_static,
    "Rorschach": fx_rorschach,
    "Watching Eyes": fx_watching_eyes,
    "Vein Crawl": fx_vein_crawl,
    "Stretch Streaks": fx_stretch_streaks,
    "Pixel Rain": fx_pixel_rain,
    "Bloom Burn": fx_bloom_burn,
    "Inverted Dread": fx_inverted_dread,
    "Frame Stutter": fx_frame_stutter,
    "Slitscan Horror": fx_slitscan_horror,
    "Scream Zoom": fx_scream_zoom,
    "Feedback Tunnel": fx_feedback_tunnel,
    "Fractured Mirror": fx_fractured_mirror,
    "Dither Dread": fx_dither_dread,
    "Glyph Corrupt": fx_glyph_corrupt,
    "Hallucination": fx_hallucination,
    "Burnt Film": fx_burnt_film,
    "CCTV Death": fx_cctv_death,
    "Blackout Strobe": fx_blackout_strobe,
    "Fluted Glass": fx_fluted_glass,
    "Shatter Cells": fx_shatter_cells,
    "Pixel Rot": fx_pixel_rot,
    "Lens Rot": fx_lens_rot,
    "Radial Smear": fx_radial_smear,
    "Entropy Decay": fx_entropy_decay,
    "Cursed Palette": fx_cursed_palette,
    "Null Signal": fx_null_signal,
    "Spectral Blotch": fx_spectral_blotch,
    "Infrared Corruption": fx_infrared_corruption,
    "Subliminal Words": fx_subliminal_words,
    "Inverted Ghost": fx_inverted_ghost,
    "JPEG Death": fx_jpeg_death,
}


def _guard(fx):
    """Guarantee same size / uint8 / BGR / contiguous output (the video writer needs it)."""
    def wrapper(f, s):
        out = fx(f, s)
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        if out.shape != f.shape:
            out = cv2.resize(out, (f.shape[1], f.shape[0]))
        return np.ascontiguousarray(out)
    wrapper.__name__ = fx.__name__
    return wrapper


HORROR_EFFECTS = {name: _guard(fx) for name, fx in _RAW.items()}
assert len(HORROR_EFFECTS) == 50
