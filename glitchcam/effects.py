import time
import cv2
import numpy as np

# =====================================================================
#  Helpers (cached buffers so effects stay fast enough for live preview)
# =====================================================================
_NOISE_CACHE = {}
_GNOISE_CACHE = {}
_GRIDS = {}
_VIG = {}
_STATE = {}
_LUTS = {}


def _now():
    return time.monotonic()


def _noise(h, w, strength):
    # Generating random noise for every frame is slow; reuse a few pre-made patterns.
    key = (h, w, strength)
    bank = _NOISE_CACHE.get(key)
    if bank is None:
        _NOISE_CACHE.clear()
        bank = [np.random.randint(0, strength, (h, w, 3), dtype=np.uint8) for _ in range(6)]
        _NOISE_CACHE[key] = bank
    n = bank[np.random.randint(len(bank))]
    return np.roll(n, (np.random.randint(h), np.random.randint(w)), axis=(0, 1))


def _gnoise(h, w):
    """Full-range grayscale static (h, w), reused from a small bank."""
    bank = _GNOISE_CACHE.get((h, w))
    if bank is None:
        _GNOISE_CACHE.clear()
        bank = [np.random.randint(0, 256, (h, w), dtype=np.uint8) for _ in range(6)]
        _GNOISE_CACHE[(h, w)] = bank
    n = bank[np.random.randint(len(bank))]
    return np.roll(n, (np.random.randint(h), np.random.randint(w)), axis=(0, 1))


def _st(name, shape):
    """Per-effect state; reset automatically when the frame size changes."""
    s = _STATE.get(name)
    if s is None or s.get("shape") != shape:
        s = {"shape": shape}
        _STATE[name] = s
    return s


def _vig(h, w, p):
    key = (h, w, round(p, 1))
    v = _VIG.get(key)
    if v is None:
        if len(_VIG) > 8:
            _VIG.clear()
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        v = np.clip(1 - 0.5 * p * (x * x + y * y), 0, 1)[..., None]
        _VIG[key] = v
    return v


def _apply_vig(out, p=1.0):
    h, w = out.shape[:2]
    return (out * _vig(h, w, p)).astype(np.uint8)


def _grid(h, w):
    g = _GRIDS.get((h, w))
    if g is None:
        _GRIDS.clear()
        sh, sw = max(2, h // 4), max(2, w // 4)
        xs = np.linspace(0, w - 1, sw, dtype=np.float32)
        ys = np.linspace(0, h - 1, sh, dtype=np.float32)
        g = np.meshgrid(xs, ys)
        _GRIDS[(h, w)] = g
    return g


def _warp(f, build):
    """Geometry warp: build(xs, ys, w, h) works on a quarter-res grid in full-res pixel units."""
    h, w = f.shape[:2]
    xs, ys = _grid(h, w)
    mx, my = build(xs, ys, w, h)
    mx = cv2.resize(mx.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(my.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def _lut_from_stops(stops):
    """stops: [(position 0-255, (B, G, R)), ...] -> (256,1,3) uint8 lookup table."""
    pos = [p for p, _ in stops]
    lut = np.zeros((256, 1, 3), np.uint8)
    for c in range(3):
        lut[:, 0, c] = np.interp(np.arange(256), pos, [col[c] for _, col in stops]).astype(np.uint8)
    return lut


# =====================================================================
#  30 new effects.  Each: fx(frame_bgr, strength 1..100) -> frame_bgr
# =====================================================================

# 1
def fx_ghost_trails(f, s):
    st = _st("ghost", f.shape)
    prev = st.get("prev")
    a = min(0.93, 0.45 + 0.5 * s / 100)
    out = f if prev is None else cv2.addWeighted(f, 1 - a, prev, a, 0)
    st["prev"] = out
    return out


# 2
def fx_horror_red(f, s):
    t = s / 100
    g = cv2.convertScaleAbs(_gray(f), alpha=1.1 + 0.9 * t, beta=-35 * t)
    flick = np.random.uniform(0.85, 1.05)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.06),
                     cv2.convertScaleAbs(g, alpha=0.14),
                     cv2.convertScaleAbs(g, alpha=flick)))
    return _apply_vig(out, 1.0 + 1.5 * t)


# 3
def fx_night_vision(f, s):
    t = s / 100
    h, w = f.shape[:2]
    g = cv2.convertScaleAbs(_gray(f), alpha=1.5 + t, beta=25)
    g = cv2.addWeighted(g, 1.0, _gnoise(h, w), 0.12 + 0.3 * t, -10)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.12),
                     g,
                     cv2.convertScaleAbs(g, alpha=0.25)))
    out[::3] = (out[::3] * 0.7).astype(np.uint8)
    return _apply_vig(out, 1.6)


# 4
def fx_thermal(f, s):
    t = s / 100
    g = cv2.GaussianBlur(_gray(f), (0, 0), 1 + 3 * t)
    g = cv2.convertScaleAbs(g, alpha=1.0 + 0.8 * t)
    return cv2.applyColorMap(g, cv2.COLORMAP_JET)


# 5
def fx_negative_flicker(f, s):
    t = s / 100
    if np.random.rand() < 0.05 + 0.35 * t:
        return cv2.bitwise_not(f)
    h = f.shape[0]
    out = f.copy()
    for _ in range(1 + int(5 * t)):
        y = np.random.randint(0, h)
        bh = np.random.randint(4, 12 + int(60 * t))
        out[y:y + bh] = 255 - out[y:y + bh]
    return out


# 6
def fx_blood_drip(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("blood", f.shape)
    drips = st.setdefault("drips", [])
    if np.random.rand() < 0.12 + 0.5 * t and len(drips) < 40 + int(80 * t):
        drips.append([np.random.randint(0, max(1, w - 12)), np.random.randint(4, 12),
                      np.random.randint(0, max(1, int(h * 0.6))), 0.0, np.random.uniform(2, 7)])
    out = f.copy()
    out[..., 2] = np.minimum(out[..., 2].astype(np.uint16) + int(40 * t), 255).astype(np.uint8)
    out[..., 1] = (out[..., 1] * (1 - 0.3 * t)).astype(np.uint8)
    out[..., 0] = (out[..., 0] * (1 - 0.3 * t)).astype(np.uint8)
    blood = np.array([10, 10, 170], np.float32)
    alive = []
    for d in drips:
        x, wd, y0, L, sp = d
        y1 = min(h, int(y0 + L))
        if y1 > y0:
            seg = out[y0:y1, x:x + wd].astype(np.float32)
            out[y0:y1, x:x + wd] = (seg * 0.2 + blood * 0.8).astype(np.uint8)
            cv2.circle(out, (x + wd // 2, y1), wd // 2 + 1, (5, 5, 120), -1)
        d[3] = L + sp * (0.6 + t)
        if y0 + d[3] < h + 20:
            alive.append(d)
    st["drips"] = alive
    return out


# 7
def fx_vertical_hold(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("vhold", f.shape)
    if np.random.rand() < 0.03 + 0.12 * t:
        st["speed"] = np.random.randint(12, 70) * np.random.choice([-1, 1])
    st["off"] = st.get("off", 0) + st.get("speed", 0)
    st["speed"] = st.get("speed", 0) * 0.92
    off = int(st["off"]) % h
    out = np.roll(f, off, axis=0)
    bar = int(6 + 30 * t)
    y1 = min(h, off + bar)
    out[off:y1] = (out[off:y1] * 0.15).astype(np.uint8)
    y0 = max(0, off - bar)
    if off - y0 > 0:
        out[y0:off] = np.roll(out[y0:off], np.random.randint(-30, 31), axis=1)
    return out


# 8
def fx_datamosh_blocks(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("mosh", f.shape)
    bs = 48
    gh, gw = (h + bs - 1) // bs, (w + bs - 1) // bs
    prev = st.get("prev")
    if prev is None:
        st["prev"] = f
        st["mask"] = np.zeros((gh, gw), bool)
        return f
    r = np.random.rand(gh, gw)
    mask = (st["mask"] & (r > 0.12)) | (np.random.rand(gh, gw) < 0.02 + 0.12 * t)
    st["mask"] = mask
    m = cv2.resize(mask.astype(np.uint8), (gw * bs, gh * bs), interpolation=cv2.INTER_NEAREST)[:h, :w].astype(bool)
    out = np.where(m[..., None], prev, f)
    st["prev"] = np.roll(out, (np.random.randint(-3, 4), np.random.randint(-3, 4)), axis=(0, 1))
    return out


# 9
def fx_pixel_sort(f, s):
    t = s / 100
    h, w = f.shape[:2]
    out = f.copy()
    g = _gray(f)
    for _ in range(3 + int(14 * t)):
        bh = np.random.randint(2, 8 + int(14 * t))
        y = np.random.randint(0, max(1, h - bh))
        x0 = np.random.randint(0, w // 2)
        x1 = np.random.randint(min(w, x0 + w // 8), w + 1)
        idx = np.argsort(g[y:y + bh, x0:x1], axis=1)
        out[y:y + bh, x0:x1] = np.take_along_axis(out[y:y + bh, x0:x1], idx[..., None], axis=1)
    return out


# 10
def fx_chromatic_aberration(f, s):
    t = s / 100
    h, w = f.shape[:2]
    k = 1 + 0.004 + 0.035 * t
    b, g, r = cv2.split(f)

    def zoom(c, z):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z)
        return cv2.warpAffine(c, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return cv2.merge((zoom(b, k), g, zoom(r, 1 / k)))


# 11
def fx_wave_distortion(f, s):
    t = s / 100
    ph = _now() * 3
    A = 3 + 40 * t

    def build(xs, ys, w, h):
        return xs + A * np.sin(ys * 0.035 + ph), ys + 0.25 * A * np.sin(xs * 0.02 + ph * 0.7)

    return _warp(f, build)


# 12
def fx_vortex(f, s):
    t = s / 100
    tm = _now()

    def build(xs, ys, w, h):
        dx, dy = xs - w / 2, ys - h / 2
        r = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)
        R = min(h, w) * 0.6
        ang2 = ang + (0.5 + 5 * t) * np.exp(-(r / R) ** 2) * np.sin(tm * 1.5)
        return w / 2 + r * np.cos(ang2), h / 2 + r * np.sin(ang2)

    return _warp(f, build)


# 13
def fx_fisheye(f, s):
    t = s / 100
    pulse = 0.75 + 0.25 * np.sin(_now() * 2.5)

    def build(xs, ys, w, h):
        dx, dy = xs - w / 2, ys - h / 2
        r = np.sqrt(dx * dx + dy * dy)
        R = min(h, w) * 0.7
        k = 1 - 0.85 * t * pulse * np.clip(1 - (r / R) ** 2, 0, 1)
        return w / 2 + dx * k, h / 2 + dy * k

    return _warp(f, build)


# 14
def fx_kaleidoscope(f, s):
    h, w = f.shape[:2]
    out = f.copy()
    out[:, w - w // 2:] = f[:, :w // 2][:, ::-1]
    if s > 33:
        out[h - h // 2:] = out[:h // 2][::-1]
    if s > 66:
        out = cv2.addWeighted(out, 0.6, out[:, ::-1], 0.4, 0)
    return out


# 15
def fx_double_vision(f, s):
    t = s / 100
    off = int((6 + 45 * t) * (0.6 + 0.4 * np.sin(_now() * 4)))
    a = np.roll(f, (int(off * 0.3), off), axis=(0, 1))
    b = np.roll(f, (-int(off * 0.3), -off), axis=(0, 1))
    out = cv2.addWeighted(f, 0.55, a, 0.35, 0)
    return cv2.addWeighted(out, 0.9, b, 0.3, 0)


# 16
def fx_neon_edges(f, s):
    t = s / 100
    h, w = f.shape[:2]
    small = cv2.resize(f, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(_gray(small), (3, 3), 0)
    e = cv2.Canny(g, int(max(10, 110 - 70 * t)), int(max(30, 220 - 100 * t)))
    glow = cv2.GaussianBlur(e, (0, 0), 2 + 4 * t)
    e = cv2.dilate(e, None)
    layer = cv2.resize(cv2.add(cv2.convertScaleAbs(glow, alpha=1.8), e), (w, h))
    hue = int((_now() * 50) % 180)
    col = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32) / 255
    neon = (layer[..., None] * col).astype(np.uint8)
    return cv2.add(cv2.convertScaleAbs(f, alpha=0.35 - 0.25 * t), neon)


# 17
def fx_cyberpunk(f, s):
    t = s / 100
    lut = _LUTS.get("cyber")
    if lut is None:
        lut = _LUTS["cyber"] = _lut_from_stops([
            (0, (30, 0, 5)), (90, (150, 0, 170)), (180, (200, 60, 255)), (255, (255, 255, 0))])
    g = cv2.convertScaleAbs(_gray(f), alpha=1.2 + 0.5 * t, beta=-15)
    out = cv2.LUT(cv2.merge((g, g, g)), lut)
    k = 2 + int(10 * t)
    b, gg, r = cv2.split(out)
    return cv2.merge((np.roll(b, -k, axis=1), gg, np.roll(r, k, axis=1)))


# 18
def fx_zombie(f, s):
    t = s / 100
    h, w = f.shape[:2]
    c = cv2.convertScaleAbs(_gray(f), alpha=1.3 + 0.7 * t, beta=-30 - 30 * t)
    out = cv2.merge((cv2.convertScaleAbs(c, alpha=0.65),
                     cv2.convertScaleAbs(c, alpha=0.95),
                     cv2.convertScaleAbs(c, alpha=0.55)))
    out = cv2.addWeighted(out, 1.0, cv2.merge([_gnoise(h, w)] * 3), 0.06 + 0.1 * t, 0)
    if np.random.rand() < 0.1 + 0.2 * t:
        out = np.roll(out, (np.random.randint(-6, 7), np.random.randint(-10, 11)), axis=(0, 1))
    return _apply_vig(out, 1.8)


# 19
def fx_possessed(f, s):
    t = s / 100
    h, w = f.shape[:2]
    r = np.random.rand()
    if r < 0.05 + 0.2 * t:
        return cv2.merge([cv2.convertScaleAbs(_gnoise(h, w), alpha=0.35)] * 3)
    out = np.roll(f, (np.random.randint(-2 - int(12 * t), 3 + int(12 * t)),
                      np.random.randint(-2 - int(20 * t), 3 + int(20 * t))), axis=(0, 1))
    if r < 0.12 + 0.3 * t:
        red = np.zeros_like(out)
        red[..., 2] = 255
        out = cv2.addWeighted(out, 0.4, red, 0.6, 0)
    return cv2.convertScaleAbs(out, alpha=np.random.uniform(0.6, 1.0 + 0.5 * t))


# 20
def fx_camera_shake(f, s):
    t = s / 100
    h, w = f.shape[:2]
    amp = 3 + 40 * t
    M = cv2.getRotationMatrix2D((w / 2, h / 2), np.random.uniform(-1, 1) * 3 * t, 1.05 + 0.1 * t)
    M[0, 2] += np.random.uniform(-1, 1) * amp
    M[1, 2] += np.random.uniform(-1, 1) * amp
    return cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# 21
def fx_heartbeat(f, s):
    t = s / 100
    h, w = f.shape[:2]
    ph = (_now() * 1.3) % 1
    pulse = np.exp(-((ph - 0.1) / 0.06) ** 2) + 0.6 * np.exp(-((ph - 0.3) / 0.07) ** 2)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + (0.03 + 0.2 * t) * pulse)
    out = cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = _apply_vig(out, 0.8 + 1.5 * t * pulse)
    out[..., 2] = np.minimum(out[..., 2].astype(np.uint16) + int(90 * t * pulse), 255).astype(np.uint8)
    return out


# 22
def fx_time_warp(f, s):
    t = s / 100
    h = f.shape[0]
    st = _st("timewarp", f.shape)
    from collections import deque
    n = 8 + int(24 * t)
    hist = st.get("hist")
    if hist is None or hist.maxlen != n:
        hist = deque(hist or [], maxlen=n)
        st["hist"] = hist
    hist.append(f)
    bands = 24
    out = f.copy()
    for i in range(bands):
        y0, y1 = i * h // bands, (i + 1) * h // bands
        idx = -1 - int(i / bands * (len(hist) - 1))
        out[y0:y1] = hist[idx][y0:y1]
    return out


# 23
def fx_light_trails(f, s):
    t = s / 100
    st = _st("trails", f.shape)
    base = cv2.convertScaleAbs(f, alpha=0.8)
    prev = st.get("prev")
    out = base if prev is None else cv2.max(base, cv2.convertScaleAbs(prev, alpha=0.8 + 0.17 * t))
    st["prev"] = out
    return out


# 24
def fx_block_corruption(f, s):
    t = s / 100
    h, w = f.shape[:2]
    out = f.copy()
    colors = [(255, 0, 255), (255, 255, 0), (0, 0, 0), (0, 0, 255), (255, 255, 255)]
    for _ in range(2 + int(18 * t)):
        bw = np.random.randint(max(2, w // 16), max(3, w // 4))
        bh = np.random.randint(max(2, h // 30), max(3, h // 6))
        x, y = np.random.randint(0, max(1, w - bw)), np.random.randint(0, max(1, h - bh))
        mode = np.random.randint(4)
        if mode == 0:
            sx, sy = np.random.randint(0, max(1, w - bw)), np.random.randint(0, max(1, h - bh))
            out[y:y + bh, x:x + bw] = f[sy:sy + bh, sx:sx + bw]
        elif mode == 1:
            col = np.array(colors[np.random.randint(len(colors))], np.float32)
            out[y:y + bh, x:x + bw] = (out[y:y + bh, x:x + bw] * 0.3 + col * 0.7).astype(np.uint8)
        elif mode == 2:
            out[y:y + bh, x:x + bw] = 255 - out[y:y + bh, x:x + bw]
        else:
            out[y:y + bh, x:x + bw] = out[y:y + bh, x:x + bw][..., ::-1]
    return out


# 25
def fx_matrix_green(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("matrix", f.shape)
    n = 20 + int(70 * t)
    if "x" not in st or len(st["x"]) != n:
        st["x"] = np.random.randint(0, max(1, w - 4), n)
        st["y"] = np.random.uniform(0, h, n)
        st["sp"] = np.random.uniform(6, 30, n)
        st["len"] = np.random.randint(60, 300, n)
    small = cv2.resize(_gray(f), (max(2, w // 6), max(2, h // 6)), interpolation=cv2.INTER_AREA)
    g = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    g = cv2.convertScaleAbs(g, alpha=0.8)
    out = cv2.merge((cv2.convertScaleAbs(g, alpha=0.15), g, cv2.convertScaleAbs(g, alpha=0.3)))
    out[::4] = (out[::4] * 0.6).astype(np.uint8)
    for i in range(n):
        x, y, L = st["x"][i], int(st["y"][i]), st["len"][i]
        y0, y1 = max(0, y - L), min(h, y)
        if y1 > y0:
            out[y0:y1, x:x + 3] = (60, 255, 90)
            out[max(y0, y1 - 4):y1, x:x + 3] = (220, 255, 220)
        st["y"][i] += st["sp"][i]
        if st["y"][i] - L > h:
            st["x"][i] = np.random.randint(0, max(1, w - 4))
            st["y"][i] = 0
            st["sp"][i] = np.random.uniform(6, 30)
            st["len"][i] = np.random.randint(60, 300)
    return out


# 26
def fx_posterize_noir(f, s):
    t = s / 100
    levels = max(2, int(6 - 4 * t))
    q = 256 // levels
    g = cv2.convertScaleAbs(_gray(f), alpha=1.4, beta=-40)
    g = (g // q) * q
    out = cv2.merge((g, g, g))
    b, gg, r = cv2.split(f)
    red = cv2.subtract(r, cv2.max(gg, b)) > 45
    return np.where(red[..., None], f, out)


# 27
def fx_acid_solarize(f, s):
    t = s / 100
    th = int(220 - 150 * t)
    lut = np.arange(256, dtype=np.uint8)
    lut[th:] = 255 - lut[th:]
    out = cv2.LUT(f, lut)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    hue = int(_now() * 40) % 180
    hsv[..., 0] = cv2.LUT(hsv[..., 0], ((np.arange(256) + hue) % 180).astype(np.uint8))
    hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=1.6)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# 28
def fx_face_melt(f, s):
    t = s / 100
    ph = _now() * 2
    A = 10 + 140 * t

    def build(xs, ys, w, h):
        return (xs + 6 * np.sin(ys * 0.02 + ph),
                ys - A * (ys / h) * (0.5 + 0.5 * np.sin(xs * 0.02 + ph)))

    return _warp(f, build)


# 29
def fx_flashlight(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("flash", f.shape)
    px, py = st.get("pos", (w / 2, h / 2))
    px = float(np.clip(px + np.random.uniform(-1, 1) * w * 0.03, w * 0.1, w * 0.9))
    py = float(np.clip(py + np.random.uniform(-1, 1) * h * 0.03, h * 0.1, h * 0.9))
    st["pos"] = (px, py)
    R = max(20, int((0.38 - 0.24 * t) * min(h, w)))
    sh, sw = max(2, h // 4), max(2, w // 4)
    m = np.zeros((sh, sw), np.float32)
    cv2.circle(m, (int(px / 4), int(py / 4)), max(1, R // 4), 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, R / 8))
    m = cv2.resize(m, (w, h))[..., None]
    light = np.random.uniform(0.7, 1.0)
    return (f * (0.03 + 0.97 * m * light)).astype(np.uint8)


# 30
def fx_signal_loss(f, s):
    t = s / 100
    h, w = f.shape[:2]
    st = _st("signal", f.shape)
    if st.get("burst", 0) > 0:
        st["burst"] -= 1
        static = cv2.merge([_gnoise(h, w)] * 3)
        out = cv2.addWeighted(f, 0.5 - 0.4 * t, static, 0.5 + 0.4 * t, 0)
        for _ in range(4 + int(8 * t)):
            y = np.random.randint(0, h)
            bh = np.random.randint(4, 40)
            out[y:y + bh] = np.roll(out[y:y + bh], np.random.randint(-w // 4, w // 4), axis=1)
        return out
    if np.random.rand() < 0.02 + 0.1 * t:
        st["burst"] = np.random.randint(2, 6 + int(8 * t))
    y = np.random.randint(0, h)
    out = f.copy()
    bh = np.random.randint(2, 10)
    out[y:y + bh] = np.roll(out[y:y + bh], np.random.randint(-60, 61), axis=1)
    return cv2.convertScaleAbs(out, alpha=0.92)


# =====================================================================
#  Registry (these names appear in the Effect drop-down)
# =====================================================================
EFFECTS = {
    "Ghost Trails": fx_ghost_trails,
    "Horror Red": fx_horror_red,
    "Night Vision": fx_night_vision,
    "Thermal Vision": fx_thermal,
    "Negative Flicker": fx_negative_flicker,
    "Blood Drip": fx_blood_drip,
    "Vertical Hold": fx_vertical_hold,
    "Datamosh Blocks": fx_datamosh_blocks,
    "Pixel Sort": fx_pixel_sort,
    "Chromatic Aberration": fx_chromatic_aberration,
    "Wave Distortion": fx_wave_distortion,
    "Vortex": fx_vortex,
    "Fisheye Warp": fx_fisheye,
    "Kaleidoscope": fx_kaleidoscope,
    "Double Vision": fx_double_vision,
    "Neon Edges": fx_neon_edges,
    "Cyberpunk": fx_cyberpunk,
    "Zombie": fx_zombie,
    "Possessed": fx_possessed,
    "Camera Shake": fx_camera_shake,
    "Heartbeat": fx_heartbeat,
    "Time Warp": fx_time_warp,
    "Light Trails": fx_light_trails,
    "Block Corruption": fx_block_corruption,
    "Matrix Green": fx_matrix_green,
    "Posterize Noir": fx_posterize_noir,
    "Acid Solarize": fx_acid_solarize,
    "Face Melt": fx_face_melt,
    "Flashlight": fx_flashlight,
    "Signal Loss": fx_signal_loss,
}

# ---- extra effect packs (each adds 50 filters to the drop-down) ----
from .horror_effects import HORROR_EFFECTS
from .surreal_effects import SURREAL_EFFECTS
for _pack in (HORROR_EFFECTS, SURREAL_EFFECTS):
    _dup = set(_pack) & set(EFFECTS)
    assert not _dup, f"duplicate effect names: {_dup}"
    EFFECTS.update(_pack)

CLASSIC_EFFECTS = ["Digital Glitch", "RGB Split", "VHS", "Pixelate", "Scanlines", "Noise"]
EFFECT_NAMES = CLASSIC_EFFECTS + list(EFFECTS)


def apply_glitch(frame, intensity=35, mode="Digital Glitch"):
    h, w = frame.shape[:2]
    strength = max(1, int(intensity))

    fx = EFFECTS.get(mode)
    if fx is not None:
        try:
            return fx(frame, strength)
        except Exception:
            return frame

    out = frame.copy()

    if mode in ("Digital Glitch", "VHS", "RGB Split"):
        for _ in range(max(3, strength // 3)):
            y = np.random.randint(0, h)
            bh = np.random.randint(2, max(3, min(24, strength + 3)))
            shift = np.random.randint(-strength, strength + 1)
            y2 = min(h, y + bh)
            out[y:y2] = np.roll(out[y:y2], shift, axis=1)

    if mode in ("Digital Glitch", "RGB Split", "VHS"):
        b, g, r = cv2.split(out)
        offset = max(1, strength // 5)
        out = cv2.merge((np.roll(b, -offset, axis=1), g, np.roll(r, offset, axis=1)))

    if mode in ("Digital Glitch", "Pixelate"):
        scale = 2 + strength // 6   # stronger intensity -> blockier pixels
        tiny = cv2.resize(out, (max(1, w // scale), max(1, h // scale)))
        out = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)

    if mode in ("Digital Glitch", "VHS", "Noise"):
        out = cv2.add(out, _noise(h, w, max(2, strength)))

    if mode in ("Digital Glitch", "VHS", "Scanlines"):
        out[::4] = (out[::4].astype(np.float32) * 0.65).astype(np.uint8)
    return out
