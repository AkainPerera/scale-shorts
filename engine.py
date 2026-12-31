"""engine.py - shared drawing, planets, audio and encoding for the scale/comparison Shorts. Everything is generated in code."""
import math
import os
import subprocess
import sys
import wave
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import polish

W, H, FPS, SR = 1080, 1920, 30, 44100
HERE = os.path.dirname(os.path.abspath(__file__))
BLACK_F, BOLD_F = os.path.join(HERE, "fonts", "Montserrat-Black.ttf"), os.path.join(HERE, "fonts", "Montserrat-Bold.ttf")
YELLOW, WHITE, SOFT = (255, 214, 64), (255, 255, 255), (190, 205, 230)


# ---------- easing ----------
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smooth(x):
    x = clamp(x)
    return x * x * x * (x * (x * 6 - 15) + 10)


def out_back(x, s=1.25):
    x = clamp(x) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


# ---------- text ----------
@lru_cache(64)
def font(size, black=True):
    return ImageFont.truetype(BLACK_F if black else BOLD_F, size)


@lru_cache(256)
def text_sprite(text, size, fill=WHITE, black=True, maxw=940):
    """Centered, wrapped text with a soft shadow. Returns an RGBA image."""
    f, lines = font(size, black), []
    for raw in text.split("\n"):
        cur = ""
        for w in raw.split(" "):
            t = (cur + " " + w).strip()
            if f.getlength(t) > maxw and cur:
                lines.append(cur)
                cur = w
            else:
                cur = t
        lines.append(cur)
    lh, pad = int(size * 1.14), 30
    im = Image.new("RGBA", (int(max(f.getlength(x) for x in lines)) + pad * 2, lh * len(lines) + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, x in enumerate(lines):
        d.text((im.width / 2, pad + lh * (i + 0.5)), x, font=f, fill=(0, 0, 0, 230), anchor="mm", stroke_width=max(3, size // 14), stroke_fill=(0, 0, 0, 230))
    im = im.filter(ImageFilter.GaussianBlur(5))
    d = ImageDraw.Draw(im)
    for i, x in enumerate(lines):
        d.text((im.width / 2, pad + lh * (i + 0.5)), x, font=f, fill=fill + (255,), anchor="mm", stroke_width=max(2, size // 26), stroke_fill=(8, 10, 24, 255))
    return im


def fit(text, size, maxw=1000, black=True, lo=0.55):
    """Largest font size up to `size` at which every line of `text` fits in maxw without wrapping."""
    w = max(font(size, black).getlength(x) for x in text.split("\n"))
    return size if w <= maxw else max(int(size * lo), int(size * maxw / w))


def put(img, sprite, cx, cy, alpha=1.0, scale=1.0):
    if alpha <= 0.01 or scale <= 0.02:
        return
    s = sprite
    if abs(scale - 1) > 0.004:
        s = s.resize((max(1, int(s.width * scale)), max(1, int(s.height * scale))), Image.BILINEAR)
    if alpha < 0.995:
        s = s.copy()
        s.putalpha(s.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(s, (int(cx - s.width / 2), int(cy - s.height / 2)), s)


def pop_text(img, text, size, cx, cy, t, t0, t1, fill=WHITE, black=True):
    """Text that pops in at t0 and fades out at t1."""
    if t0 <= t < t1:
        put(img, text_sprite(text, fit(text, size, 1000, black), fill, black, 1010), cx, cy, clamp((t - t0) / 0.12) * clamp((t1 - t) / 0.15), 0.7 + 0.3 * out_back((t - t0) / 0.3))


# ---------- noise and planets ----------
def fbm(h, w, seed, octaves=6, base=4, xmul=2):
    rng, out, amp, tot = np.random.default_rng(seed), np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.random((n + 1, n * xmul), dtype=np.float32)
        g = np.concatenate([g, g[:, :1]], 1)                      # wraps horizontally
        im = Image.fromarray(g).resize((w + w // (n * xmul), h + h // n), Image.BICUBIC)
        out += amp * np.asarray(im)[:h, :w]
        tot += amp
        amp *= 0.5
    return out / tot


def ramp(v, stops):
    xs = [s[0] for s in stops]
    return np.stack([np.interp(v, xs, [s[1][c] for s in stops]) for c in range(3)], -1).astype(np.float32)


CONT = [  # coarse continent outlines (lon, lat); only ever drawn small
    [(-17, 15), (-6, 36), (10, 37), (32, 31), (43, 12), (51, 12), (40, -15), (33, -27), (19, -35), (12, -17), (9, 4), (-8, 5)],
    [(-9, 37), (-9, 43), (-1, 47), (8, 54), (6, 60), (18, 70), (40, 67), (70, 73), (105, 78), (140, 73), (178, 69), (160, 60), (156, 52), (140, 55),
     (135, 44), (122, 39), (121, 29), (108, 20), (105, 9), (99, 10), (92, 21), (80, 13), (77, 8), (72, 20), (60, 25), (56, 18), (44, 13), (35, 30), (27, 37), (22, 38), (12, 44)],
    [(-168, 66), (-156, 71), (-125, 70), (-95, 72), (-80, 63), (-77, 55), (-64, 60), (-55, 52), (-70, 43), (-81, 31), (-81, 25), (-90, 30), (-97, 26), (-95, 18), (-83, 9),
     (-95, 15), (-106, 22), (-114, 31), (-124, 42), (-130, 55), (-152, 60)],
    [(-78, 8), (-62, 10), (-50, 0), (-35, -7), (-40, -22), (-55, -35), (-65, -42), (-70, -54), (-74, -45), (-71, -20), (-81, -5)],
    [(114, -22), (122, -17), (131, -12), (142, -11), (153, -27), (147, -38), (135, -34), (116, -35)],
    [(-55, 60), (-20, 70), (-20, 81), (-60, 82), (-70, 77)], [(-180, -90), (-180, -72), (-60, -66), (60, -66), (180, -70), (180, -90)],
    [(44, -25), (50, -16), (48, -25)], [(-6, 50), (1, 52), (-4, 58)], [(131, 31), (141, 36), (142, 44), (136, 36)], [(96, 5), (106, -6), (118, -4), (117, 6), (108, 2)]]


@lru_cache(16)
def texture(name):
    h, w = 512, 1024
    lat = np.linspace(0, 1, h)[:, None]
    n = fbm(h, w, sum(map(ord, name)))
    n = (n - n.min()) / (n.max() - n.min())
    if name == "moon":
        m = fbm(h, w, 5, 4, 3)
        m = (m - m.min()) / (m.max() - m.min())
        tex = ramp(0.5 * n + 0.5 * (m > 0.5) * 0.5 + 0.25 * m, [(0, (232, 228, 220)), (0.45, (190, 187, 182)), (0.8, (104, 103, 106))])
        rng, yy, xx = np.random.default_rng(3), *np.mgrid[0:h, 0:w]
        for _ in range(170):
            cx, cy, r = rng.integers(0, w), rng.integers(40, h - 40), rng.pareto(2.2) * 3 + 2
            d = np.hypot(xx - cx, yy - cy) / min(r, 26)
            tex += (np.exp(-((d - 1) * 4) ** 2) * 28 - (d < 0.9) * 18)[..., None]
    elif name == "mars":
        tex = ramp(n, [(0, (92, 44, 30)), (0.38, (168, 82, 48)), (0.65, (214, 126, 78)), (1, (240, 178, 128))])
        cap = np.clip((0.07 + 0.03 * n - lat) * 40, 0, 1) + np.clip((lat - 0.93 + 0.03 * n) * 40, 0, 1)
        tex = tex * (1 - cap[..., None]) + np.array([245, 240, 236]) * cap[..., None]
    elif name == "earth":
        im = Image.new("L", (w, h), 0)
        for p in CONT:
            ImageDraw.Draw(im).polygon([((x + 180) / 360 * w, (90 - y) / 180 * h) for x, y in p], fill=255)
        land = np.asarray(im.filter(ImageFilter.GaussianBlur(5)), np.float32) / 255 + (n - 0.5) * 0.5 > 0.5
        dry = np.exp(-((np.abs(lat - 0.5) - 0.14) / 0.07) ** 2)
        g = np.array([46, 104, 52]) * (1 - dry[..., None]) + np.array([194, 162, 104]) * dry[..., None]
        ice = np.clip((np.abs(lat - 0.5) - 0.40) * 25, 0, 1)[..., None]
        tex = np.where(land[..., None], g * (1 - ice) + 240 * ice, np.array([18, 62, 132]))
        c = fbm(h, w, 77, 6, 5)
        c = np.clip((c - 0.52) * 5, 0, 0.85)[..., None]
        tex = tex * (1 - c) + 250 * c
    elif name in ("jupiter", "saturn"):
        warp = (fbm(h, w, 9, 6, 6, 1) - 0.5) * (0.055 if name == "jupiter" else 0.012)
        y = np.clip(lat + warp, 0, 1)
        if name == "jupiter":
            stops = [(0, (128, 104, 90)), (.14, (176, 146, 120)), (.22, (226, 206, 176)), (.29, (186, 140, 104)), (.34, (232, 216, 190)), (.40, (160, 92, 60)), (.455, (178, 112, 76)),
                     (.48, (240, 226, 200)), (.54, (242, 232, 210)), (.57, (172, 104, 70)), (.64, (150, 88, 62)), (.67, (228, 208, 178)), (.75, (190, 150, 118)), (.82, (218, 194, 164)), (1, (118, 98, 88))]
        else:
            stops = [(0, (168, 150, 108)), (.2, (204, 182, 134)), (.35, (226, 204, 156)), (.45, (240, 222, 178)), (.55, (236, 214, 166)), (.7, (212, 188, 138)), (1, (160, 140, 100))]
        tex = ramp(y, stops) * (0.88 + 0.24 * n[..., None])
        if name == "jupiter":
            yy, xx = np.mgrid[0:h, 0:w]
            d = ((xx - 560) / 62.0) ** 2 + ((yy - 338) / 27.0) ** 2
            m = np.exp(-d ** 2)[..., None]
            tex = tex * (1 - m) + (np.array([196, 82, 50]) + 24 * np.sin(d * 9)[..., None]) * m
            ring = np.exp(-((d - 1.55) * 3) ** 2)[..., None] * 0.6
            tex = tex * (1 - ring) + np.array([240, 226, 204]) * ring
    else:  # neptune
        y = np.clip(lat + (fbm(h, w, 4, 5, 3, 1) - 0.5) * 0.06, 0, 1)
        tex = ramp(y, [(0, (44, 92, 176)), (.3, (66, 130, 220)), (.5, (92, 160, 238)), (.7, (58, 118, 210)), (1, (36, 78, 160))])
        s = np.clip((fbm(h, w, 21, 6, 8, 1) - 0.62) * 6, 0, 0.7)[..., None]
        tex = tex * (1 - s) + 245 * s
    return np.clip(tex, 0, 255).astype(np.float32)


def planet(name, r, rot=0.0, light=(-0.55, -0.35, 0.76), tilt=0.0):
    """Shaded sphere of radius r px as (rgb float, alpha) square arrays."""
    ss = 3 if r < 60 else (2 if r < 160 else 1)
    R = r * ss
    n = int(R * 2 + 6 * ss)
    c = n / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (xx + 0.5 - c) / R, (yy + 0.5 - c) / R
    d2 = x * x + y * y
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    ct, st = math.cos(tilt), math.sin(tilt)
    X, Y = x * ct + y * st, -x * st + y * ct
    tex = texture(name)
    u = (np.arctan2(X, z) / (2 * math.pi) + rot) % 1.0
    v = np.arccos(np.clip(-Y, -1, 1)) / math.pi
    th, tw = tex.shape[:2]
    col = tex[np.clip((v * (th - 1)).astype(int), 0, th - 1), (u * (tw - 1)).astype(int)]
    L = np.array(light) / np.linalg.norm(light)
    lam = np.clip(x * L[0] + y * L[1] + z * L[2], 0, 1)
    if name == "moon":
        lam = lam ** 0.7
    col = col * (0.035 + 1.08 * lam * (0.72 + 0.28 * z))[..., None]
    if name in ("earth", "neptune"):
        col += (np.array([60, 130, 255]) * ((1 - z) ** 3 * lam)[..., None])
    a = np.clip((1 - np.sqrt(d2)) * R / ss + 0.5, 0, 1)
    if ss > 1:
        m = n // ss * ss
        col = col[:m, :m].reshape(m // ss, ss, m // ss, ss, 3).mean((1, 3))
        a = a[:m, :m].reshape(m // ss, ss, m // ss, ss).mean((1, 3))
    return np.clip(col, 0, 255), a


def saturn_rings(R, tilt_deg=20, open_=0.30):
    """Ring colour/alpha, plus a mask of the half that passes in front of the globe. Radii are the real ring radii."""
    n = int(R * 2.36 * 2)
    c = n / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = xx - c, yy - c
    t = math.radians(tilt_deg)
    X, Y = x * math.cos(t) + y * math.sin(t), (-x * math.sin(t) + y * math.cos(t)) / open_
    d = np.hypot(X, Y) / R
    grain = np.interp(d, np.linspace(1, 2.4, 420), np.random.default_rng(8).random(420) * 0.35 + 0.65)
    a = np.interp(d, [1.23, 1.25, 1.52, 1.53, 1.94, 1.95, 2.02, 2.03, 2.26, 2.27], [0, .22, .34, .9, .95, .06, .06, .72, .66, 0]) * grain
    col = ramp(d, [(1.2, (120, 104, 82)), (1.55, (214, 190, 146)), (1.9, (236, 216, 174)), (2.05, (190, 172, 138)), (2.3, (170, 154, 126))])
    return col, a, Y > 0


def comp(dst, col, a, cx, cy, alpha=1.0):
    """Alpha-composite a float sprite onto a float frame, clipped at the edges."""
    h, w = a.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(dst.shape[1], x0 + w), min(dst.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    s = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0))
    A = (a[s] * alpha)[..., None]
    dst[Y0:Y1, X0:X1] = dst[Y0:Y1, X0:X1] * (1 - A) + col[s] * A


def glow(dst, cx, cy, r, color, strength):
    """Additive radial glow."""
    X0, X1, Y0, Y1 = int(max(0, cx - r)), int(min(dst.shape[1], cx + r)), int(max(0, cy - r)), int(min(dst.shape[0], cy + r))
    if X1 <= X0 or Y1 <= Y0:
        return
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    g = np.clip(1 - np.hypot(xx - cx, yy - cy) / r, 0, 1) ** 2.4 * strength
    dst[Y0:Y1, X0:X1] += g[..., None] * np.array(color, np.float32)


@lru_cache(8)
def stars(h, seed=1, n=900):
    rng, s = np.random.default_rng(seed), np.zeros((h, W, 3), np.float32)
    for _ in range(n):
        x, y, b = rng.integers(1, W - 1), rng.integers(1, h - 1), rng.random() ** 3
        c = np.array([235, 240, 255]) * (0.25 + 0.75 * b)
        s[y, x] = c
        if b > 0.55:
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                s[y + dy, x + dx] = c * 0.45
    return s


# ---------- audio (synthesised, so nothing can be claimed) ----------
def _env(n, a, r):
    e = np.ones(n)
    a, r = min(int(a * SR), n), min(int(r * SR), n)
    e[:a] = np.linspace(0, 1, a)
    e[n - r:] *= np.linspace(1, 0, r)
    return e


def soundtrack(path, dur, events, chords, bpm=96, seed=0, extra=None, music=1.0, sfx=1.0):
    """events: [(time, 'whoosh'|'boom'|'tick'|'pop'|'riser')]; chords: lists of Hz, one per two bars."""
    n, rng = int(dur * SR), np.random.default_rng(seed)
    out, beat = np.zeros(n + SR * 3), 60 / bpm
    bar = beat * 8
    for i in range(int(dur / bar) + 1):
        ch, m = chords[i % len(chords)], int((bar + 0.8) * SR)
        t = np.arange(m) / SR
        pad = sum(np.sin(2 * np.pi * f * t + np.sin(2 * np.pi * 0.2 * t)) + 0.5 * np.sin(2 * np.pi * f * 1.004 * t) + 0.18 * np.sin(4 * np.pi * f * t) for f in ch)
        s = int(i * bar * SR)
        e = min(len(out), s + m)
        out[s:e] += (pad * _env(m, 0.7, 0.9) * 0.045)[:e - s]
        for k in range(16):                                        # arpeggio
            tt = i * bar + k * beat / 2
            if tt < dur - 0.6:
                q = np.arange(int(0.5 * SR)) / SR
                f = ch[(k * 2 + k // 3) % len(ch)] * (4 if k % 4 == 3 else 2)
                p = int(tt * SR)
                out[p:p + len(q)] += np.sin(2 * np.pi * f * q) * np.exp(-q * 9) * 0.075
    for k in range(int(dur / beat)):                               # soft kick
        q = np.arange(int(0.28 * SR)) / SR
        p = int(k * beat * SR)
        out[p:p + len(q)] += np.sin(2 * np.pi * (46 * q + 9 * (1 - np.exp(-q * 32)))) * np.exp(-q * 14) * (0.34 if k % 2 == 0 else 0.2)
    out *= music
    if extra:                                                      # scene-specific sound, e.g. real tones
        extra(out, SR)
    count = {}
    for t0, kind in events:
        p = int(max(0, t0) * SR)
        count[kind] = count.get(kind, -1) + 1
        real = polish.sample(kind, count[kind], t0, SR, seed + int(dur * 10) % 7)
        if real:                                                   # recorded sound; its peak lands on the event
            s, p = real[0] * sfx, max(0, p - real[1])
        elif kind == "boom":
            q = np.arange(int(1.5 * SR)) / SR
            s = np.sin(2 * np.pi * (38 * q + 16 * (1 - np.exp(-q * 9)))) * np.exp(-q * 3) * 0.8
        elif kind in ("whoosh", "riser"):
            L = 0.55 if kind == "whoosh" else 1.6
            q = np.arange(int(L * SR)) / SR
            w = np.convolve(rng.standard_normal(len(q)), np.ones(14) / 14, "same")
            s = w * (np.sin(np.pi * q / L) ** 2 if kind == "whoosh" else (q / L) ** 3) * 0.5
            p = max(0, p - int(L * (0.5 if kind == "whoosh" else 1.0) * SR))
        elif kind == "thump":                                      # heartbeat: lub-dub
            q = np.arange(int(0.3 * SR)) / SR
            s = np.sin(2 * np.pi * (58 * q + 5 * (1 - np.exp(-q * 40)))) * np.exp(-q * 22) * 1.0
            u = np.clip(q - 0.11, 0, None)
            s += np.sin(2 * np.pi * (72 * u + 4 * (1 - np.exp(-u * 40)))) * np.exp(-u * 26) * 0.6 * (q > 0.11)
        elif kind == "pop":
            q = np.arange(int(0.12 * SR)) / SR
            s = np.sin(2 * np.pi * (500 * q + 1600 * q * q)) * np.exp(-q * 30) * 0.4
        else:
            q = np.arange(int(0.05 * SR)) / SR
            s = np.sin(2 * np.pi * 1800 * q) * np.exp(-q * 90) * 0.22
        e = min(len(out), p + len(s))
        out[p:e] += s[:e - p]
    out = np.tanh(out[:n] * 1.15)
    f = int(0.35 * SR)
    out[-f:] *= np.linspace(1, 0, f)
    out *= 0.86 / np.abs(out).max()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((out * 32767).astype("<i2").tobytes())


# ---------- render ----------
def _chunk(args):
    import importlib
    mod, a, b, path = args
    m = importlib.import_module(mod)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-threads", "2", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for i in range(a, b):
        p.stdin.write(np.asarray(polish.shot(m.frame, i / FPS, m.DUR, m.EVENTS, FPS), np.uint8).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg chunk failed")
    return path


def main(mod, m, imp=None):
    """python <scene>.py sheet|render [workers]"""
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    if sys.argv[1:2] == ["sheet"]:
        ts = [float(x) for x in sys.argv[2:]] or list(np.linspace(0.6, m.DUR - 0.6, 10))
        sh = Image.new("RGB", (270 * 5, 480 * ((len(ts) + 4) // 5)))
        for k, t in enumerate(ts):
            sh.paste(polish.shot(m.frame, t, m.DUR, m.EVENTS, FPS).resize((270, 480), Image.LANCZOS), (270 * (k % 5), 480 * (k // 5)))
        sh.save(os.path.join(out, f"{mod}_sheet.png"))
        return
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    N = int(m.DUR * FPS)
    cuts = np.linspace(0, N, nw + 1).astype(int)
    parts = [os.path.join(out, f"_{mod}_{i}.mp4") for i in range(nw)]
    with ProcessPoolExecutor(nw) as ex:
        list(ex.map(_chunk, [(imp or mod, cuts[i], cuts[i + 1], parts[i]) for i in range(nw)]))
    lst, wav, dst = os.path.join(out, f"_{mod}.txt"), os.path.join(out, f"_{mod}.wav"), os.path.join(out, f"{mod}.mp4")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
    soundtrack(wav, m.DUR, m.EVENTS, m.CHORDS, getattr(m, "BPM", 96), extra=getattr(m, "EXTRA", None), music=getattr(m, "MUSIC", 1.0), sfx=getattr(m, "SFX", 1.0))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav, "-c:v", "copy", "-af", "loudnorm=I=-15:TP=-1.5",
                    "-ar", "48000", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", dst], check=True)
    for p in parts + [lst, wav]:
        os.remove(p)
    print("ok", dst, os.path.getsize(dst) // 1024, "KB")
