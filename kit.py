"""kit.py - reusable scene types on top of engine.py: fast sprite blitting, a true-scale zoom scene and a vertical journey scene."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import engine as E

DARK = [[73.42, 110, 146.83, 174.61], [65.41, 98, 130.81, 155.56], [58.27, 87.31, 116.54, 146.83], [55, 82.41, 110, 130.81]]
WARM = [[110, 164.81, 220, 261.63], [87.31, 130.81, 174.61, 220], [130.81, 196, 261.63, 329.63], [98, 146.83, 196, 246.94]]
BRIGHT = [[98, 146.83, 196, 246.94], [110, 164.81, 220, 277.18], [82.41, 123.47, 164.81, 246.94], [87.31, 130.81, 174.61, 261.63]]


# ---------- sprites ----------
class Sprite:
    """Mip-mapped RGBA image. nom = share of the image width that is the object's real width (the rest is glow)."""
    def __init__(self, im, nom=1.0):
        self.m, self.nom, self.ratio = [im], nom, im.height / im.width
        while min(self.m[-1].size) > 8:
            a = self.m[-1]
            self.m.append(a.resize((max(1, a.width // 2), max(1, a.height // 2)), Image.BOX))


def blit(img, sp, cx, cy, w, bottom=False, alpha=1.0):
    """Draw a sprite so that the object is w px wide; only the visible part is computed."""
    w = w / sp.nom
    if w < 2 or alpha <= 0.01:
        return
    im = [m for m in sp.m if m.width >= w][-1:] or [sp.m[0]]
    im = im[0]
    s = w / im.width
    h = im.height * s
    left, top = cx - w / 2, cy - (h if bottom else h / 2)
    x0, y0, x1, y1 = max(0, math.floor(left)), max(0, math.floor(top)), min(E.W, math.ceil(left + w)), min(E.H, math.ceil(top + h))
    if x1 <= x0 or y1 <= y0:
        return
    tr = im.transform((x1 - x0, y1 - y0), Image.AFFINE, (1 / s, 0, (x0 - left) / s, 0, 1 / s, (y0 - top) / s), Image.BILINEAR)
    if alpha < 0.99:
        tr.putalpha(tr.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(tr, (x0, y0), tr)


def rgba(col, a):
    return Image.fromarray(np.dstack([np.clip(col, 0, 255), np.clip(a, 0, 1) * 255]).astype(np.uint8), "RGBA")


def poly(w, h, parts, ss=3):
    """Flat vector sprite; parts = [(points in px, colour)] or ('e', box, colour) or ('r', box, radius, colour)."""
    im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for p in parts:
        if p[0] == "e":
            d.ellipse([v * ss for v in p[1]], fill=p[2])
        elif p[0] == "r":
            d.rounded_rectangle([v * ss for v in p[1]], p[2] * ss, fill=p[3])
        else:
            d.polygon([(x * ss, y * ss) for x, y in p[0]], fill=p[1])
    return im.resize((w, h), Image.LANCZOS)


@lru_cache(32)
def planet(name, r=330):
    if name == "saturn":
        col, a, front = E.saturn_rings(r * 0.6)
        n = a.shape[0]
        fr = np.zeros((n, n, 4), np.float32)
        pc, pa = E.planet(name, r * 0.6, 0.5, tilt=math.radians(20))
        out, al = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32)
        for c, m in ((col, a * ~front), (None, None), (col, a * front)):
            if c is None:
                k = (n - pa.shape[0]) // 2
                c, m = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32)
                c[k:k + pa.shape[0], k:k + pa.shape[0]], m[k:k + pa.shape[0], k:k + pa.shape[0]] = pc, pa
            na = m + al * (1 - m)
            out = np.where(na[..., None] > 1e-4, (c * m[..., None] + out * (al * (1 - m))[..., None]) / np.maximum(na, 1e-4)[..., None], 0)
            al = na
        del fr
        return Sprite(rgba(out, al), 1 / 2.27)
    c, a = E.planet(name, r, 0.52, tilt=0.1)
    return Sprite(rgba(c, a), 2 * r / a.shape[1])


@lru_cache(32)
def star(hot, dark, seed=1, n=1300, nom=0.68):
    """Glowing star with granulation, limb darkening and a corona."""
    R = n * nom / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (xx - n / 2) / R, (yy - n / 2) / R
    d = np.hypot(x, y)
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    tex = E.fbm(512, 1024, seed, 6, 9, 2)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    v, u = np.arccos(np.clip(-y, -1, 1)) / math.pi, (np.arctan2(x, z) / (2 * math.pi) + 0.5) % 1
    g = tex[(v * 511).astype(int), (u * 1023).astype(int)]
    k = np.clip(0.25 + 1.1 * g, 0, 1) * (0.45 + 0.55 * z)
    col = np.array(dark) * (1 - k[..., None]) + np.array(hot) * k[..., None]
    col += (np.clip(g - 0.62, 0, 1) * 260 * z)[..., None]
    disc = np.clip((1 - d) * R + 0.5, 0, 1)
    halo = np.clip(1 - (d - 1) / (1 / nom - 1), 0, 1) ** 3 * 0.75
    c2 = (np.array(hot) * 0.6 + np.array(dark) * 0.4)
    return Sprite(rgba(col * disc[..., None] + c2 * (1 - disc[..., None]), disc + halo * (1 - disc)), nom)


@lru_cache(8)
def black_hole(n=1500, nom=0.25, seed=2):
    """Event horizon with a lensed accretion disc. Artist's impression; nominal width = event horizon."""
    R = n * nom / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (xx - n / 2) / R, (yy - n / 2) / R
    rho = np.hypot(x, y)
    Y = y / 0.17
    d = np.hypot(x, Y)
    grain = np.interp(d, np.linspace(1, 4.2, 300), np.random.default_rng(seed).random(300) * 0.45 + 0.55)
    disc = np.clip((d - 1.5) * 5, 0, 1) * np.clip((3.95 - d) / 1.6, 0, 1) * (1.6 / np.maximum(d, 1)) ** 1.1 * grain * (1.15 - 0.4 * x / np.maximum(d, 0.5)) * 1.25
    ring = np.exp(-((rho - 1.28) / 0.07) ** 2) * 1.2 + np.exp(-((rho - 1.55) / 0.24) ** 2) * 0.62 * (1.1 - 0.35 * x / np.maximum(rho, 0.5))
    front = y > 0
    light = np.where(front, np.maximum(disc, ring), np.maximum(ring, disc * (rho > 1.3)))
    dark = np.clip((1.2 - rho) * R / 3, 0, 1) * (1 - np.where(front, np.clip(disc * 1.6, 0, 1), 0))
    col = E.ramp(light, [(0, (120, 30, 8)), (0.3, (222, 92, 24)), (0.65, (255, 176, 78)), (1.0, (255, 236, 190)), (1.4, (255, 255, 248))])
    halo = np.clip(1 - rho / 4, 0, 1) ** 2 * 0.25
    a = np.clip(light * 1.25, 0, 1)
    a = np.maximum(np.maximum(a, dark), halo)
    return Sprite(rgba(col * (1 - dark[..., None]), a), nom)


@lru_cache(16)
def rock(seed=1, n=900, tone=(150, 134, 118), rough=1.0):
    """Irregular cratered asteroid."""
    R = n * 0.47
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (xx - n / 2) / R, (yy - n / 2) / R
    th, rng = np.arctan2(y, x), np.random.default_rng(seed)
    edge = 0.86 + sum(rng.uniform(-1, 1) * 0.10 * rough / k * np.cos(k * th + rng.uniform(0, 6.3)) for k in range(1, 9))
    d = np.hypot(x, y) / edge
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    hgt = E.fbm(n, n, seed + 40, 6, 5, 1) * 0.30 * rough + z * 0.9
    for _ in range(34):
        a, q = rng.uniform(0, 6.3), math.sqrt(rng.random()) * 0.8
        r = min(0.24, rng.pareto(2.0) * 0.05 + 0.035)
        e = np.hypot(x - q * math.cos(a), y - q * math.sin(a)) / r
        hgt += (np.exp(-((e - 1) * 3.5) ** 2) * 0.10 - np.clip(1 - e * e, 0, 1) * 0.20) * r * 3
    gy, gx = np.gradient(hgt * R)
    nz = 1 / np.sqrt(gx * gx + gy * gy + 1)
    lam = np.clip((-gx * -0.5 + -gy * -0.5 + 0.7) * nz, 0, 1.2)
    col = np.array(tone) * (0.12 + 1.15 * lam * np.clip(z * 1.6, 0, 1) ** 0.5)[..., None] * (0.8 + 0.4 * E.fbm(n, n, seed + 9, 5, 8, 1))[..., None]
    return Sprite(rgba(col, np.clip((1 - d) * R + 0.5, 0, 1)).crop(rgba(col, np.clip((1 - d) * R + 0.5, 0, 1)).getbbox()))


def emoji(name):
    return Sprite(Image.open(f"{E.HERE}/emoji/{name}.png").convert("RGBA"))


PERSON = [("e", (38, 0, 62, 26), (240, 200, 160, 255)), ("r", (30, 28, 70, 92), 12, (255, 214, 64, 255)), ("r", (20, 32, 31, 88), 5, (240, 200, 160, 255)), ("r", (69, 32, 80, 88), 5, (240, 200, 160, 255)),
          ("r", (32, 84, 48, 170), 5, (54, 80, 140, 255)), ("r", (52, 84, 68, 170), 5, (54, 80, 140, 255))]


@lru_cache(1)
def person():
    return Sprite(poly(100, 170, PERSON).crop((18, 0, 82, 170)))


# ---------- backgrounds ----------
@lru_cache(8)
def space_bg(seed=3, tint=(60, 40, 130)):
    a = np.zeros((E.H, E.W, 3), np.float32) + np.linspace(1.3, 0.6, E.H)[:, None, None] * np.array([7, 9, 24])
    a += np.clip(E.fbm(E.H, E.W, seed, 5, 3, 1) - 0.47, 0, 1)[..., None] * np.array(tint) * 1.3
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


@lru_cache(4)
def _dust(seed=5, n=230):
    return np.random.default_rng(seed).random((n, 4))


def zoom_stars(img, L, t, cy=930):
    """Stars that stream with the zoom, so scale changes are felt."""
    d = ImageDraw.Draw(img, "RGBA")
    for u, a, b, c in _dust():
        q = (u + 0.045 * L + t * 0.004) % 1
        rr = 90 + 1180 * q
        x, y = 540 + rr * math.cos(a * 6.283), cy + rr * math.sin(a * 6.283)
        r = 0.7 + 2.0 * q * b
        d.ellipse([x - r, y - r, x + r, y + r], fill=(225, 232, 255, int(210 * math.sin(math.pi * q) * (0.35 + 0.65 * c))))


# ---------- scene 1: true-scale zoom ----------
class Zoom:
    """items: dicts with name, w (real width, any unit), sp (Sprite) or draw(img, cx, y, S, t), val, sub, stop=False for silent references.
    Objects stand side by side at one shared scale and the camera zooms between them."""
    def __init__(self, items, hook, hook_sub, mode="space", hold=2.25, move=0.95, t0=1.9, tail=1.7, fit=(720, 780), cy=930, ground=1330, gap=0.10, bg=None, chords=WARM, end=None):
        self.items, self.hook, self.hook_sub, self.mode, self.cy, self.gy, self.bg, self.CHORDS, self.end = items, hook, hook_sub, mode, cy, ground, bg, chords, end
        x, prev = 0.0, 0.0
        for it in items:
            it.setdefault("h", it["w"] * (it["sp"].ratio if it.get("sp") else 1))
            foot = it["w"] * it.get("foot", 1)
            x += prev / 2 + foot / 2 + max(foot, it["h"] * 0.35 if mode == "ground" else 0) * it.get("gap", gap)
            it["x"], prev = x, foot
            it["S"] = min(it.get("fit", fit[0]) / it["w"], it.get("vh", fit[1]) / it["h"])
        self.st = [i for i in items if i.get("stop", True)]
        self.seg, t = [], t0
        for k, it in enumerate(self.st):
            h = it.get("hold", hold)
            self.seg.append((t, t + move, h, self.st[k - 1] if k else self.st[-1], it))
            t += move + h
        self.t0, self.DUR = t0, round(t + tail, 2)
        self.EVENTS = [(0, "boom")] + [e for s in self.seg for e in ((s[0] + 0.45, "whoosh"), (s[1], "pop"))] + [(self.seg[-1][1], "riser"), (self.seg[-1][1] + 0.05, "boom")]

    def cam(self, t):
        if t < self.t0:
            it = self.st[-1]
            return self._c(it, 1.0 + 0.09 * t) + (None, it)
        i = max(k for k, s in enumerate(self.seg) if t >= s[0])
        a, b, _, p, q = self.seg[i]
        if t >= b:
            return self._c(q, 1 + 0.018 * (t - b)) + (i, q)
        k = E.smooth((t - a) / (b - a))
        s0, s1 = self._c(p, 1 + 0.018 * (a - self.seg[i - 1][1]) if i else 1 + 0.09 * self.t0)[1], q["S"]
        S = math.exp(math.log(s0) + (math.log(s1) - math.log(s0)) * k)
        f = (1 / S - 1 / s0) / (1 / s1 - 1 / s0) if abs(s1 / s0 - 1) > 1e-6 else k
        x0, x1 = self._c(p, 1)[0], self._c(q, 1)[0]
        return x0 + (x1 - x0) * f, S, i, q

    def _c(self, it, z):
        return it["x"] - it["w"] * it.get("shift", 0.05), it["S"] * z

    def frame(self, t):
        cx, S, i, cur = self.cam(t)
        img = self.bg(S, t) if self.bg else space_bg().copy()
        if self.mode == "space":
            zoom_stars(img, -math.log(S), t, self.cy)
        base = self.gy if self.mode == "ground" else self.cy
        for it in self.items:
            sx, w = 540 + (it["x"] - cx) * S, it["w"] * S
            if it.get("draw"):
                it["draw"](img, sx, base, S, t)
            elif sx - w / it["sp"].nom < E.W and sx + w / it["sp"].nom > 0 and w < 9000:
                blit(img, it["sp"], sx, base + it.get("dy", 0) * w, w, self.mode == "ground")
        d = ImageDraw.Draw(img, "RGBA")
        for it in self.items:                          # quiet name labels on reference objects
            sx, h = 540 + (it["x"] - cx) * S, it["h"] * S
            if it.get("lab") and 60 < sx < 1020 and 40 < h < 760:
                E.put(img, E.text_sprite(it["lab"], 34, E.WHITE, False), sx, base - h - 28, E.clamp((h - 40) / 30))
        used = []
        if i is not None:                              # point at the previous object once it is small
            k = self.items.index(cur)
            for it in self.items[max(0, k - 2):k][::-1]:
                w, sx = it["w"] * S, 540 + (it["x"] - cx) * S
                h = it["h"] * S
                if max(w, h) < 170 and 30 < sx < 1000 and it.get("tag", it["name"]) and t > self.seg[i][1] - 0.2 and (it is self.items[k - 1] or max(w, h) > 12):
                    q = E.clamp((t - self.seg[i][1] + 0.2) / 0.3)
                    yy = base - (h / 2 if self.mode == "ground" else 0)
                    r = max(w, h) / 2 + 16 + 3 * math.sin(t * 6)
                    if max(w, h) < 60:
                        d.ellipse([sx - r, yy - r, sx + r, yy + r], outline=(255, 214, 64, int(230 * q)), width=4)
                    sp = E.text_sprite(it.get("tag", it["name"]), 34, E.YELLOW, False)
                    lx = max(sp.width / 2 + 4, sx)
                    if all(abs(lx - u) > (sp.width + v) / 2 - 50 or abs(yy - r - w_) > 44 for u, v, w_ in used):
                        used.append((lx, sp.width, yy - r))
                        E.put(img, sp, lx, yy - r - 26, q)
        if i is None:
            E.pop_text(img, self.hook, 88, 540, 300, t, -0.3, self.t0)
            E.pop_text(img, self.hook_sub, 50, 540, 300 + 58 * (self.hook.count("\n") + 1) + 40, t, -0.3, self.t0, E.YELLOW, False)
            return img
        a, b, _, _, it = self.seg[i]
        e = self.seg[i + 1][0] + 0.1 if i + 1 < len(self.seg) else self.DUR + 1
        n = it["name"]
        E.pop_text(img, n, 104 if len(n) < 12 else 80 if len(n) < 18 else 64, 540, 250, t, b - 0.35, e)
        E.pop_text(img, it["val"], 64, 540, 352, t, b - 0.1, e, E.YELLOW)
        E.pop_text(img, it.get("sub", ""), 46, 540, 432 if len(it.get("sub", "")) < 38 else 452, t, b + 0.15, e, E.WHITE, False)
        if self.end and i + 1 == len(self.seg):
            E.pop_text(img, self.end, 60, 540, 1500, t, b + 1.9, self.DUR + 1)
        return img


# ---------- scene 2: vertical journey ----------
class Journey:
    """stops: (value, title, sub, draw(img, cx, y, t) or None, hold). dirn=1 goes down, -1 goes up. bg(value, pos, t) returns the background image."""
    def __init__(self, stops, hook, hook_sub, unit, bg, dirn=1, move=1.05, t0=1.9, tail=1.6, chords=DARK, end=None, fmt=None, gap=1700, fy=1000):
        self.stops, self.hook, self.hook_sub, self.unit, self.bg, self.dirn, self.CHORDS, self.end, self.gap, self.fy, self.t0 = stops, hook, hook_sub, unit, bg, dirn, chords, end, gap, fy, t0
        self.fmt = fmt or (lambda v: f"{int(round(v)):,} m")
        self.arr, t = [(0, t0)], t0
        for s in stops[1:]:
            self.arr.append((t + move, t + move + s[4]))
            t += move + s[4]
        self.DUR = round(t + tail, 2)
        self.EVENTS = [(0, "boom")] + [e for a in self.arr[1:] for e in ((a[0] - 0.5, "whoosh"), (a[0], "pop"))] + [(self.arr[-1][0], "riser"), (self.arr[-1][0] + 0.05, "boom")]

    def cam(self, t):
        for i, (a, b) in enumerate(self.arr):
            if t < a:
                p, v0, v1 = self.arr[i - 1][1], self.stops[i - 1][0], self.stops[i][0]
                k = E.smooth((t - p) / (a - p))
                return i - 1 + k, v0 + (v1 - v0) * k
            if t < b:
                return float(i), float(self.stops[i][0])
        return float(len(self.arr) - 1), float(self.stops[-1][0])

    def frame(self, t):
        pos, v = self.cam(t)
        img = self.bg(v, pos, t)
        for i, s in enumerate(self.stops):
            dy = (i - pos) * self.gap * self.dirn
            if s[3] and abs(dy) < 1500:
                s[3](img, 540, self.fy + dy, t)
        d = ImageDraw.Draw(img, "RGBA")
        gx, g0, g1 = 64, 560, 1440                      # progress rail, one notch per stop
        d.rounded_rectangle([gx - 5, g0, gx + 5, g1], 5, fill=(255, 255, 255, 70))
        n = len(self.stops) - 1
        q = pos / n
        gy = g0 + (g1 - g0) * q if self.dirn > 0 else g1 - (g1 - g0) * q
        d.rounded_rectangle([gx - 5, min(gy, g0 if self.dirn > 0 else g1), gx + 5, max(gy, g0 if self.dirn > 0 else g1)], 5, fill=(255, 214, 64, 235))
        for j in range(n + 1):
            y = g0 + (g1 - g0) * j / n
            d.ellipse([gx - 9, y - 9, gx + 9, y + 9], fill=(255, 255, 255, 150))
        d.ellipse([gx - 16, gy - 16, gx + 16, gy + 16], fill=(255, 214, 64, 255))
        if t < self.t0:
            E.pop_text(img, self.hook, 96, 540, 320, t, -0.3, self.t0)
            E.pop_text(img, self.hook_sub, 50, 540, 320 + 58 * (self.hook.count("\n") + 1) + 44, t, -0.3, self.t0, E.YELLOW, False)
            return img
        E.put(img, E.text_sprite(self.fmt(v), 140), 540, 260, E.clamp((t - self.t0) / 0.2))
        for i in range(1, len(self.stops)):
            a, b = self.arr[i]
            s, e = self.stops[i], (b + 0.1 if i + 1 < len(self.stops) else self.DUR + 1)
            E.pop_text(img, s[1], 72 if len(s[1]) < 20 else 58, 540, 400, t, a - 0.15, e)
            E.pop_text(img, s[2], 46, 540, 482 if len(s[2]) < 38 else 502, t, a + 0.25, e, E.YELLOW, False)
            if self.end and i + 1 == len(self.stops):
                E.pop_text(img, self.end, 60, 540, 1500, t, a + 1.8, e)
        return img


def soft(im, r):
    return im.filter(ImageFilter.GaussianBlur(r))
