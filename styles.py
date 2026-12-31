"""styles.py - data-driven video styles. Each class takes a topic dict and offers DUR, EVENTS, CHORDS, frame(t)."""
import math
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import asteroids_bg as A
import backdrops as BD
import engine as E
import kit as K

EMOJI = os.environ.get("EMOJI_FONT", "/data/fonts/NotoColorEmoji.ttf")
PAL = [(120, 230, 255), (255, 214, 64), (255, 120, 110), (140, 230, 130), (200, 150, 255), (255, 170, 80), (110, 160, 255), (255, 150, 210)]
MUSIC = {"dark": K.DARK, "warm": K.WARM, "bright": K.BRIGHT}


# ---------- icons ----------
@lru_cache(64)
def emoji(ch):
    """Colour emoji enlarged with clean edges."""
    im = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((90, 90), ch, font=ImageFont.truetype(EMOJI, 109), embedded_color=True, anchor="mm")
    im = im.crop(im.getbbox())
    s = 480 / max(im.size)
    a = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    al = a.getchannel("A").filter(ImageFilter.GaussianBlur(2.2)).point(lambda v: max(0, min(255, int((v - 128) * 5 + 128))))
    rgb = a.convert("RGB").filter(ImageFilter.MedianFilter(7)).filter(ImageFilter.UnsharpMask(5, 110, 2))
    rgb.putalpha(al)
    return K.Sprite(rgb.crop(al.getbbox()))


GLOBES = {  # colour stops, crater amount, crack colour
    "io": ([(0, (150, 96, 30)), (.4, (232, 200, 90)), (.7, (250, 236, 150)), (1, (255, 250, 220))], 0.3, None), "europa": ([(0, (170, 140, 110)), (.5, (226, 214, 196)), (1, (250, 248, 240))], 0, (150, 84, 60)),
    "ganymede": ([(0, (96, 84, 74)), (.5, (150, 138, 124)), (1, (214, 206, 194))], 1, None), "callisto": ([(0, (54, 46, 42)), (.6, (104, 92, 80)), (1, (190, 178, 160))], 1.4, None),
    "titan": ([(0, (206, 146, 56)), (1, (246, 200, 104))], 0, None), "triton": ([(0, (170, 150, 150)), (.5, (222, 206, 200)), (1, (246, 236, 232))], 0.3, (150, 130, 134)), "pluto": ([(0, (92, 60, 46)), (.45, (196, 160, 130)), (.7, (240, 226, 206)), (1, (252, 246, 238))], 0.4, None),
    "mercury": ([(0, (76, 70, 68)), (.5, (136, 128, 122)), (1, (196, 188, 180))], 1.3, None), "venus": ([(0, (190, 130, 60)), (.5, (232, 190, 116)), (1, (252, 232, 184))], 0, None), "uranus": ([(0, (140, 210, 222)), (1, (190, 238, 242))], 0, None),
    "grey": ([(0, (90, 88, 88)), (.5, (140, 138, 136)), (1, (200, 198, 196))], 1.2, None), "ice": ([(0, (170, 190, 206)), (.6, (222, 234, 242)), (1, (255, 255, 255))], 0.3, (110, 170, 206)), "red": ([(0, (70, 26, 20)), (.5, (150, 62, 44)), (1, (214, 122, 88))], 0.6, None),
    "blue": ([(0, (14, 50, 130)), (.5, (40, 110, 200)), (.75, (120, 190, 240)), (1, (250, 252, 255))], 0, None), "lava": ([(0, (40, 14, 10)), (.5, (92, 26, 16)), (1, (150, 50, 24))], 0, (255, 150, 40)), "hot": ([(0, (60, 26, 60)), (.5, (150, 60, 90)), (1, (246, 150, 90))], 0, None),
    "puffy": ([(0, (190, 150, 190)), (1, (250, 226, 236))], 0, None), "black": ([(0, (10, 10, 18)), (1, (40, 34, 52))], 0, None), "green": ([(0, (20, 60, 110)), (.5, (40, 110, 130)), (.62, (70, 130, 70)), (1, (180, 170, 110))], 0, None)}


@lru_cache(32)
def globe_tex(name):
    stops, cr, crack = GLOBES[name]
    h, w, seed = 384, 768, sum(map(ord, name))
    n = E.fbm(h, w, seed, 6, 4)
    n = (n - n.min()) / (n.max() - n.min())
    tex = E.ramp(n, stops)
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(seed)
    for _ in range(int(110 * cr)):
        d = np.hypot(xx - rng.integers(0, w), yy - rng.integers(30, h - 30)) / min(20, rng.pareto(2.2) * 2.4 + 1.8)
        tex += (np.exp(-((d - 1) * 4) ** 2) * 30 - (d < 0.9) * 20)[..., None]
    if crack:
        for s in range(3):
            v = np.clip(1 - np.abs(E.fbm(h, w, seed + 7 + s, 5, 4) - 0.5) * 46, 0, 1)[..., None] * 0.85
            tex = tex * (1 - v) + np.array(crack) * v
    return np.clip(tex, 0, 255).astype(np.float32)


_tex = E.texture
E.texture = lambda name: globe_tex(name) if name in GLOBES else _tex(name)
STARS = {"yellow": ((255, 236, 150), (238, 130, 24)), "white": ((250, 250, 255), (170, 190, 240)), "blue": ((206, 224, 255), (70, 110, 235)), "orange": ((255, 190, 110), (214, 84, 24)), "red": ((255, 140, 84), (160, 28, 16)), "dim": ((230, 90, 60), (110, 18, 14)), "brown": ((190, 90, 70), (84, 24, 30))}


@lru_cache(8)
def galaxy(seed=1, tint=(150, 180, 255), arms=2, n=1200):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (xx - n / 2) / (n / 2), (yy - n / 2) / (n / 2)
    d, th = np.hypot(x, y), np.arctan2(y, x)
    a = np.clip(np.cos(arms * (th - 3.6 * np.log(d + 0.06))), 0, 1) ** 1.6 * np.exp(-d * 2.2) * np.clip((1 - d) * 5, 0, 1) * (0.45 + 1.1 * E.fbm(n, n, seed + 3, 6, 9, 1)) * 1.7
    core = np.exp(-(d / 0.13) ** 2) * 1.3 + np.exp(-d * 6) * 0.6
    if arms == 0:
        a, core = np.exp(-d * 4.5) * np.clip((1 - d) * 5, 0, 1), core
    sp = (rng.random((n, n)) > 0.9965) * np.clip(1 - d, 0, 1) * 1.2 * (d < 0.95)
    v = np.clip(a + core + sp, 0, 1.2)
    col = np.array(tint) * (a / (a + core + 1e-3))[..., None] + np.array((255, 226, 176)) * (core / (a + core + 1e-3))[..., None] + (v * 50)[..., None]
    return K.Sprite(K.rgba(col, v * 0.95))


@lru_cache(2)
def cluster(kind, n=1200):
    """group: a few galaxies in a halo; web: the observable universe as a ball of galaxy threads."""
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    if kind == "web":
        f = [1 - np.abs(2 * E.fbm(n, n, 40 + i, 5, 9 + 5 * i, 1) - 1) for i in range(2)]
        v = np.clip((f[0] - 0.86) * 5, 0, 1) + np.clip((f[1] - 0.88) * 5, 0, 1) * 0.7 + (rng.random((n, n)) > 0.985) * np.clip(f[0] - 0.55, 0, 1) * 1.6
        v = np.clip(v, 0, 1) * np.clip((1 - d) * 40, 0, 1) + 0.10 * (d < 1)
        rim = np.exp(-((d - 0.985) / 0.012) ** 2)
        c = np.array((190, 150, 255)) * (1 - v[..., None]) + np.array((255, 220, 180)) * v[..., None]
        return K.Sprite(K.rgba(c, np.clip(v * 0.95 + rim * 0.8, 0, 1)))
    im = Image.fromarray((np.dstack([np.full((n, n), 90), np.full((n, n), 120), np.full((n, n), 220), np.clip((1 - d) * 60, 0, 34)])).astype(np.uint8), "RGBA")
    for g, x, y, w in [(galaxy(2, (190, 170, 255)), 330, 420, 330), (galaxy(1), 600, 610, 230), (galaxy(5, (255, 190, 160)), 250, 700, 140)] + [(galaxy(9, (255, 210, 160), 0), 600 + 480 * r * math.cos(a), 600 + 480 * r * math.sin(a), s) for r, a, s in zip(rng.random(26) ** 0.5, rng.random(26) * 6.28, rng.integers(26, 70, 26))]:
        im.alpha_composite(g.m[0].convert("RGBA").resize((int(w), int(w)), Image.LANCZOS), (int(x - w / 2), int(y - w / 2)))
    return K.Sprite(im)


@lru_cache(1)
def rocket():
    im = Image.new("RGBA", (520, 2400), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon([(130, 1900), (0, 2330), (130, 2250)], fill=(196, 62, 58, 255))
    d.polygon([(390, 1900), (520, 2330), (390, 2250)], fill=(150, 44, 44, 255))
    d.polygon([(190, 2290), (330, 2290), (370, 2400), (150, 2400)], fill=(70, 74, 86, 255))
    body = [(260 - 130 * math.sin(i / 20 * math.pi / 2), 420 * (1 - math.cos(i / 20 * math.pi / 2))) for i in range(21)]
    d.polygon(body + [(130, 2300), (390, 2300)] + [(520 - x, y) for x, y in body[::-1]], fill=(236, 240, 246, 255))
    d.polygon([(260 + (260 - x) * 0.35, y) for x, y in body] + [(306, 2300), (390, 2300)] + [(520 - x, y) for x, y in body[::-1]], fill=(186, 194, 208, 255))
    d.rectangle([130, 900, 390, 960], fill=(44, 50, 64, 255))
    d.rectangle([130, 1560, 390, 1600], fill=(44, 50, 64, 255))
    d.ellipse([200, 560, 320, 680], fill=(60, 90, 140, 255), outline=(44, 50, 64, 255), width=14)
    return K.Sprite(im.resize((260, 1200), Image.LANCZOS))


@lru_cache(8)
def ring(col=(90, 140, 255), dot=(255, 236, 150)):
    n = 1200
    im = Image.new("RGBA", (n * 2, n * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([12, 12, 2 * n - 12, 2 * n - 12], outline=col + (255,), width=20, fill=col + (24,))
    d.ellipse([n - 24, n - 24, n + 24, n + 24], fill=dot + (255,))
    return K.Sprite(im.resize((n, n), Image.LANCZOS))


@lru_cache(16)
def tower(kind):
    c = {"glass": (120, 160, 200), "stone": (196, 176, 140), "steel": (150, 160, 176), "white": (226, 230, 236), "red": (206, 84, 66), "green": (110, 160, 140), "gold": (222, 184, 96)}[kind.split("-")[0]]
    dk, shape_ = tuple(int(v * 0.72) for v in c), kind.split("-")[1]
    W_, H_ = 300, 1200
    P = {"box": [(0.5, 0), (0.5, 1)], "taper": [(0.10, 0), (0.24, .12), (0.34, .4), (0.5, 1)], "spire": [(0.01, 0), (0.03, .2), (0.16, .24), (0.3, .5), (0.5, 1)], "needle": [(0.01, 0), (0.05, .3), (0.09, .6), (0.4, 1)],
         "pyramid": [(0.0, 0), (0.5, 1)], "steps": [(0.12, 0), (0.12, .2), (0.24, .2), (0.24, .5), (0.36, .5), (0.36, .78), (0.5, .78), (0.5, 1)], "pod": [(0.01, 0), (0.03, .22), (0.03, .27), (0.24, .3), (0.24, .36), (0.06, .4), (0.1, .8), (0.36, 1)]}[shape_]
    if shape_ == "pyramid":
        W_, H_ = 1200, 760
    L = [(W_ / 2 - w * W_, y * H_) for w, y in P]
    R = [(W_ / 2 + w * W_, y * H_) for w, y in P][::-1]
    im = K.poly(W_, H_, [(L + R, c + (255,)), ([(W_ / 2 + w * W_ * 0.15, y * H_) for w, y in P] + R, dk + (255,))], 2)
    px = np.asarray(im).copy()
    st = 26 if shape_ != "pyramid" else 40
    px[::st, :, :3] = px[::st, :, :3] * 0.7
    px[1::st, :, :3] = px[1::st, :, :3] * 0.8
    return K.Sprite(Image.fromarray(px))


def ic(x):
    """'p:earth' planet, 'g:io' moon/exoplanet, 's:red' star, 'r:3' rock, 'b' black hole, 'x:galaxy2' galaxy, 'o:' orbit ring, 't:glass-spire' tower, 'm' mountain, anything else is an emoji."""
    if not isinstance(x, str):
        return x
    k, _, v = x.partition(":")
    if k == "p" and v:
        return K.planet(v)
    if k == "g" and v:
        return K.planet(v)
    if k == "s" and v:
        return K.star(*STARS[v], seed=len(v) + 3)
    if k == "r" and v:
        return K.rock(int(v), tone=[(150, 134, 118), (128, 116, 106), (162, 128, 104), (120, 122, 132)][int(v) % 4])
    if x == "b":
        return K.black_hole()
    if v in ("group", "web"):
        return cluster(v)
    if x == "🗼":
        return A.eiffel()
    if k == "t" and v == "rocket":
        return rocket()
    if k == "x":
        return galaxy({"galaxy1": 1, "galaxy2": 2, "galaxy3": 5, "galaxy0": 9}[v], {"galaxy1": (150, 180, 255), "galaxy2": (190, 170, 255), "galaxy3": (255, 190, 160), "galaxy0": (255, 210, 160)}[v], 0 if v == "galaxy0" else 2)
    if k == "o":
        return ring()
    if k == "t" and v:
        return tower(v)
    if x == "m":
        return A.mountain()
    return emoji(x)


# ---------- backgrounds and text ----------
BGS = {"night": ((14, 16, 44), (44, 30, 92)), "sea": ((18, 96, 150), (3, 20, 58)), "warm": ((96, 34, 44), (30, 12, 30)), "green": ((22, 88, 78), (8, 26, 40)), "sky": ((66, 140, 216), (190, 224, 240)), "gold": ((104, 72, 22), (28, 16, 20)), "ice": ((70, 130, 170), (20, 40, 80)),
       "pink": ((116, 40, 100), (30, 14, 56)), "steel": ((52, 66, 88), (14, 18, 30)), "sand": ((206, 160, 100), (110, 66, 44))}


@lru_cache(4)
def _bg(name):
    if name == "space":
        return K.space_bg()
    a, b = BGS[name]
    y = np.linspace(0, 1, E.H)
    n = E.fbm(E.H, E.W, 11, 4, 2, 1)
    v = E.ramp(y, [(0, a), (1, b)])[:, None] * (0.82 + 0.36 * n)[..., None]
    return Image.fromarray(np.clip(v, 0, 255).astype(np.uint8))


def bg(name, t):
    """Background with slow drifting specks, so no shot is ever frozen."""
    img = _bg(name).copy()
    d = ImageDraw.Draw(img, "RGBA")
    for u, s, b, c in K._dust()[:70]:
        r = 2 + 7 * b * (name != "space")
        x, y = (u * E.W + 18 * math.sin(t * 0.6 + s * 30)) % E.W, (s * E.H - t * (14 + 34 * b)) % E.H
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, int(16 + 34 * c)))
    return img


def hook(img, T, t, t1, y=300):
    n = T["h"].count("\n") + 1
    big = max(len(x) for x in T["h"].split("\n"))
    E.pop_text(img, T["h"], 104 if big < 13 else 92 if big < 16 else 78, 540, y, t, -0.3, t1)
    E.pop_text(img, T["hs"], 50, 540, y + 58 * n + 42, t, -0.3, t1, E.YELLOW, False)


def head(img, t, a, e, name, val, sub="", col=E.YELLOW, y=250):
    E.pop_text(img, name, 100 if len(name) < 13 else 78 if len(name) < 18 else 60 if len(name) < 24 else 50, 540, y, t, a, e)
    E.pop_text(img, val, 66 if len(val) < 22 else 54, 540, y + 104, t, a + 0.18, e, col)
    if sub:
        E.pop_text(img, sub, 46 if len(sub) < 40 else 40, 540, y + 184, t, a + 0.4, e, E.WHITE, False)


def label(img, s, x, y, w, size):
    """Name under a lane: one word per line, sized to the lane, top edge at y."""
    s = s.replace("- ", "-\n").replace(" ", "\n")
    z = E.fit(s, size, w - 12, lo=0.45)
    sp = E.text_sprite(s, z, maxw=400)
    E.put(img, sp, x, y + sp.height / 2 - 26)


def tail_text(img, T, t, a, e, y=1530):
    if T.get("end"):
        E.pop_text(img, T["end"], 60, 540, y, t, a, e)


class Base:
    def __init__(self, T):
        self.T, self.it, self.CHORDS = T, T["it"], MUSIC[T.get("mu", "warm")]
        self.build()

    def seq(self, t0, hold, move, last=1.4):
        """Arrival times for one-by-one styles; sets DUR and EVENTS."""
        self.at = [t0 + move + i * (hold + move) for i in range(len(self.it))]
        self.DUR = round(self.at[-1] + hold + last, 2)
        self.EVENTS = [(0, "boom")] + [e for a in self.at for e in ((a - move / 2, "whoosh"), (a, "pop"))] + [(self.at[-1], "riser"), (self.at[-1] + 0.05, "boom")]
        self.t0, self.hold, self.move = t0, hold, move

    def idx(self, t):
        return max([-1] + [i for i, a in enumerate(self.at) if t >= a - self.move])

    def until(self, i):
        return self.at[i + 1] - self.move + 0.1 if i + 1 < len(self.at) else self.DUR + 1


# ---------- 1-3: zoom scenes and journeys (kit.py) ----------
class Zoom(Base):
    """it: (name, icon, size, 'w'|'h', value text, sub [, options])"""
    def build(self):
        T, L, ground = self.T, [], self.T.get("mode") == "ground"
        for x in self.it:
            sp, o = ic(x[1]), dict(x[6]) if len(x) > 6 else {}
            w = x[2] if x[3] == "w" else x[2] / sp.ratio
            if x[1] == "b":
                o = {"fit": 300, "gap": 1.4, "shift": 0.5} | o
            elif x[1] == "p:saturn":
                o = {"fit": 330, "gap": 0.7, "shift": 0.15} | o
            L.append(dict(name=x[0], w=w, sp=sp, val=x[4], sub=x[5]) | o)
        back = A.bg if ground and not T.get("bg") else (lambda S, t: bg(T["bg"], t)) if T.get("bg") else None
        self.z = K.Zoom(L, T["h"], T["hs"], "ground" if ground else "space", bg=back, chords=self.CHORDS, end=T.get("end"), hold=T.get("hold", 2.0), move=0.85, tail=1.5, fit=(560, 720) if ground else (720, 780), ground=1360 if ground else 1330)
        if not ground and T.get("bg"):
            self.z.mode = "plain"
        self.DUR, self.EVENTS = self.z.DUR, self.z.EVENTS

    def frame(self, t):
        return self.z.frame(t)


def sea_bg(v, pos, t):
    import ocean_art as ocean
    y = np.arange(E.H)
    loc = np.clip(v + (y - 1000) * (0.10 if v < 1100 else 0.02) * (1 + v / 500), 0, 11000)
    img = Image.fromarray(np.clip(np.repeat(E.ramp(loc, ocean.BG)[:, None], E.W, 1), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    sy = 1000 - pos * 1700 - 260
    if sy > 0:
        d.rectangle([0, 0, E.W, sy], fill=(140, 204, 240, 255))
        d.line([(x, sy + 7 * math.sin(x / 60 + t * 3)) for x in range(0, 1100, 12)], fill=(255, 255, 255, 220), width=8)
    if v > 700:
        for r, a in ((520, 20), (380, 24), (250, 30)):
            d.ellipse([540 - r, 1000 - r, 540 + r, 1000 + r], fill=(70, 140, 190, a))
    for sx, s0, z, b in ocean.snow():
        yy, xx, r = (s0 * E.H * 1.2 - pos * 1700 * (0.35 + 0.65 * z) - t * 14) % (E.H + 40) - 20, (sx * E.W + 14 * math.sin(t * 0.7 + s0 * 40)) % E.W, 1 + 2.4 * z
        d.ellipse([xx - r, yy - r, xx + r, yy + r], fill=(205, 228, 240, int(50 + 105 * b * z)))
    return img


class Journey(Base):
    """it: (value, title, sub, icon, px width); world: sea | sky | earth"""
    def build(self):
        T = self.T

        def mk(icon, w):
            sp = ic(icon)
            return lambda img, x, y, t: K.blit(img, sp, x + 22 * math.sin(t * 0.9), y + 14 * math.sin(t * 2.0), w)
        stops = [(0, "", "", mk(T["start"], 260), 0)] + [(s[0], s[1], s[2], mk(s[3], s[4] if len(s) > 4 else 480), 1.9 if i + 1 < len(self.it) else 2.8) for i, s in enumerate(self.it)]
        fmt = (lambda v: f"{v:,.0f} m") if stops[-1][0] < 99000 else (lambda v: f"{v:,.0f} m" if v < 9900 else f"{v / 1000:,.0f} km")
        self.j = K.Journey(stops, T["h"], T["hs"], "m", {"sea": sea_bg, "sky": BD.sky_bg, "earth": BD.earth_bg}[T["world"]], -1 if T["world"] == "sky" else 1, move=0.95, chords=self.CHORDS, end=T.get("end"), fmt=fmt)
        self.DUR, self.EVENTS = self.j.DUR, self.j.EVENTS

    def frame(self, t):
        return self.j.frame(t)


# ---------- 4: real-time race ----------
class Race(Base):
    """it: (name, icon, speed m/s), slowest to fastest or any order; dist m, disttxt"""
    def build(self):
        T = self.T
        self.D, self.go, self.cap = T["dist"], 3.3, T.get("cap", 13.0)
        self.tm = [self.D / s[2] for s in self.it]
        self.stop = self.go + min(self.cap, max(self.tm))
        self.DUR = round(self.stop + 3.6, 2)
        self.EVENTS = [(0, "boom"), (2.0, "tick"), (2.6, "tick"), (self.go, "whoosh")] + [(self.go + x, "pop") for x in self.tm if x < self.cap] + [(self.stop, "boom")]
        self.n = len(self.it)
        self.LW = 1080 / self.n
        self.B = T.get("bg", "green")

    def frame(self, t):
        T, img, q = self.T, bg(self.B, t), 0
        d = ImageDraw.Draw(img, "RGBA")
        y0, y1 = 1440, 640
        q = (t + 0.25) * 1.2 if t < 2.0 else max(0, min(t, self.stop) - self.go)
        for i in range(self.n):
            d.rectangle([i * self.LW + 5, y1 - 40, (i + 1) * self.LW - 5, y0 + 90], fill=(0, 0, 0, 60 if i % 2 else 36))
        for k in range(24):
            d.rectangle([k * 45, y1 - 22 + 22 * (k % 2), k * 45 + 45, y1 + 22 * (k % 2)], fill=(255, 255, 255, 230))
            d.rectangle([k * 45, y1 + 0 - 22 * (k % 2), k * 45 + 45, y1 + 22 - 22 * (k % 2)], fill=(20, 20, 26, 230))
        order = sorted(range(self.n), key=lambda i: self.tm[i])
        for i, s in enumerate(self.it):
            x, p = self.LW * (i + 0.5), min(1.0, q / self.tm[i])
            y = y0 - (y0 - y1) * p
            d.rounded_rectangle([x - 11, y, x + 11, y0], 10, fill=PAL[i % 8] + (200,))
            w = min(150, self.LW * 0.78)
            sp = ic(s[1])
            K.blit(img, sp, x, y - 26 + (6 * math.sin(t * 16 + i) if 0 < p < 1 else 0), w if sp.ratio < 1.2 else w / sp.ratio * 1.1)
            label(img, s[0], x, y0 + 26, self.LW, 38)
            if t > self.go:
                if p >= 1:
                    k = order.index(i) + 1
                    tx = f"{self.tm[i]:.1f} s" if self.tm[i] >= 1 else f"{self.tm[i]:.2f} s"
                    E.put(img, E.text_sprite(tx, 40, E.YELLOW), x, y1 - 128, E.clamp((q - self.tm[i]) / 0.2))
                    E.put(img, E.text_sprite(f"#{k}", 50), x, y1 - 186, E.clamp((q - self.tm[i]) / 0.2))
                elif t > self.stop:
                    v = self.tm[i]
                    tx = f"{v:.0f} s" if v < 120 else f"{v / 60:.0f} min" if v < 7200 else f"{v / 3600:.0f} h"
                    E.put(img, E.text_sprite(tx, 40, (255, 140, 120)), x, y - 130, E.clamp((t - self.stop) / 0.3))
        if t < 2.0:
            hook(img, T, t, 2.0, 230)
        elif t < self.go:
            E.pop_text(img, T["disttxt"], 60, 540, 230, t, 2.0, self.go, E.YELLOW)
            E.put(img, E.text_sprite("3" if t < 2.45 else "2" if t < 2.9 else "1", 150), 540, 370)
        else:
            E.put(img, E.text_sprite(f"{q:.1f} s", 120), 540, 220)
            E.pop_text(img, "real speed, real time", 46, 540, 320, t, self.go, self.stop, E.YELLOW, False)
            tail_text(img, T, t, self.stop + 0.6, self.DUR + 1, 330)
        return img


# ---------- 5: heartbeats you can hear ----------
class Beat(Base):
    """it: (name, icon, beats per minute, sub)"""
    def build(self):
        self.seq(1.8, 2.7, 0.35)
        ev = [(0, "boom")]
        for i, a in enumerate(self.at):
            p, k = 60 / self.it[i][2], 0
            while k * p < self.hold + 0.3 and k < 90:
                ev.append((a + k * p, "thump" if self.it[i][2] < 400 else "tick"))
                k += 1
        self.EVENTS, self.MUSIC = ev, 0.35

    def frame(self, t):
        img, i = bg(self.T.get("bg", "warm"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        bpm = self.it[i][2] if i >= 0 else 72
        a = self.at[i] if i >= 0 else 0
        ph = ((t - a) * bpm / 60) % 1 if t >= a else 0.99
        s = 1 + 0.22 * math.exp(-ph * 6)
        K.blit(img, emoji("❤️"), 540, 1330, 300 * s)
        pts = []
        for x in range(0, 1081, 6):                      # ECG trace
            tt = (t - a) - (1080 - x) / 420
            q = (tt * bpm / 60) % 1 if tt > 0 or i < 0 else 0.6
            w = min(1.0, 60 / bpm * 1.0)
            y = -150 * math.exp(-((q - 0.10) / (0.028 / w)) ** 2) + 50 * math.exp(-((q - 0.16) / (0.03 / w)) ** 2) - 24 * math.exp(-((q - 0.4) / (0.07 / w)) ** 2)
            pts.append((x, 1000 + y))
        d.line(pts, fill=(120, 255, 170, 60), width=20, joint="curve")
        d.line(pts, fill=(150, 255, 190, 255), width=7, joint="curve")
        if i < 0:
            hook(img, self.T, t, self.at[0] - 0.2)
            return img
        n, icon, b, sub = self.it[i]
        head(img, t, a - 0.1, self.until(i), n, f"{b:,} beats per minute", sub)
        k = E.clamp((t - a + 0.1) / 0.3)
        sp = ic(icon)
        K.blit(img, sp, 540, 660, (330 if sp.ratio < 1.15 else 330 / sp.ratio) * (0.7 + 0.3 * E.out_back(k)), alpha=k)
        tail_text(img, self.T, t, self.at[-1] + 1.6, self.DUR + 1, 1600)
        return img


# ---------- 6: live counters ----------
class Count(Base):
    """it: (label, icon, amount per second)"""
    def build(self):
        self.DUR, self.t0 = self.T.get("dur", 19.0), 0.9
        n = len(self.it)
        self.EVENTS = [(0, "boom")] + [(1.0 + 0.35 * i, "pop") for i in range(n)] + [(1.0 + k, "tick") for k in range(1, int(self.DUR) - 1)] + [(self.DUR - 4, "boom")]

    def frame(self, t):
        img, n = bg(self.T.get("bg", "night"), t), len(self.it)
        d = ImageDraw.Draw(img, "RGBA")
        hook(img, self.T, 1.0 if t > 1.0 else t, 99, 230)
        h = min(210, 1050 // n)
        for i, (lab, icon, r) in enumerate(self.it):
            k = E.out_back((t - 0.7 - 0.35 * i) / 0.35) if t > 0.7 + 0.35 * i else 0
            if k <= 0:
                continue
            y, v = 520 + h * i + h / 2, r * t
            x = 540 + (1 - min(1, k)) * 500
            d.rounded_rectangle([x - 480, y - h / 2 + 9, x + 480, y + h / 2 - 9], 34, fill=(0, 0, 0, 110), outline=PAL[i % 8] + (150,), width=4)
            sp = ic(icon)
            z = h * 0.62 * (1 + 0.06 * math.exp(-((v % 1) if r < 8 else (t * 4) % 1) * 5))
            K.blit(img, sp, x - 385, y, z if sp.ratio < 1 else z / sp.ratio)
            tx = f"{v:,.0f}" if r > 3 else f"{math.floor(v):,}" if r > 0.4 else f"{v:.1f}"
            sv = E.text_sprite(tx, 76 if len(tx) < 12 else 60, PAL[i % 8])
            E.put(img, sv, x - 290 + sv.width / 2, y - 24)
            sl = E.text_sprite(lab, 38, E.WHITE, False)
            E.put(img, sl, x - 290 + sl.width / 2, y + 48)
        tail_text(img, self.T, t, self.DUR - 4, self.DUR + 1, 1640)
        return img


# ---------- 7: dots ----------
class Dots(Base):
    """it: (name, number of dots, value text, sub); every dot is one unit. Sunflower layout that zooms out as the pile grows."""
    def build(self):
        self.seq(2.0, 1.7, 1.15, 1.8)
        self.N = [s[1] for s in self.it]
        self.cap = 60000
        k = np.arange(int(min(self.cap, max(self.N))) + 1, dtype=np.float32)
        self.r, self.a = np.sqrt(k + 0.5), k * 2.399963
        self.k, self.sh = k, 0.72 + 0.28 * np.random.default_rng(1).random((len(k), 1))

    def count(self, t):
        if t < self.t0:
            return self.N[-1]
        i = self.idx(t)
        p, n = (self.N[i - 1] if i else 1), self.N[i]
        k = E.smooth((t - self.at[i] + self.move) / self.move)
        return math.exp(math.log(p) * (1 - k) + math.log(n) * k)

    def frame(self, t):
        img, n = bg(self.T.get("bg", "night"), t), self.count(t)
        f = max(1.0, n / self.cap)                          # above the cap one drawn dot stands for several, and the label says so
        m = max(1, n / f)
        sc = 455 / (math.sqrt(m) + (0.78 if m < 400 else 0)) * (1 + 0.012 * math.sin(t * 1.5))
        N = int(m)
        col_ = np.array(PAL, np.float32)[np.minimum(np.searchsorted(self.N, self.k[:N] * f, "right"), len(self.N) - 1) % 8] * self.sh[:N]
        a = np.asarray(img).astype(np.float32).copy()
        ang = self.a[:N] + t * 0.12
        x, y = 540 + self.r[:N] * sc * np.cos(ang) * 0.97, 1010 + self.r[:N] * sc * np.sin(ang) * 0.97
        rad = max(0.7, sc * 0.78)
        if rad > 7:
            d = ImageDraw.Draw(img, "RGBA")
            rad = min(rad, 240)
            c = min(1, m - 1) if m < 400 else 1             # a single dot sits in the middle
            x, y = 540 + (x - 540) * c, 1010 + (y - 1010) * c
            for i in range(N):
                col = tuple(int(v) for v in col_[i])
                d.ellipse([x[i] - rad, y[i] - rad, x[i] + rad, y[i] + rad], fill=col + (255,))
                d.ellipse([x[i] - rad * .55, y[i] - rad * .6, x[i] - rad * .05, y[i] - rad * .1], fill=(255, 255, 255, 90))
        else:
            q = max(1, int(round(rad * 1.7)))
            xi, yi = x.astype(int), y.astype(int)
            for dy in range(q):
                for dx in range(q):
                    X, Y = xi + dx, yi + dy
                    ok = (X >= 0) & (X < E.W) & (Y >= 0) & (Y < E.H)
                    a[Y[ok], X[ok]] = col_[ok]
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if t < self.t0:
            hook(img, self.T, t, self.t0)
            return img
        i = self.idx(t)
        s = self.it[i]
        head(img, t, self.at[i] - 0.5, self.until(i), s[0], s[2], s[3], PAL[i % 8])
        E.put(img, E.text_sprite(f"1 dot = 1 {self.T['one']}" if f < 1.5 else f"1 dot = {float(f'{f:.2g}'):,.0f} {self.T['many']}", 44, E.SOFT, False), 540, 1550)
        tail_text(img, self.T, t, self.at[-1] + 1.4, self.DUR + 1, 1630)
        return img


# ---------- 8: dial ----------
class Gauge(Base):
    """it: (name, icon, value, value text, sub); lo/hi, log=True for a log scale, ticks: [(value, label)]"""
    def build(self):
        self.seq(1.9, 1.85, 0.7, 1.5)

    def pos(self, v):
        lo, hi = self.T["lo"], self.T["hi"]
        return E.clamp((math.log(max(v, lo * 1e-3 + 1e-12) / lo) / math.log(hi / lo)) if self.T.get("log") else (v - lo) / (hi - lo))

    def frame(self, t):
        T, img, i = self.T, bg(self.T.get("bg", "steel"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        cx, cy, R = 540, 1420, 460
        P = [self.pos(s[2]) for s in self.it]
        if i < 0:
            p = 0.5 + 0.5 * math.sin(t * 3 - 1.5)
        else:
            k = E.clamp((t - self.at[i] + self.move) / self.move)
            p0 = P[i - 1] if i else 0
            p = p0 + (P[i] - p0) * E.out_back(k, 1.1) + 0.004 * math.sin(t * 23)
        for j in range(60):
            f = j / 60
            c = E.ramp(np.array([f]), [(0, (70, 200, 160)), (.45, (250, 214, 70)), (.75, (250, 130, 50)), (1, (226, 40, 60))])[0]
            on = f <= p + 0.01
            d.arc([cx - R, cy - R, cx + R, cy + R], 180 + f * 180, 180 + (f + 1 / 60) * 180 - 0.6, fill=tuple(int(v) for v in c) + (255 if on else 60,), width=74)
        for v, l in T.get("ticks", []):
            a = math.pi * (1 + self.pos(v))
            d.line([cx + (R - 80) * math.cos(a), cy + (R - 80) * math.sin(a), cx + (R - 104) * math.cos(a), cy + (R - 104) * math.sin(a)], fill=(255, 255, 255, 200), width=6)
            E.put(img, E.text_sprite(l, 32, E.WHITE, False), cx + (R - 146) * math.cos(a), cy + (R - 146) * math.sin(a))
        d = ImageDraw.Draw(img, "RGBA")
        a = math.pi * (1 + p)
        nx, ny = math.cos(a), math.sin(a)
        d.polygon([(cx + (R - 24) * nx, cy + (R - 24) * ny), (cx - 20 * ny, cy + 20 * nx), (cx + 20 * ny, cy - 20 * nx)], fill=(255, 255, 255, 255))
        d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=(255, 255, 255, 255))
        d.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=(30, 34, 46, 255))
        if i < 0:
            hook(img, T, t, self.t0)
            return img
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - 0.35, e, s[0], s[3], s[4])
        k = E.clamp((t - self.at[i] + 0.35) / 0.3) * E.clamp((e - t) / 0.12)
        sp = ic(s[1])
        w = 410 if sp.ratio < 1 else 410 / sp.ratio
        K.blit(img, sp, 540, 705 + 8 * math.sin(t * 2.4), w * (0.75 + 0.25 * E.out_back(k)), alpha=k)
        tail_text(img, T, t, self.at[-1] + 1.3, self.DUR + 1, 1560)
        return img


# ---------- 9: trips ----------
class Trip(Base):
    """it: (name, icon, duration text, sub, start value, end value of the running clock, unit); a and b: icons, an/bn names"""
    def build(self):
        self.seq(2.0, 2.3, 0.45, 1.6)

    def frame(self, t):
        T, img, i = self.T, bg(self.T.get("bg", "space"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        xa, xb = 330, 330
        ya, yb = 1560, 760
        for k in range(16):
            y = ya - 110 - k * (ya - yb - 220) / 15
            d.ellipse([xa - 5, y - 5, xa + 5, y + 5], fill=(255, 255, 255, 110))
        for icn, y, nm in ((T["a"], ya, T["an"]), (T["b"], yb, T["bn"])):
            sp = ic(icn)
            K.blit(img, sp, xa, y, 190 if sp.ratio < 1.1 else 190 / sp.ratio)
            E.put(img, E.text_sprite(nm, 40), xa, y + (138 if y == ya else -128))
        for j in range(len(self.it)):                     # leaderboard
            if i >= 0 and t > self.at[j] + 1.5:
                q = E.clamp((t - self.at[j] - 1.5) / 0.25)
                y = 790 + j * 132
                d.rounded_rectangle([545, y - 54, 1040, y + 54], 24, fill=(0, 0, 0, int(130 * q)), outline=PAL[j % 8] + (int(200 * q),), width=3)
                K.blit(img, ic(self.it[j][1]), 604, y, 74 if ic(self.it[j][1]).ratio < 1 else 74 / ic(self.it[j][1]).ratio, alpha=q)
                tx = self.it[j][2]
                sv = E.text_sprite(tx, 44 if len(tx) < 13 else 34, PAL[j % 8])
                E.put(img, sv, 652 + sv.width / 2, y, q)
        if i < 0:
            k = (t * 0.6) % 1
            K.blit(img, ic(self.it[-1][1]), xa, ya - 100 - (ya - yb - 200) * k, 120)
            hook(img, T, t, self.t0)
            return img
        s, a = self.it[i], self.at[i]
        k = E.smooth((t - a) / 1.5)
        y = ya - 110 - (ya - yb - 220) * k
        d.line([xa, ya - 110, xa, y + 40], fill=PAL[i % 8] + (220,), width=12)
        sp = ic(s[1])
        K.blit(img, sp, xa + 8 * math.sin(t * 9), y, 140 if sp.ratio < 1 else 140 / sp.ratio)
        e = self.until(i)
        E.pop_text(img, s[0], 92 if len(s[0]) < 14 else 66, 540, 230, t, a - 0.3, e)
        if t >= a:
            v = s[4] * k
            tx = s[2] if k > 0.995 else (f"{v:,.0f} {s[5]}" if s[4] >= 10 else f"{v:.1f} {s[5]}")
            E.put(img, E.text_sprite(tx, 80, E.YELLOW), 540, 340)
        E.pop_text(img, s[3], 46, 540, 432, t, a + 1.5, e, E.WHITE, False)
        tail_text(img, T, t, self.at[-1] + 2.4, self.DUR + 1, 1770)
        return img


# ---------- 10: history on a clock ----------
class Clock(Base):
    """it: (title, sub, fraction of the full circle, clock text, bottom text, icon); marks: four labels"""
    def build(self):
        self.seq(2.0, 1.95, 0.8, 1.8)

    def frame(self, t):
        T, img, i = self.T, bg(self.T.get("bg", "space"), t), self.idx(t)
        d, cx, cy, R = ImageDraw.Draw(img, "RGBA"), 540, 960, 380
        F = [s[2] for s in self.it]
        if i < 0:
            f = 0.999 * (t / self.t0) ** 1.5
        else:
            p0 = F[i - 1] if i else 0
            f = p0 + (F[i] - p0) * E.smooth((t - self.at[i] + self.move) / self.move)
        box = [cx - R, cy - R, cx + R, cy + R]
        d.ellipse(box, outline=(255, 255, 255, 46), width=36)
        for j in range(len(F)):
            a0, a1 = F[j], F[j + 1] if j + 1 < len(F) else 1
            if f > a0:
                d.arc(box, a0 * 360 - 90, max(a0, min(f, a1)) * 360 - 90 + 0.3, fill=PAL[j % 8] + (255,), width=36)
        for h in range(24):
            a = h / 24 * 6.2832 - 1.5708
            q = 40 if h % 6 == 0 else 26
            d.line([cx + (R + 14) * math.cos(a), cy + (R + 14) * math.sin(a), cx + (R + q) * math.cos(a), cy + (R + q) * math.sin(a)], fill=(255, 255, 255, 190 if h % 6 == 0 else 90), width=5)
        for k, l in enumerate(T["marks"]):
            a = k / 4 * 6.2832 - 1.5708
            sp = E.text_sprite(l, 32, E.SOFT, False)
            E.put(img, sp, min(E.W - sp.width / 2 + 24, max(sp.width / 2 - 24, cx + (R + 96) * math.cos(a))), cy + (R + 70) * math.sin(a))
        a = f * 6.2832 - 1.5708
        d = ImageDraw.Draw(img, "RGBA")
        hx, hy = cx + (R - 18) * math.cos(a), cy + (R - 18) * math.sin(a)
        d.line([cx + 236 * math.cos(a), cy + 236 * math.sin(a), hx, hy], fill=(255, 255, 255, 235), width=8)
        d.ellipse([hx - 24, hy - 24, hx + 24, hy + 24], fill=(255, 255, 255, 255))
        if i < 0:
            sp = ic(self.it[0][5])
            K.blit(img, sp, cx, cy, 300 if sp.ratio < 1.05 else 300 / sp.ratio)
            hook(img, T, t, self.t0, 260)
            return img
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - 0.25, e, s[0], s[3], s[1], PAL[i % 8], 210)
        k = E.clamp((t - self.at[i] + 0.25) / 0.3) * E.clamp((e - t) / 0.12)
        sp = ic(s[5])
        K.blit(img, sp, cx, cy + 6 * math.sin(t * 2), (340 if sp.ratio < 1 else 340 / sp.ratio) * (0.75 + 0.25 * E.out_back(k)), alpha=k)
        E.pop_text(img, s[4], 48, 540, 1520, t, self.at[i] + 0.4, e, E.YELLOW, False)
        tail_text(img, T, t, self.at[-1] + 1.6, self.DUR + 1, 1610)
        return img


# ---------- 11: growing columns ----------
class Columns(Base):
    """it: (name, icon, value, value text), small to large. All columns rise at one speed, so the small ones stop first."""
    def build(self):
        self.t0, self.G = 2.0, 9.0
        m = max(s[2] for s in self.it)
        self.st = [self.t0 + 0.3 + self.G * (s[2] / m) ** 0.72 for s in self.it]
        self.DUR = round(self.t0 + 0.3 + self.G + 3.4, 2)
        self.EVENTS = [(0, "boom"), (self.t0, "whoosh")] + [(x, "pop") for x in self.st] + [(self.st[-1], "riser"), (self.st[-1] + 0.05, "boom")]
        self.m = m

    def frame(self, t):
        T, img, n = self.T, bg(self.T.get("bg", "night"), t), len(self.it)
        d, y0, H_, LW = ImageDraw.Draw(img, "RGBA"), 1540, 890, 1040 / n
        k = E.clamp((t - self.t0 - 0.3) / self.G) if t >= self.t0 else 0.25 + 0.75 * E.smooth(t / 1.6)
        lvl = self.m * k ** (1 / 0.72)
        d.rectangle([0, y0, E.W, E.H], fill=(0, 0, 0, 90))
        for i, (nm, icon, v, tx) in enumerate(self.it):
            x, h = 20 + LW * (i + 0.5), H_ * min(v, lvl) / self.m
            w, c = LW * 0.36, PAL[i % 8]
            d.rounded_rectangle([x - w, y0 - h - 10, x + w, y0 + 8], 14, fill=c + (255,))
            d.rectangle([x + w * 0.3, y0 - h, x + w, y0], fill=tuple(int(q * 0.76) for q in c) + (255,))
            sp = ic(icon)
            z = min(130, LW * 0.8)
            moving = lvl < v and t >= self.t0
            K.blit(img, sp, x, y0 - h - 18 - (z if sp.ratio < 1 else z) * 0.5 + (4 * math.sin(t * 20 + i) if moving else 9 * math.sin((t - self.st[i]) * 5) if t >= self.st[i] else 0), z if sp.ratio < 1 else z / sp.ratio)
            label(img, nm, x, y0 + 26, LW, 40)
            if t >= self.st[i]:
                E.put(img, E.text_sprite(tx, E.fit(tx, 46, LW * 0.96, lo=0.4), E.YELLOW), x, y0 - h - z - 50, E.clamp((t - self.st[i]) / 0.2), 0.7 + 0.3 * E.out_back((t - self.st[i]) / 0.3))
        if t < self.t0:
            hook(img, T, t, self.t0, 250)
        else:
            E.put(img, E.text_sprite(T["h"], 64), 540, 210)
            E.pop_text(img, T.get("wait", "wait for the last one"), 46, 540, 330, t, self.t0 + 0.3, self.st[-1], E.YELLOW, False)
            tail_text(img, T, t, self.st[-1] + 0.8, self.DUR + 1, 340)
        return img


# ---------- 12: orbits ----------
class Orbits(Base):
    """it: (name, icon, period in T['pu'] units, colour index); center icon; per = units per second"""
    def build(self):
        self.DUR = self.T.get("dur", 18.0)
        self.EVENTS = [(0, "boom"), (2.0, "whoosh"), (self.DUR - 4, "boom")] + [((k + 1) * self.it[0][2] / self.T["per"], "tick") for k in range(int(self.DUR * self.T["per"] / self.it[0][2])) if self.it[0][2] / self.T["per"] > 0.25]

    def frame(self, t):
        T, img, n = self.T, bg("space", t), len(self.it)
        d, cx, cy = ImageDraw.Draw(img, "RGBA"), 540, 830
        K.blit(img, ic(T["center"]), cx, cy, 120)
        pos = []
        for i, s in enumerate(self.it):
            r = 110 + (i + 1) * (390 / n)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, 60), width=3)
            a = -1.5708 + t * T["per"] / s[2] * 6.2832
            for k in range(26):                          # comet-like trail
                b = a - k * 0.022 * min(1.5, 3 * T["per"] / s[2] + 0.5)
                q = 11 * (1 - k / 26)
                d.ellipse([cx + r * math.cos(b) - q, cy + r * math.sin(b) - q, cx + r * math.cos(b) + q, cy + r * math.sin(b) + q], fill=PAL[i % 8] + (int(110 * (1 - k / 26)),))
            pos.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        for i, s in enumerate(self.it):
            K.blit(img, ic(s[1]), *pos[i], 62)
        cols = 2 if n > 4 else 1
        for i, s in enumerate(self.it):
            x, y = (290 + 500 * (i % 2), 1400 + (i // 2) * 84) if cols == 2 else (540, 1400 + i * 78)
            lap = t * T["per"] / s[2]
            E.put(img, E.text_sprite(f"{s[0]}  {math.floor(lap)}" if lap >= 1 else f"{s[0]}  {lap:.2f}", 42, PAL[i % 8]), x, y)
        if t < 2.2:
            hook(img, T, t, 2.2, 190)
        else:
            E.put(img, E.text_sprite(f"{t * T['per']:,.{0 if T['per'] > 3 else 1}f} {T['pu']}", 92), 540, 170)
            E.pop_text(img, "laps so far", 40, 540, 1345, t, 2.2, self.DUR + 1, E.SOFT, False)
            tail_text(img, T, t, self.DUR - 4, self.DUR + 1, 290)
        return img


# ---------- 13: spinning globes ----------
class Spin(Base):
    """it: (name, texture, rotation period in hours, text); per = hours per second. Negative period = backwards."""
    def build(self):
        self.DUR = self.T.get("dur", 17.0)
        self.EVENTS = [(0, "boom"), (2.0, "whoosh")] + [(2.2 + 0.3 * i, "pop") for i in range(len(self.it))] + [(self.DUR - 4, "boom")]

    def frame(self, t):
        a = np.asarray(bg("space", t)).astype(np.float32).copy()
        n = len(self.it)
        cols = 2
        rows = (n + 1) // 2
        gh = 1330 / rows
        P = []
        for i, s in enumerate(self.it):
            x, y = 290 + 500 * (i % cols) if not (n % 2 and i == n - 1) else 540, 410 + gh * (i // cols) + gh * 0.42
            c, al = E.planet(s[1], min(118, gh * 0.36), 0.3 - t * self.T["per"] / s[2], tilt=0.15)
            E.comp(a, c, al, x, y)
            P.append((x, y))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        for i, s in enumerate(self.it):
            E.put(img, E.text_sprite(s[0], 38), P[i][0], P[i][1] + min(118, gh * 0.36) + 28)
            if t > 2.2 + 0.3 * i:
                E.put(img, E.text_sprite(s[3], 34, E.YELLOW, False), P[i][0], P[i][1] + min(118, gh * 0.36) + 68)
        if t < 2.2:
            hook(img, self.T, t, 2.2, 230)
        else:
            E.put(img, E.text_sprite(self.T["speed"], 62), 540, 230)
            E.pop_text(img, "true relative speed", 44, 540, 316, t, 2.2, self.DUR - 4, E.YELLOW, False)
            tail_text(img, self.T, t, self.DUR - 4, self.DUR + 1, 330)
        return img


# ---------- 14: falling ----------
class Fall(Base):
    """it: (name, icon, gravity m/s2); drop height in m, real time"""
    def build(self):
        self.H0, self.go, self.cap = self.T["drop"], 3.0, self.T.get("cap", 13.0)
        self.tm = [math.sqrt(2 * self.H0 / s[2]) for s in self.it]
        self.stop = self.go + min(self.cap, max(self.tm))
        self.DUR = round(self.stop + 3.4, 2)
        self.EVENTS = [(0, "boom"), (2.0, "tick"), (2.5, "tick"), (self.go, "whoosh")] + [(self.go + x, "thump") for x in self.tm if x <= self.cap] + [(self.stop, "boom")]

    def frame(self, t):
        T, img, n = self.T, bg(self.T.get("bg", "night"), t), len(self.it)
        d, LW, y0, y1 = ImageDraw.Draw(img, "RGBA"), 1080 / n, 560, 1430
        q = t * 0.9 if t < 2.0 else max(0, min(t, self.stop) - self.go)
        for i, s in enumerate(self.it):
            x = LW * (i + 0.5)
            c = PAL[i % 8]
            d.rectangle([i * LW + 4, y0 - 60, (i + 1) * LW - 4, y1], fill=c + (26,))
            sp = ic(s[1])
            K.blit(img, sp, x, y1 + LW * 0.62, LW * 1.0)
            y = y0 + (y1 - y0 - 30) * min(1.0, 0.5 * s[2] * q * q / self.H0)
            d.line([x, y0, x, y], fill=(255, 255, 255, 70), width=6)
            for r, a in ((40, 60), (30, 255)):
                d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 90, 80, a))
            d.ellipse([x - 16, y - 18, x - 2, y - 4], fill=(255, 255, 255, 190))
        for i, s in enumerate(self.it):
            x = LW * (i + 0.5)
            E.put(img, E.text_sprite(s[0], 38 if n < 6 else 30), x, 1690)
            if t > self.go and q >= self.tm[i]:
                E.put(img, E.text_sprite(f"{self.tm[i]:.1f} s", 48, E.YELLOW), x, 1000, E.clamp((q - self.tm[i]) / 0.2))
                v = s[2] * self.tm[i] * 3.6
                E.put(img, E.text_sprite(f"{v:.0f}\nkm/h", 34, E.WHITE, False), x, 1090, E.clamp((q - self.tm[i]) / 0.2))
        if t < 2.0:
            hook(img, T, t, 2.0, 240)
        elif t < self.go:
            E.pop_text(img, T["droptxt"], 58, 540, 230, t, 2.0, self.go, E.YELLOW)
            E.put(img, E.text_sprite("READY" if t < 2.5 else "DROP!", 120), 540, 370)
        else:
            E.put(img, E.text_sprite(f"{q:.1f} s", 120), 540, 220)
            E.pop_text(img, "real time, no air", 44, 540, 320, t, self.go, self.stop, E.YELLOW, False)
            tail_text(img, T, t, self.stop + 0.6, self.DUR + 1, 340)
        return img


# ---------- 15: tones you can hear ----------
class Tone(Base):
    """it: (name, icon, frequency Hz, value text, sub, seconds)"""
    def build(self):
        self.seq(2.0, 2.6, 0.4, 1.4)
        self.EVENTS, self.MUSIC = [(0, "boom")], 0.22

    def EXTRA(self, out, SR):
        for a, s in zip(self.at, self.it):
            q = np.arange(int(self.hold * SR)) / SR
            w = np.sin(2 * np.pi * s[2] * q)
            env = np.clip(q / 0.08, 0, 1) * np.clip((self.hold - q) / 0.12, 0, 1)
            p = int(a * SR)
            out[p:p + len(q)] += w * env * (0.42 if s[2] < 400 else 0.2 if s[2] < 6000 else 0.16)

    def frame(self, t):
        T, img, i = self.T, bg(self.T.get("bg", "pink"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        f = self.it[max(i, 0)][2]
        cyc = 1.2 * (math.log2(f / 20) + 1) ** 1.35
        on = 1 if i < 0 else E.clamp((t - self.at[i]) / 0.15) * E.clamp((self.at[i] + self.hold - t) / 0.15)
        for w, al in ((30, 50), (10, 255)):
            pts = [(x, 1040 + 170 * (0.08 + 0.92 * on) * math.sin(x / 1080 * cyc * 6.2832 - t * 9) * math.sin(math.pi * x / 1080)) for x in range(0, 1081, 3)]
            d.line(pts, fill=(120, 230, 255, al), width=w, joint="curve")
        if i < 0:
            hook(img, T, t, self.at[0] - 0.2)
            return img
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - 0.2, e, s[0], s[3], s[4])
        sp = ic(s[1])
        z = 1 + 0.05 * on * math.sin(t * 40)
        K.blit(img, sp, 540, 690, (280 if sp.ratio < 1 else 280 / sp.ratio) * z, alpha=E.clamp((t - self.at[i] + 0.2) / 0.2))
        E.put(img, E.text_sprite("sound playing" if on > 0.5 else "...", 42, E.SOFT, False), 540, 1330)
        tail_text(img, T, t, self.at[-1] + 1.6, self.DUR + 1, 1500)
        return img


# ---------- 16: nested zoom-out ----------
class Nest(Base):
    """it: (name, icon, size in m, value text, sub, screen px); every object sits in the centre of the next one"""
    def build(self):
        self.seq(2.0, 1.9, 0.95, 1.7)
        self.SC = [(s[5] if len(s) > 5 else 660) / s[2] for s in self.it]

    def frame(self, t):
        T, img, i = self.T, _bg(self.T.get("bg", "space")).copy(), self.idx(t)
        if i < 0:
            S = self.SC[-1] * (1.05 - 0.03 * t)
        else:
            a = self.at[i]
            s0 = self.SC[i - 1] * 0.97 if i else self.SC[-1] * 0.99
            k = E.smooth((t - a + self.move) / self.move)
            S = math.exp(math.log(s0) * (1 - k) + math.log(self.SC[i]) * k) * (1 - 0.03 * E.clamp((t - a) / self.hold))
        K.zoom_stars(img, -math.log(S) * 0.6, t)
        for s, sc in reversed(list(zip(self.it, self.SC))):
            w = s[2] * S
            if 3 < w < 9000:
                K.blit(img, ic(s[1]), 540, 930, w, alpha=E.clamp((w - 3) / 12) * E.clamp((s[2] * sc * 6 - w) / (s[2] * sc * 3)))
        d = ImageDraw.Draw(img, "RGBA")
        if i < 0:
            hook(img, T, t, self.t0)
            return img
        if i and t > self.at[i]:
            w = self.it[i - 1][2] * S
            if w < 120:
                r = max(24, w / 2 + 16) + 3 * math.sin(t * 6)
                q = E.clamp((t - self.at[i]) / 0.3)
                d.ellipse([540 - r, 930 - r, 540 + r, 930 + r], outline=(255, 214, 64, int(230 * q)), width=4)
                E.put(img, E.text_sprite(self.it[i - 1][0], 32, E.YELLOW, False), 540, 930 + r + 26, q)
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - 0.3, e, s[0], s[3], s[4])
        tail_text(img, T, t, self.at[-1] + 1.5, self.DUR + 1, 1560)
        return img


STYLES = dict(zoom=Zoom, journey=Journey, race=Race, beat=Beat, count=Count, dots=Dots, gauge=Gauge, trip=Trip, clock=Clock, columns=Columns, orbits=Orbits, spin=Spin, fall=Fall, tone=Tone, nest=Nest)
