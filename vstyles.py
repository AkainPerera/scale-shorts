"""vstyles.py - voiced versions of the data-driven styles in styles.py. Spoken lines in scripts_all.py (or scripts_example.py) set scene timing.
Everything stays above y = 1500 to leave bottom safe-zone margin for vertical Shorts overlays."""
import math

import numpy as np
from PIL import Image, ImageDraw

import asteroids_bg as A
import backdrops as BD
import beasts as B
import engine as E
import kit as K
import styles as ST
import voiced
from vscene import VZ

PAL, blit, put, txt = ST.PAL, K.blit, E.put, E.text_sprite


def ic(x):
    """Icons of styles.py plus 'a:kind' (true-proportion animals from beasts.py); people are the drawn figure."""
    if isinstance(x, str) and x.startswith("a:"):
        return B.still(x[2:])[0]
    if x == "mars":
        return red_mountain()
    if isinstance(x, str) and x.startswith("pl:"):
        return plane(x[3:])
    if x in ("ptero", "flea", "albatross", "sr71", "mig25", "concorde", "aurora", "noctilucent", "tanker"):
        return DRAWN[x]()
    if isinstance(x, str) and x.startswith("rk:"):
        return rocket(x[3:])
    return K.person() if x == "🧍" else ST.ic(x)


@K.lru_cache(1)
def ptero():
    """Quetzalcoatlus from the front: long skin wings, long neck and beak."""
    c, dk, mem = (150, 104, 72, 255), (108, 72, 52, 255), (196, 142, 98, 255)
    half = [(300, 150), (380, 96), (470, 84), (690, 150), (560, 158), (470, 190), (390, 226), (330, 250), (300, 256)]
    p = [(half, mem), ([(700 - x, y) for x, y in [(400, 150)] + half[1:-1] + [(400, 256)]], mem)]
    for s in (0, 1):
        f = (lambda x: 700 - x) if s else (lambda x: x)
        p.append(([(f(330), 150), (f(380), 88), (f(470), 74), (f(695), 146), (f(695), 154), (f(470), 92), (f(386), 106), (f(344), 170)], c))
    p += [("e", (318, 120, 382, 270), c), ([(334, 262), (322, 312), (330, 312), (346, 266)], dk), ([(366, 262), (378, 312), (370, 312), (354, 266)], dk),
          ([(338, 140), (344, 60), (362, 60), (364, 140)], c), ("e", (332, 34, 372, 74), c), ([(340, 40), (352, 4), (366, 44)], (220, 90, 60, 255)), ([(338, 62), (366, 62), (354, 128)], (232, 190, 110, 255)), ("e", (340, 48, 347, 55), (20, 20, 26, 255)), ("e", (357, 48, 364, 55), (20, 20, 26, 255))]
    return K.Sprite(K.poly(700, 316, p))


@K.lru_cache(1)
def albatross():
    """White bird with long narrow wings and dark tips, from the front."""
    p = []
    for s in (0, 1):
        f = (lambda x: 700 - x) if s else (lambda x: x)
        p += [([(f(340), 96), (f(470), 54), (f(600), 66), (f(696), 112), (f(590), 100), (f(470), 96), (f(350), 140)], (244, 246, 250, 255)), ([(f(560), 60), (f(600), 66), (f(696), 112), (f(590), 100), (f(540), 97)], (52, 56, 68, 255))]
    p += [("e", (306, 70, 394, 170), (252, 252, 255, 255)), ("e", (322, 40, 378, 100), (252, 252, 255, 255)), ([(338, 74), (362, 74), (350, 112)], (244, 170, 110, 255)), ("e", (332, 60, 340, 69), (20, 20, 26, 255)), ("e", (360, 60, 368, 69), (20, 20, 26, 255))]
    return K.Sprite(K.poly(700, 180, p))


@K.lru_cache(1)
def flea():
    """Side view: narrow tall body, small head, big hind legs."""
    b, dk, lt = (150, 78, 40, 255), (96, 46, 26, 255), (190, 112, 62, 255)
    leg = lambda *q, w=11: ([(x - w, y) for x, y in q] + [(x + w, y) for x, y in q[::-1]], dk)
    p = [leg((330, 300), (420, 210), (450, 330), (520, 450), w=16), leg((250, 320), (300, 400), (350, 470)), leg((190, 310), (180, 400), (130, 470))]
    p += [("e", (110, 90, 430, 360), b)] + [("e", (110 + 34 * i, 96 + 6 * i, 190 + 48 * i, 354 - 6 * i), lt if i % 2 else b) for i in range(5)]
    p += [("e", (60, 190, 190, 330), b), ("e", (92, 230, 116, 254), (18, 14, 16, 255)), leg((92, 318), (80, 370), (70, 400), w=7), leg((150, 330), (120, 400), (60, 460))]
    return K.Sprite(K.poly(560, 490, p))


def jet(half, c, dk, extra=()):
    """Top view of a jet from its right half outline, nose up, then tilted."""
    p = [([(x, y) for x, y in half], c), ([(400 - x, y) for x, y in half], c)]
    for q, col in extra:
        p += [(q, col), ([(400 - x, y) for x, y in q], col)]
    im = K.poly(400, 700, p + [([(196, 60), (204, 60), (206, 640), (194, 640)], dk)])
    im = im.rotate(-42, expand=True, resample=Image.BICUBIC)
    return K.Sprite(im.crop(im.getbbox()))


@K.lru_cache(1)
def sr71():
    c, d = (52, 58, 74, 255), (86, 96, 120, 255)
    return jet([(200, 10), (212, 60), (228, 200), (236, 330), (262, 360), (268, 330), (276, 330), (284, 372), (384, 520), (380, 556), (290, 560), (280, 612), (264, 612), (256, 566), (218, 580), (208, 650), (200, 650)], c, d,
               [([(262, 372), (276, 318), (290, 372), (290, 590), (262, 590)], d), ([(202, 90), (210, 90), (212, 130), (202, 130)], (150, 200, 235, 255))])


@K.lru_cache(1)
def mig25():
    c, d = (176, 186, 200, 255), (120, 130, 146, 255)
    return jet([(200, 10), (214, 90), (222, 200), (262, 214), (264, 330), (392, 480), (392, 520), (268, 520), (330, 610), (330, 640), (262, 640), (258, 670), (200, 670)], c, d,
               [([(228, 214), (260, 214), (258, 665), (232, 665)], d), ([(202, 100), (212, 100), (214, 165), (202, 165)], (70, 120, 170, 255)), ([(330, 418), (344, 434), (344, 470), (330, 470)], (214, 60, 50, 255))])


@K.lru_cache(8)
def plane(kind):
    """Top views with real proportions; coordinates are metres from the nose and from the centre line."""
    W_, G, DK, B = (240, 243, 248, 255), (176, 186, 200, 255), (70, 78, 94, 255), (52, 112, 214, 255)
    span, L, k = {"wright": (12.3, 6.4), "737": (35.8, 39.5), "747": (68.4, 70.6), "a380": (79.8, 72.7), "roc": (117, 73)}[kind] + (0,)
    k = 960 / span
    X, Y = (lambda x: 480 + x * k + 6), (lambda y: y * k + 6)
    P = []
    def both(q, c):
        P.extend([([(X(s * x), Y(y)) for x, y in q], c) for s in (1, -1)])
    def body(cx, r, y0, y1, c, tail=.24):
        q = [(r * math.sin(i / 12 * math.pi / 2), y0 + r * 1.9 * (1 - math.cos(i / 12 * math.pi / 2))) for i in range(13)] + [(r, y1 - (y1 - y0) * tail), (r * .16, y1)]
        P.append(([(X(cx + a), Y(b)) for a, b in q] + [(X(cx - a), Y(b)) for a, b in q[::-1]], c))
    if kind == "wright":
        C, S = (238, 222, 184, 255), (150, 104, 60, 255)
        P += [([(X(-2.6), Y(0)), (X(2.6), Y(0)), (X(2.6), Y(.7)), (X(-2.6), Y(.7))], C)]
        both([(.6, .3), (.72, .3), (.72, 5.9), (.6, 5.9)], S)
        P += [([(X(-6.15), Y(2.3)), (X(6.15), Y(2.3)), (X(6.1), Y(4.0)), (X(-6.1), Y(4.0))], C)]
        for i in range(-12, 13):
            P += [([(X(i * .5 - .03), Y(2.3)), (X(i * .5 + .03), Y(2.3)), (X(i * .5 + .03), Y(4.0)), (X(i * .5 - .03), Y(4.0))], (206, 184, 140, 255))]
        P += [([(X(-.35), Y(2.5)), (X(.1), Y(2.5)), (X(.1), Y(4.1)), (X(-.35), Y(4.1))], (60, 66, 90, 255))]
        both([(1.0, 4.5), (2.6, 4.5), (2.6, 4.62), (1.0, 4.62)], S)
        both([(.45, 5.2), (.55, 5.2), (.55, 6.4), (.45, 6.4)], C)
    elif kind == "roc":
        P += [([(X(-58.5), Y(31)), (X(-58.5), Y(34)), (X(-9), Y(37)), (X(9), Y(37)), (X(58.5), Y(34)), (X(58.5), Y(31)), (X(9), Y(26)), (X(-9), Y(26))], W_)]
        for x in (18.5, 24.5, 30.5):
            both([(x - 1.5, 22), (x + 1.5, 22), (x + 1.2, 30), (x - 1.2, 30)], G)
        for s in (1, -1):
            body(s * 13.5, 3.1, 0, 72, W_)
            P += [([(X(s * 13.5 - 11), Y(66)), (X(s * 13.5 + 11), Y(66)), (X(s * 13.5 + 10), Y(70)), (X(s * 13.5 - 10), Y(70))], W_),
                  ([(X(s * 13.5 - .4), Y(56)), (X(s * 13.5 + .4), Y(56)), (X(s * 13.5 + .4), Y(71)), (X(s * 13.5 - .4), Y(71))], B)]
        P += [([(X(13.5 - 1.9), Y(2.2)), (X(13.5 + 1.9), Y(2.2)), (X(13.5 + 2.3), Y(4)), (X(13.5 - 2.3), Y(4))], DK)]
    else:
        h, r = span / 2, {"737": 2.0, "747": 3.3, "a380": 3.7}[kind]
        root, sweep, cr, ct = L * .30, h * .62, L * .22, L * .05
        both([(r * .7, root), (h, root + sweep), (h, root + sweep + ct), (h * .38, root + cr + h * .12), (r * .7, root + cr + 1)], G)
        for u in ((.34,) if kind == "737" else (.36, .66)):
            x, y = h * u, root + sweep * u
            e = r * .62
            both([(x - e, y - e * 2.6), (x + e, y - e * 2.6), (x + e * .8, y + e * 2.2), (x - e * .8, y + e * 2.2)], DK)
        both([(r * .4, L * .87), (h * .36, L * .955), (h * .36, L * .985), (r * .3, L * .96)], G)
        body(0, r, 0, L, W_)
        P += [([(X(-r * .16), Y(L * .82)), (X(r * .16), Y(L * .82)), (X(r * .16), Y(L)), (X(-r * .16), Y(L))], B),
              ([(X(-r * .62), Y(r * .85)), (X(r * .62), Y(r * .85)), (X(r * .8), Y(r * 1.35)), (X(-r * .8), Y(r * 1.35))], DK)]
    im = K.poly(972, int(L * k) + 14, P)
    return K.Sprite(im.crop(im.getbbox()))


@K.lru_cache(1)
def tanker():
    """Seawise Giant from the side: 458 m long, very low, bridge at the stern."""
    r, h, w, g = (206, 66, 54, 255), (104, 122, 150, 255), (238, 240, 244, 255), (120, 130, 146, 255)
    p = [([(14, 92), (980, 92), (1000, 74), (990, 128), (984, 128), (20, 128)], h), ([(20, 128), (984, 128), (996, 134), (980, 150), (40, 150), (22, 140)], r),
         ([(60, 92), (60, 40), (128, 40), (128, 92)], w), ([(50, 40), (138, 40), (138, 30), (50, 30)], w), ([(74, 30), (98, 30), (96, 4), (78, 4)], (214, 120, 40, 255)), ([(150, 84), (950, 84), (950, 88), (150, 88)], g)]
    p += [([(66, y), (122, y), (122, y + 5), (66, y + 5)], (70, 100, 140, 255)) for y in (46, 57, 68, 79)]
    p += [([(x, 92), (x, 62), (x + 5, 62), (x + 5, 92)], g) for x in (300, 470, 560, 730)] + [([(x - 24, 66), (x + 29, 58), (x + 29, 62), (x - 24, 70)], g) for x in (470, 560)]
    return K.Sprite(K.poly(1004, 154, p))


@K.lru_cache(1)
def concorde():
    c, d = (240, 243, 248, 255), (150, 160, 176, 255)
    return jet([(200, 6), (210, 60), (216, 200), (232, 270), (262, 380), (334, 520), (338, 560), (222, 580), (208, 690), (200, 690)], c, d,
               [([(262, 520), (292, 520), (292, 588), (262, 588)], d), ([(203, 62), (209, 62), (211, 84), (203, 84)], (60, 90, 130, 255))])


def glow(rgb, a):
    im = np.zeros(a.shape + (4,), np.float32)
    im[..., :3], im[..., 3] = rgb, np.clip(a, 0, 1) * 255
    return K.Sprite(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8), "RGBA"))


@K.lru_cache(1)
def aurora():
    """Green curtains that fade to purple at the top."""
    y, x = np.mgrid[0:560, 0:760].astype(np.float32)
    a, up = np.zeros((560, 760), np.float32), np.zeros((560, 760), np.float32)
    for c, amp, f, h, g in ((400, 46, 90, 300, 1.0), (330, 38, 70, 240, .7), (470, 30, 110, 260, .6)):
        base = c + amp * np.sin(x / f + c) + 18 * np.sin(x / 31 + c)
        u = (base - y) / h                                   # 0 at the lower edge, 1 at the top
        ray = .62 + .38 * np.sin(x / 9 + 3 * np.sin(x / 47 + c))
        q = np.where(u > 0, np.exp(-2.6 * u) * ray, np.exp(np.minimum(u, 0) * 26)) * g
        up = np.where(q > a, np.clip(u, 0, 1), up)
        a = np.maximum(a, q)
    a *= np.clip(np.minimum(x, 760 - x) / 130, 0, 1)
    k = np.clip(up * 1.7, 0, 1)[..., None]
    return glow(np.array([70, 255, 150]) * (1 - k) + np.array([190, 90, 255]) * k, a)


@K.lru_cache(1)
def noctilucent():
    """Thin electric-blue wavy bands."""
    y, x = np.mgrid[0:420, 0:760].astype(np.float32)
    w = y + 26 * np.sin(x / 95) + 10 * np.sin(x / 33 + y / 60)
    a = (.5 + .5 * np.sin(w / 11)) ** 2 * (.55 + .45 * np.sin(w / 47 + x / 160)) + .22 * (.5 + .5 * np.sin(x / 21 + w / 15))
    a *= np.clip(1.15 - ((x - 380) / 370) ** 2 - ((y - 210) / 200) ** 2, 0, 1)
    return glow(np.array([150, 220, 255]), a * 1.05)


DRAWN = dict(ptero=ptero, albatross=albatross, flea=flea, sr71=sr71, mig25=mig25, concorde=concorde, aurora=aurora, noctilucent=noctilucent, tanker=tanker)


@K.lru_cache(8)
def rocket(kind):
    """Simple true-proportion rockets. Coordinates in metres from the ground up, half widths."""
    WH, BK, ST_, DK = (238, 241, 246, 255), (34, 36, 44, 255), (178, 188, 200, 255), (70, 74, 84, 255)
    nose = lambda y0, y1, w: [(w * math.cos(i / 16 * math.pi / 2) ** .7 if i < 16 else 0, y0 + (y1 - y0) * i / 16) for i in range(17)]
    P = {"electron": (18, [(.6, .6, 0, 15.5, BK)], nose(15.5, 18, .6), BK, [(.6, 11.7, 12.1, ST_)], []),
         "falcon": (70, [(1.85, 1.85, 0, 56, WH), (1.85, 2.6, 56, 58, WH), (2.6, 2.6, 58, 65, WH)], nose(65, 70, 2.6), WH, [(1.85, 41, 47, BK), (1.85, 0, 2.5, BK)], [(1.85, 3.6, 0, 11, BK)]),
         "saturn": (111, [(5, 5, 0, 42, WH), (5, 5, 42, 67, WH), (5, 3.3, 67, 70, WH), (3.3, 3.3, 70, 86, WH), (3.3, 2, 86, 93, ST_), (2, 2, 93, 97, ST_), (2, .4, 97, 101, WH), (.4, .4, 101, 109, WH)], nose(109, 111, .4), WH,
                    [(5, 9, 13, BK), (5, 38, 43, BK), (5, 64, 67, BK), (3.3, 70, 72, BK), (5, 24, 25.5, BK)], [(5, 8.6, 0, 8, ST_)]),
         "starship": (123, [(4.5, 4.5, 0, 71, ST_), (4.5, 4.5, 71, 73, DK), (4.5, 4.5, 73, 108, ST_)], nose(108, 123, 4.5), ST_, [(4.5, 70.5, 73, DK), (4.5, 0, 2, DK)], [(4.5, 8.2, 74, 84, DK), (4.5, 6.8, 109, 116, DK), (4.5, 6.6, 64, 67, DK)])}[kind]
    H, body, top, tc, bands, fins = P
    k = 1300 / H
    w = max([b[1] for b in fins] + [b[0] for b in body] + [b[1] for b in body])
    W_ = int(2 * w * k) + 12
    X, Y = (lambda x: W_ / 2 + x * k), (lambda y: 1302 - y * k)
    L = []
    for r, r2, y0, y1, c in fins:
        L += [([(X(s * r * .9), Y(y0)), (X(s * r2), Y(y0)), (X(s * r2), Y(y0 + (y1 - y0) * .35)), (X(s * r * .9), Y(y1))], c) for s in (-1, 1)]
    for a, b, y0, y1, c in body:
        L += [([(X(-a), Y(y0)), (X(a), Y(y0)), (X(b), Y(y1)), (X(-b), Y(y1))], c)]
    L += [([(X(-x), Y(y)) for x, y in top] + [(X(x), Y(y)) for x, y in top[::-1]], tc)]
    for r, y0, y1, c in bands:
        L += [([(X(-r), Y(y0)), (X(r), Y(y0)), (X(r), Y(y1)), (X(-r), Y(y1))], c)]
    im = K.poly(W_, 1304, L)
    a = np.asarray(im).astype(np.float32).copy()          # round shading
    al = a[..., 3] > 40
    cnt = np.maximum(al.sum(1, keepdims=True), 1)
    u = (np.cumsum(al, 1) / cnt) * 2 - 1
    a[..., :3] *= np.clip(1.08 - .5 * np.clip(u + .25, -1, 1) ** 2 - .16 * u, .35, 1.1)[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    return K.Sprite(im.crop(im.getbbox()))


@K.lru_cache(1)
def red_mountain():
    """Olympus Mons: the mountain picture in Mars colours, without snow."""
    a = np.asarray(A.mountain().m[0]).astype(np.float32).copy()
    g = a[..., :3].mean(-1, keepdims=True)
    a[..., :3] = np.array([196, 96, 58]) * (.45 + .75 * np.clip(g / 190, 0, 1))
    return K.Sprite(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA"))


def fitw(sp, z):
    """Width that puts the picture inside a z by z box."""
    return z if sp.ratio < 1 else z / sp.ratio


def card(img, text, y=300, size=122):
    """The hook card: fully visible from the first frame."""
    put(img, txt(text, E.fit(text, size, 960), maxw=1010), 540, y)


def head(img, t, a, e, name, val, col=E.YELLOW, y=235):
    E.pop_text(img, name, 100 if len(name) < 13 else 82 if len(name) < 18 else 66 if len(name) < 24 else 54, 540, y, t, a, e)
    if val:
        E.pop_text(img, val, 70 if len(val) < 20 else 58, 540, y + 108, t, a + .1, e, col)


class Base:
    MOVE, CY, GAIN = .75, 1455, .20

    def __init__(self, T):
        self.T, self.it, self.CHORDS = T, T["it"], K.WARM
        self.V = voiced.Voice(T["k"], T["music"], T.get("gain", self.GAIN))
        self.t0 = self.V.put("hook", .05) + .08
        self.EXTRA, self.SFX = self.V.extra, .55
        self.build()

    def frame(self, t):
        return self.V.caption(self.draw(t), t, self.CY)

    def has(self, n):
        return str(n) in self.V.L

    def seq(self, extra=0.0, low=.7):
        """Arrival times for one-by-one styles: every item stays for as long as its sentence."""
        V, t, n = self.V, self.t0, len(self.it)
        self.at, self.hold, self.move = [], [], self.MOVE
        for i in range(n):
            e = V.put(str(i), t + .12) if self.has(i) else t + self.MOVE + .4
            if i == n - 1 and self.has("loop"):
                e = V.put("loop", e + extra + .08)
            a = t + self.MOVE
            self.at.append(a)
            self.hold.append(max(e + .1 - a, low) + (extra if i < n - 1 or not self.has("loop") else 0))
            t = a + self.hold[-1]
        self.DUR = round(t + .2, 2)
        self.EVENTS = [(0, "boom")] + [e for a in self.at[:-1] for e in ((a - self.MOVE / 2, "whoosh"), (a, "pop"))] + [(self.at[-1], "riser"), (self.at[-1] + .05, "boom")]

    def live(self, marks, start=0.0):
        """Lines after the hook in script order. T['anchors'][name] is a mark name or a number of seconds; a line never starts before its mark."""
        for n in self.V.L:
            if n != "hook":
                a = self.T["anchors"].get(n, "")
                self.V.put(n, marks[a] if a in marks else start + float(a) if a else self.t0)
        self.end = max(self.V.end(n) for n in self.V.L)

    def idx(self, t):
        return max([-1] + [i for i, a in enumerate(self.at) if t >= a - self.move])

    def until(self, i):
        return self.at[i + 1] - self.move + .1 if i + 1 < len(self.at) else self.DUR + 1

    def said(self, t):
        """Index of the item whose line was started last."""
        k = [int(n) for n, a in self.V.at.items() if n.isdigit() and a <= t]
        return k[-1] if k else -1


class Zoom(Base):
    def build(self):
        T, ground, stops = self.T, self.T.get("mode") == "ground", []
        for i, x in enumerate(self.it):
            sp, o = ic(x[1]), dict(x[6]) if len(x) > 6 else {}
            w = x[2] if x[3] == "w" else x[2] / sp.ratio
            if x[1] == "b":
                o = {"fit": 300, "gap": 1.4, "shift": .5} | o
            elif x[1] == "p:saturn":
                o = {"fit": 330, "gap": .7, "shift": .15} | o
            elif T["k"] == "spacemountains":
                o = {"foot": .55, "fit": 1500, "vh": 640, "gap": .02, "shift": .12} | o
            elif str(x[1]).startswith("a:"):
                o = {"fit": 880, "gap": .08} | o
            d = dict(name=x[0], w=w, sp=sp, val=x[4], sub="") | o
            n = (str(i),) if self.has(i) else None
            if i == len(self.it) - 1:
                n = tuple(k for k in (str(i), "loop") if self.has(k))
            if n is None:
                d["lab"] = x[0].title()
            stops.append((n, d))
        kinds = [k for k, s in enumerate([s for s in stops if s[0]])]
        back = A.bg if ground and not T.get("bg") else (lambda S, t: ST.bg(T["bg"], t)) if T.get("bg") else None
        self.z = VZ(self.V, stops, self.t0, first=T.get("first", kinds[-1]), mode="ground" if ground else "space", bg=back, chords=self.CHORDS, fit=(640, 760) if ground else (740, 760), cy=900, ground=1330)
        if not ground and T.get("bg"):
            self.z.mode = "plain"
        self.DUR = self.z.DUR
        self.EVENTS = [(0, "boom")] + [e for s in self.z.seg for e in ((s[0] + .4, "whoosh"), (s[1], "pop"))] + [(self.z.seg[-1][1], "riser"), (self.z.seg[-1][1] + .05, "boom")]

    def draw(self, t):
        img = self.z.frame(t)
        if t < self.t0:
            card(img, self.T["card"])
        return img


class Journey(Base):
    def build(self):
        T, V, t = self.T, self.V, self.t0

        def mk(icon, w):
            if callable(icon):
                return icon
            sp = ic(icon)
            return lambda img, x, y, t: blit(img, sp, x + 22 * math.sin(t * .9), y + 14 * math.sin(t * 2.0), fitw(sp, w))
        stops = [(0, "", "", mk(T["start"], 300), 0)]
        for i, s in enumerate(self.it):
            e = V.put(str(i), t + .12) if self.has(i) else t + 1.2
            if i == len(self.it) - 1 and self.has("loop"):
                e = V.put("loop", e + .08)
            h = max(e + .1 - t - .85, .6)
            stops.append((s[0], s[1], "", mk(s[3], s[4] if len(s) > 4 else 480), h))
            t += .85 + h
        fmt = T.get("fmt") or ((lambda v: f"{v:,.0f} m") if stops[-1][0] < 99000 else (lambda v: f"{v:,.0f} m" if v < 9900 else f"{v / 1000:,.0f} km"))
        back = T["world"] if callable(T["world"]) else {"sea": ST.sea_bg, "sky": BD.sky_bg, "earth": BD.earth_bg}[T["world"]]
        self.j = K.Journey(stops, "", "", "m", back, T.get("dirn", -1 if T["world"] == "sky" else 1), move=.85, t0=self.t0, tail=.2, chords=self.CHORDS, fmt=fmt, fy=960)
        self.DUR, self.EVENTS = self.j.DUR, self.j.EVENTS

    def draw(self, t):
        img = self.j.frame(t)
        if t < self.t0:
            card(img, self.T["card"], 320)
        return img


class Race(Base):
    """Real-time race. Marks: go, f0..fn (finish of a lane), stop."""
    CY = 1470

    def build(self):
        T, V = self.T, self.V
        self.D = T["dist"]
        self.go = V.put("ready", self.t0) + .12
        self.tm = [self.D / s[2] for s in self.it]
        cap = min(T.get("cap", 11.0), max(self.tm))
        self.stop = self.go + cap
        del V.at["ready"]
        V.at["ready"] = round(self.go - .12 - V.d("ready"), 3)
        self.live({"go": self.go, "stop": self.stop} | {f"f{i}": self.go + min(x, cap) for i, x in enumerate(self.tm)})
        self.DUR = round(max(self.end, self.stop + .6) + .3, 2)
        self.EVENTS = [(0, "boom"), (self.go, "whoosh")] + [(self.go + x, "pop") for x in self.tm if x < cap] + [(self.stop, "boom")]
        self.n = len(self.it)
        self.LW = 1080 / self.n

    def live(self, marks, start=0.0):
        a = self.T["anchors"]
        for n in self.V.L:
            if n not in ("hook", "ready"):
                self.V.put(n, marks[a[n]] if a.get(n) in marks else self.go + float(a.get(n) or 0))
        self.end = max(self.V.end(n) for n in self.V.L)

    def draw(self, t):
        T, img = self.T, ST.bg(self.T.get("bg", "green"), t)
        d = ImageDraw.Draw(img, "RGBA")
        y0, y1 = 1275, 620
        q = (t + .25) * 1.2 if t < self.t0 else max(0, min(t, self.stop) - self.go)
        for i in range(self.n):
            d.rectangle([i * self.LW + 5, y1 - 40, (i + 1) * self.LW - 5, y0 + 120], fill=(0, 0, 0, 66 if i % 2 else 40))
        for k in range(24):
            d.rectangle([k * 45, y1 - 22 + 22 * (k % 2), k * 45 + 45, y1 + 22 * (k % 2)], fill=(255, 255, 255, 230))
            d.rectangle([k * 45, y1 - 22 * (k % 2), k * 45 + 45, y1 + 22 - 22 * (k % 2)], fill=(20, 20, 26, 230))
        order = sorted(range(self.n), key=lambda i: self.tm[i])
        for i, s in enumerate(self.it):
            x, p = self.LW * (i + .5), min(1.0, q / self.tm[i])
            y = y0 - (y0 - y1) * p
            d.rounded_rectangle([x - 12, y, x + 12, y0], 10, fill=PAL[i % 8] + (210,))
            if 0 < p < 1:                                 # speed lines
                for k in range(4):
                    L = min(y0 - y, 26 + s[2] / max(z[2] for z in self.it) * 150) * (.6 + .4 * ((k * 3) % 4) / 3)
                    d.line([x - 42 + 28 * k, y + 50, x - 42 + 28 * k, y + 50 + L], fill=(255, 255, 255, 70), width=5)
            sp = ic(s[1])
            blit(img, sp, x, y - 26 + (6 * math.sin(t * 16 + i) if 0 < p < 1 else 0), fitw(sp, min(168, self.LW * .84)))
            ST.label(img, s[0], x, y0 + 26, self.LW, 38)
            if t > self.go:
                if p >= 1:
                    k, a = order.index(i) + 1, E.clamp((q - self.tm[i]) / .15)
                    pop = 1 + .3 * math.exp(-(q - self.tm[i]) / .12)
                    tx = f"{self.tm[i]:.1f} s" if self.tm[i] >= 1 else f"{self.tm[i]:.2f} s"
                    put(img, txt(tx, 48, E.YELLOW), x, y1 - 138, a, pop)
                    put(img, txt(f"#{k}", 58), x, y1 - 200, a, pop)
                elif t > self.stop:
                    v = self.tm[i]
                    tx = f"{v:.0f} s" if v < 120 else f"{v / 60:.0f} min" if v < 7200 else f"{v / 3600:.0f} h"
                    put(img, txt(tx, 48, (255, 140, 120)), x, y - 138, E.clamp((t - self.stop) / .3))
        if t < self.t0:
            card(img, T["card"], 260)
        elif t < self.go:
            card(img, T["disttxt"], 250, 100)
            put(img, txt("REAL TIME", 56, E.YELLOW), 540, 345)
        else:
            put(img, txt(f"{q:.1f} s", 140), 540, 250)
        return img


class Beat(Base):
    GAIN = .10

    def build(self):
        self.seq(extra=1.15)
        ev = [(0, "boom")]
        for i, a in enumerate(self.at):
            p, k = 60 / self.it[i][2], 0
            e = self.at[i + 1] - self.move if i + 1 < len(self.at) else self.DUR - .4
            while a + k * p < e and k < 200:
                ev.append((a + k * p, "thump" if self.it[i][2] < 400 else "tick"))
                k += 1
        self.EVENTS = ev

    def draw(self, t):
        img, i = ST.bg(self.T.get("bg", "warm"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        bpm = self.it[i][2] if i >= 0 else 72
        a = self.at[i] if i >= 0 else 0
        ph = ((t - a) * bpm / 60) % 1 if t >= a else .99
        blit(img, ST.emoji("❤️"), 540, 1250, 250 * (1 + .22 * math.exp(-ph * 6)))
        pts = []
        for x in range(0, 1081, 6):                      # ECG trace
            tt = (t - a) - (1080 - x) / 420
            q = (tt * bpm / 60) % 1 if tt > 0 or i < 0 else .6
            w = min(1.0, 60 / bpm)
            pts.append((x, 1000 - 150 * math.exp(-((q - .10) / (.028 / w)) ** 2) + 50 * math.exp(-((q - .16) / (.03 / w)) ** 2) - 24 * math.exp(-((q - .4) / (.07 / w)) ** 2)))
        d.line(pts, fill=(120, 255, 170, 60), width=20, joint="curve")
        d.line(pts, fill=(150, 255, 190, 255), width=7, joint="curve")
        if i < 0:
            sp = ic(self.it[-1][1])
            blit(img, sp, 540, 650, fitw(sp, 380))
            card(img, self.T["card"])
            return img
        n, icon, b, _ = self.it[i]
        head(img, t, a - .1, self.until(i), n, f"{b:,} beats a minute")
        k = E.clamp((t - a + .3) / .3)
        sp = ic(icon)
        blit(img, sp, 540, 660, fitw(sp, 380) * (.7 + .3 * E.out_back(k)) * (1 + .03 * math.exp(-ph * 6)), alpha=k)
        return img


class Count(Base):
    """Rows arrive when they are named; the numbers run from the first frame."""
    CY = 1465

    def build(self):
        self.live({})
        n = len(self.it)
        self.row = [self.V.at[str(i)] - .05 for i in range(n)]
        self.DUR = round(self.end + .3, 2)
        self.EVENTS = [(0, "boom")] + [(x, "pop") for x in self.row] + [(self.row[-1] + .05, "boom")]

    def draw(self, t):
        img, n = ST.bg(self.T.get("bg", "night"), t), len(self.it)
        d = ImageDraw.Draw(img, "RGBA")
        card(img, self.T["card"], 260, 112)
        h = min(195, 960 // n)
        now = self.said(t)
        if t < self.row[0] + .1:                          # opening: one big live number
            lab, icon, r = self.it[self.T.get("hero", 0)]
            q = E.clamp((self.row[0] + .1 - t) / .15)
            sp = ic(icon)
            blit(img, sp, 540, 800, fitw(sp, 430) * (1 + .07 * abs(math.sin(t * 7))), alpha=q)
            put(img, txt(f"{r * t:,.0f}", 190, E.YELLOW), 540, 1140, q)
            put(img, txt(lab, 54), 540, 1265, q)
        for i, (lab, icon, r) in enumerate(self.it):
            k = E.out_back((t - self.row[i]) / .35) if t > self.row[i] else 0
            if k <= 0:
                continue
            y, v = 420 + h * i + h / 2, r * t
            x = 540 + (1 - min(1, k)) * 500
            on = i == now
            d.rounded_rectangle([x - 490, y - h / 2 + 7, x + 490, y + h / 2 - 7], 34, fill=(0, 0, 0, 150 if on else 100), outline=PAL[i % 8] + (255 if on else 110,), width=7 if on else 4)
            sp = ic(icon)
            blit(img, sp, x - 385, y, fitw(sp, h * .66) * (1 + .08 * math.exp(-((v % 1) if r < 8 else (t * 4) % 1) * 5)))
            tx = f"{v:,.0f}" if r > 3 else f"{math.floor(v):,}"
            sv = txt(tx, 88 if len(tx) < 11 else 70, PAL[i % 8])
            put(img, sv, x - 290 + sv.width / 2, y - 26)
            sl = txt(lab, 42, E.WHITE, False)
            put(img, sl, x - 290 + sl.width / 2, y + 50)
        return img


class Dots(Base):
    MOVE = .95

    def build(self):
        self.seq()
        self.N = [s[1] for s in self.it]
        self.cap = 60000
        k = np.arange(int(min(self.cap, max(self.N))) + 1, dtype=np.float32)
        self.r, self.a, self.k = np.sqrt(k + .5), k * 2.399963, k
        self.sh = .72 + .28 * np.random.default_rng(1).random((len(k), 1))

    def count(self, t):
        if t < self.t0:
            return self.N[-1]
        i = self.idx(t)
        p, n = (self.N[i - 1] if i else 1), self.N[i]
        k = E.smooth((t - self.at[i] + self.move) / self.move)
        return math.exp(math.log(p) * (1 - k) + math.log(n) * k)

    def draw(self, t):
        img, n = ST.bg(self.T.get("bg", "night"), t), self.count(t)
        f = max(1.0, n / self.cap)
        m = max(1, n / f)
        cy, R = 900, 430
        sc = R / (math.sqrt(m) + (.78 if m < 400 else 0)) * (1 + .012 * math.sin(t * 1.5))
        N = int(m)
        col_ = np.array(PAL, np.float32)[np.minimum(np.searchsorted(self.N, self.k[:N] * f, "right"), len(self.N) - 1) % 8] * self.sh[:N]
        a = np.asarray(img).astype(np.float32).copy()
        ang = self.a[:N] + t * .12
        x, y = 540 + self.r[:N] * sc * np.cos(ang) * .97, cy + self.r[:N] * sc * np.sin(ang) * .97
        rad = max(.7, sc * .78)
        if rad > 7:
            d = ImageDraw.Draw(img, "RGBA")
            rad = min(rad, 230)
            c = min(1, m - 1) if m < 400 else 1
            x, y = 540 + (x - 540) * c, cy + (y - cy) * c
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
            card(img, self.T["card"], 280)
            return img
        i = self.idx(t)
        s = self.it[i]
        head(img, t, self.at[i] - .5, self.until(i), s[0], s[2], PAL[i % 8])
        put(img, txt(f"1 dot = 1 {self.T['one']}" if f < 1.5 else f"1 dot = {float(f'{f:.2g}'):,.0f} {self.T['many']}", 42, E.SOFT, False), 540, 1375)
        return img


class Gauge(Base):
    CY = 1460

    def build(self):
        self.seq()

    pos = ST.Gauge.pos

    def draw(self, t):
        T, img, i = self.T, ST.bg(self.T.get("bg", "steel"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        cx, cy, R = 540, 1330, 430
        P = [self.pos(s[2]) for s in self.it]
        if i < 0:
            p = .5 + .5 * math.sin(t * 4 - 1.5)
        else:
            k = E.clamp((t - self.at[i] + self.move) / self.move)
            p0 = P[i - 1] if i else 0
            p = p0 + (P[i] - p0) * E.out_back(k, 1.1) + .004 * math.sin(t * 23)
        for j in range(60):
            f = j / 60
            c = E.ramp(np.array([f]), [(0, (70, 200, 160)), (.45, (250, 214, 70)), (.75, (250, 130, 50)), (1, (226, 40, 60))])[0]
            d.arc([cx - R, cy - R, cx + R, cy + R], 180 + f * 180, 180 + (f + 1 / 60) * 180 - .6, fill=tuple(int(v) for v in c) + (255 if f <= p + .01 else 60,), width=74)
        for v, l in T.get("ticks", []):
            a = math.pi * (1 + self.pos(v))
            d.line([cx + (R - 80) * math.cos(a), cy + (R - 80) * math.sin(a), cx + (R - 104) * math.cos(a), cy + (R - 104) * math.sin(a)], fill=(255, 255, 255, 200), width=6)
            put(img, txt(l, 34, E.WHITE, False), cx + (R - 146) * math.cos(a), cy + (R - 146) * math.sin(a))
        d = ImageDraw.Draw(img, "RGBA")
        a = math.pi * (1 + p)
        nx, ny = math.cos(a), math.sin(a)
        d.polygon([(cx + (R - 24) * nx, cy + (R - 24) * ny), (cx - 20 * ny, cy + 20 * nx), (cx + 20 * ny, cy - 20 * nx)], fill=(255, 255, 255, 255))
        d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=(255, 255, 255, 255))
        d.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=(30, 34, 46, 255))
        if i < 0:
            sp = ic(self.it[T.get("first", -1)][1])
            blit(img, sp, 540, 650, fitw(sp, 370) * (1 + .02 * math.sin(t * 9)))
            card(img, T["card"], 280)
            return img
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - .35, e, s[0], s[3])
        k = E.clamp((t - self.at[i] + .35) / .3) * E.clamp((e - t) / .12)
        sp = ic(s[1])
        blit(img, sp, 540, 645 + 8 * math.sin(t * 2.4), fitw(sp, 370) * (.75 + .25 * E.out_back(k)), alpha=k)
        return img


class Trip(Base):
    MOVE, CY = .45, 1465

    def build(self):
        self.seq(low=1.4)

    def draw(self, t):
        T, img, i = self.T, ST.bg(self.T.get("bg", "space"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        xa, ya, yb = 310, 1270, 660
        for k in range(14):
            y = ya - 110 - k * (ya - yb - 220) / 13
            d.ellipse([xa - 5, y - 5, xa + 5, y + 5], fill=(255, 255, 255, 110))
        for icn, y, nm in ((T["a"], ya, T["an"]), (T["b"], yb, T["bn"])):
            sp = ic(icn)
            blit(img, sp, xa, y, fitw(sp, 190))
            put(img, txt(nm, 40), xa, y + (124 if y == ya else -124))
        run = [min(1.5, h * .75) for h in self.hold]
        n = len(self.it)
        gap = min(132, 700 / n)
        for j in range(n):                                # leaderboard
            if i >= 0 and t > self.at[j] + run[j]:
                q = E.clamp((t - self.at[j] - run[j]) / .25)
                y = 600 + j * gap
                on = j == i
                d.rounded_rectangle([525, y - gap * .43, 1050, y + gap * .43], 24, fill=(0, 0, 0, int((170 if on else 110) * q)), outline=PAL[j % 8] + (int((255 if on else 130) * q),), width=6 if on else 3)
                sp = ic(self.it[j][1])
                blit(img, sp, 590, y, fitw(sp, 82), alpha=q)
                sv = txt(self.it[j][2], E.fit(self.it[j][2], 48, 375), PAL[j % 8])
                put(img, sv, 616 + sv.width / 2, y, q)
        if i < 0:
            sp = ic(self.it[T.get("first", -1)][1])
            blit(img, sp, xa, ya - 100 - (ya - yb - 200) * ((t * .6) % 1), fitw(sp, 150))
            card(img, T["card"], 270)
            return img
        s, a = self.it[i], self.at[i]
        k = E.smooth((t - a) / run[i])
        y = ya - 110 - (ya - yb - 220) * k
        d.line([xa, ya - 110, xa, y + 40], fill=PAL[i % 8] + (220,), width=14)
        sp = ic(s[1])
        blit(img, sp, xa + 8 * math.sin(t * 9), y, fitw(sp, 160))
        e = self.until(i)
        E.pop_text(img, s[0], 96 if len(s[0]) < 14 else 70, 540, 225, t, a - .3, e)
        if t >= a:
            v = s[4] * k
            tx = s[2] if k > .995 else (f"{v:,.0f} {s[5]}" if s[4] >= 10 else f"{v:.1f} {s[5]}")
            put(img, txt(tx, 92, E.YELLOW), 540, 345, 1, 1 + .15 * math.exp(-max(0, t - a - run[i]) / .12) * (k > .995))
        return img


class Clock(Base):
    CY = 1460

    def build(self):
        self.seq()

    def draw(self, t):
        T, img, i = self.T, ST.bg(self.T.get("bg", "space"), t), self.idx(t)
        d, cx, cy, R = ImageDraw.Draw(img, "RGBA"), 540, 890, 355
        F = [s[2] for s in self.it]
        if i < 0:
            f = .999 * min(1, t / self.t0) ** 1.5
        else:
            p0 = F[i - 1] if i else 0
            f = p0 + (F[i] - p0) * E.smooth((t - self.at[i] + self.move) / self.move)
        box = [cx - R, cy - R, cx + R, cy + R]
        d.ellipse(box, outline=(255, 255, 255, 46), width=40)
        for j in range(len(F)):
            a0, a1 = F[j], F[j + 1] if j + 1 < len(F) else 1
            if f > a0:
                d.arc(box, a0 * 360 - 90, max(a0, min(f, a1)) * 360 - 90 + .3, fill=PAL[j % 8] + (255,), width=40)
        for h in range(24):
            a = h / 24 * 6.2832 - 1.5708
            q = 38 if h % 6 == 0 else 26
            d.line([cx + (R + 14) * math.cos(a), cy + (R + 14) * math.sin(a), cx + (R + q) * math.cos(a), cy + (R + q) * math.sin(a)], fill=(255, 255, 255, 190 if h % 6 == 0 else 90), width=5)
        for k, l in enumerate(T["marks"]):
            a = k / 4 * 6.2832 - 1.5708
            sp = txt(l, 34, E.SOFT, False)
            put(img, sp, min(E.W - sp.width / 2 + 24, max(sp.width / 2 - 24, cx + (R + 100) * math.cos(a))), cy + (R + 64) * math.sin(a))
        a = f * 6.2832 - 1.5708
        d = ImageDraw.Draw(img, "RGBA")
        hx, hy = cx + (R - 20) * math.cos(a), cy + (R - 20) * math.sin(a)
        d.line([cx + 215 * math.cos(a), cy + 215 * math.sin(a), hx, hy], fill=(255, 255, 255, 235), width=9)
        d.ellipse([hx - 26, hy - 26, hx + 26, hy + 26], fill=(255, 255, 255, 255))
        if i < 0:
            sp = ic(self.it[T.get("first", 0)][5])
            blit(img, sp, cx, cy, fitw(sp, 310))
            card(img, T["card"], 260)
            return img
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - .25, e, s[0], s[3], PAL[i % 8], 200)
        k = E.clamp((t - self.at[i] + .25) / .3) * E.clamp((e - t) / .12)
        sp = ic(s[5])
        blit(img, sp, cx, cy + 6 * math.sin(t * 2), fitw(sp, 330) * (.75 + .25 * E.out_back(k)), alpha=k)
        E.pop_text(img, s[4], 48, 540, 1374, t, self.at[i] + .2, e, E.YELLOW, False)
        return img


class Columns(Base):
    """All columns grow together; each one stops exactly when it is named."""
    CY = 1480

    def build(self):
        V, n = self.V, len(self.it)
        self.m = max(s[2] for s in self.it)
        self.p = [(s[2] / self.m) ** .72 for s in self.it]
        t, self.st = self.t0, []
        for i in range(n):
            e = V.put(str(i), t + (.12 if i else .02))
            self.st.append(V.at[str(i)] + (.25 if i else .4))
            t = e
        if self.has("loop"):
            t = V.put("loop", t + .1)
        self.DUR = round(t + .3, 2)
        self.EVENTS = [(0, "boom"), (self.t0, "whoosh")] + [(x, "pop") for x in self.st[:-1]] + [(self.st[-1], "riser"), (self.st[-1] + .05, "boom")]

    def draw(self, t):
        T, img, n = self.T, ST.bg(self.T.get("bg", "night"), t), len(self.it)
        d, y0, H_, LW = ImageDraw.Draw(img, "RGBA"), 1275, 640, 1040 / n
        k = float(np.interp(t, [self.t0] + self.st, [0] + self.p)) if t >= self.t0 else .3 + .7 * E.smooth(t / max(.8, self.t0 - .3))
        lvl = self.m * k ** (1 / .72)
        d.rectangle([0, y0, E.W, E.H], fill=(0, 0, 0, 90))
        i0 = max([-1] + [i for i in range(n) if t >= self.st[i]])
        for i, (nm, icon, v, tx) in enumerate(self.it):
            x, h = 20 + LW * (i + .5), H_ * min(v, lvl) / self.m
            w, c = LW * .37, PAL[i % 8]
            d.rounded_rectangle([x - w, y0 - h - 10, x + w, y0 + 8], 14, fill=c + (255,))
            d.rectangle([x + w * .3, y0 - h, x + w, y0], fill=tuple(int(q * .76) for q in c) + (255,))
            sp = ic(icon)
            z = min(140, LW * .84)
            moving = lvl < v and t >= self.t0
            hop = 22 * abs(math.sin((t - self.st[i]) * 6)) * math.exp(-(t - self.st[i]) * 3) if t >= self.st[i] else 0
            blit(img, sp, x, y0 - h - 18 - z * .5 + (4 * math.sin(t * 20 + i) if moving else -hop), fitw(sp, z) * (1 + (.09 * math.sin((t - self.st[i]) * 4.2) if i == i0 else 0)))
            ST.label(img, nm, x, y0 + 26, LW, 40)
            if t >= self.st[i]:
                q = (t - self.st[i])
                put(img, txt(tx, E.fit(tx, 50, LW * .98, lo=.4), E.YELLOW), x, y0 - h - z - 54, E.clamp(q / .15), .7 + .3 * E.out_back(q / .3))
        if t < self.t0:
            card(img, T["card"], 270)
        elif i0 >= 0:
            nm = self.it[i0][0].replace("- ", "")
            head(img, t, self.st[i0] - .02, self.st[i0 + 1] if i0 + 1 < n else self.DUR + 1, nm, self.it[i0][3] + T.get("unit", ""), y=215)
        return img


class Orbits(Base):
    CY = 1480

    def build(self):
        self.live({})
        self.DUR = round(max(self.end + .3, self.T.get("dur", 0)), 2)
        f = self.it[0][2] / self.T["per"]
        self.EVENTS = [(0, "boom"), (self.t0, "whoosh")] + [((k + 1) * f, "tick") for k in range(int(self.DUR / f)) if f > .25] + [(a, "pop") for n, a in self.V.at.items() if n.isdigit()] + [(self.V.at["loop"], "boom")]

    def draw(self, t):
        T, img, n = self.T, ST.bg("space", t), len(self.it)
        d, cx, cy = ImageDraw.Draw(img, "RGBA"), 540, 745
        sp = ic(T["center"])
        blit(img, sp, cx, cy, fitw(sp, 130))
        now, pos = self.said(t), []
        for i, s in enumerate(self.it):
            r = 100 + (i + 1) * (330 / n)
            on = i == now
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(PAL[i % 8] if on else (255, 255, 255)) + (200 if on else 60,), width=6 if on else 3)
            a = -1.5708 + t * T["per"] / s[2] * 6.2832
            for k in range(26):
                b = a - k * .022 * min(1.5, 3 * T["per"] / s[2] + .5)
                q = 13 * (1 - k / 26)
                d.ellipse([cx + r * math.cos(b) - q, cy + r * math.sin(b) - q, cx + r * math.cos(b) + q, cy + r * math.sin(b) + q], fill=PAL[i % 8] + (int(130 * (1 - k / 26)),))
            pos.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        for i, s in enumerate(self.it):
            sp = ic(s[1])
            blit(img, sp, *pos[i], fitw(sp, 92 if i == now else 72))
        if t < self.t0:
            card(img, T["card"], 230, 112)
            return img
        put(img, txt(f"{t * T['per']:,.{0 if T['per'] > 3 else 1}f} {T['pu']}", 110), 540, 215)
        for i, s in enumerate(self.it):
            x, y = 290 + 500 * (i % 2), 1262 + (i // 2) * (62 if n > 6 else 76)
            if n > 6:                                    # small planets: rows of four, clear of the captions
                x, y = (150 if i < 4 else 280) + 260 * (i % 4), 1268 + 78 * (i // 4)
            elif n % 2 and i == n - 1:
                x = 540
            lap = t * T["per"] / s[2]
            sz = (52 if n < 7 else 44) if i == now else 42 if n < 7 else 38
            tx = f"{s[0]}  {math.floor(lap)}" if lap >= 1 else f"{s[0]}  {lap:.2f}"
            put(img, txt(tx, E.fit(tx, sz, 480 if n < 7 else 235), PAL[i % 8]), x, y)
        put(img, txt("LAPS", 36, E.SOFT, False), 540, 1212 if n > 6 else 1208)
        return img


class Spin(Base):
    CY = 1465

    def build(self):
        self.live({})
        self.DUR = round(self.end + .3, 2)
        self.EVENTS = [(0, "boom"), (self.t0, "whoosh")] + [(a, "pop") for n, a in self.V.at.items() if n.isdigit()] + [(self.V.at["loop"], "boom")]

    def draw(self, t):
        a, n, now = np.asarray(ST.bg("space", t)).astype(np.float32).copy(), len(self.it), self.said(t)
        rows = (n + 1) // 2
        gh, P = 1040 / rows, []
        for i, s in enumerate(self.it):
            x, y = 290 + 500 * (i % 2), 345 + gh * (i // 2) + gh * .40
            r = 88 if i == now else 74
            if i == now:
                E.glow(a, x, y, 190, PAL[i % 8], .55)
            c, al = E.planet(s[1], r, .3 - t * self.T["per"] / s[2], tilt=.15)
            E.comp(a, c, al, x, y)
            P.append((x, y))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        for i, s in enumerate(self.it):
            put(img, txt(s[0], 42), P[i][0], P[i][1] + 108)
            if t > self.V.at.get(str(i), self.t0):
                put(img, txt(s[3], 38, E.YELLOW, False), P[i][0], P[i][1] + 150)
        if t < self.t0:
            card(img, self.T["card"], 225, 112)
        else:
            put(img, txt(self.T["speed"], 70), 540, 215)
            put(img, txt("REAL RELATIVE SPEED", 42, E.YELLOW, False), 540, 292)
        return img


class Fall(Base):
    """Marks: go, f0..fn, stop. Real time."""
    CY = 1460
    live = Race.live

    def build(self):
        T, V = self.T, self.V
        self.H0 = T["drop"]
        self.go = V.put("ready", self.t0) + .10
        self.tm = [math.sqrt(2 * self.H0 / s[2]) for s in self.it]
        self.stop = self.go + max(self.tm)
        self.live({"go": self.go, "stop": self.stop} | {f"f{i}": self.go + x for i, x in enumerate(self.tm)})
        self.DUR = round(max(self.end, self.stop + .6) + .3, 2)
        self.EVENTS = [(0, "boom"), (self.go, "whoosh")] + [(self.go + x, "thump") for x in self.tm] + [(self.stop, "boom")]

    def draw(self, t):
        T, img, n = self.T, ST.bg(self.T.get("bg", "night"), t), len(self.it)
        d, LW, y0, y1 = ImageDraw.Draw(img, "RGBA"), 1080 / n, 500, 1150
        q = t * 1.1 if t < self.t0 else max(0, min(t, self.stop) - self.go)
        for i, s in enumerate(self.it):
            x = LW * (i + .5)
            d.rectangle([i * LW + 4, y0 - 60, (i + 1) * LW - 4, y1], fill=PAL[i % 8] + (34,))
            blit(img, ic(s[1]), x, y1 + LW * .45, LW * .78)
            y = y0 + (y1 - y0 - 62) * min(1.0, .5 * s[2] * q * q / self.H0)
            sp = ic(T.get("thing", "📱"))
            blit(img, sp, x, y, fitw(sp, 130))
            put(img, txt(s[0], E.fit(s[0], 38 if n < 6 else 30, int(LW - 14))), x, y1 + LW * .95)
            u = t - self.go - self.tm[i]                 # time since the landing (the clock itself stops at the last one)
            if u >= 0:
                put(img, txt(f"{self.tm[i]:.1f} s", 60, E.YELLOW), x, 820, E.clamp(u / .15), 1 + .3 * math.exp(-u / .12))
        if t < self.t0:
            card(img, T["card"], 270)
        elif t < self.go:
            card(img, T["droptxt"], 260, 96)
        else:
            put(img, txt(f"{q:.1f} s", 140), 540, 260)
        return img


class Tone(Base):
    """Every line is followed by its tone."""
    GAIN, LEN = .07, 1.9

    def build(self):
        self.seq(extra=self.LEN + .2)
        self.on = [(self.V.end(str(i)) + .12, self.V.end(str(i)) + .12 + self.LEN) for i in range(len(self.it))]
        self.EVENTS, self.EXTRA = [(0, "boom")], self.sound

    def sound(self, out, sr):
        self.V.extra(out, sr)
        for (a, _), s in zip(self.on, self.it):
            q = np.arange(int(self.LEN * sr)) / sr
            p = int(a * sr)
            w = np.sin(2 * np.pi * s[2] * q) * np.clip(q / .08, 0, 1) * np.clip((self.LEN - q) / .12, 0, 1) * (.30 if s[2] < 400 else .16 if s[2] < 6000 else .12)
            w = w[:max(0, len(out) - p)]
            out[p:p + len(w)] += w

    def draw(self, t):
        T, img, i = self.T, ST.bg(self.T.get("bg", "pink"), t), self.idx(t)
        d = ImageDraw.Draw(img, "RGBA")
        f = self.it[max(i, 0)][2]
        cyc = 1.2 * (math.log2(f / 20) + 1) ** 1.35
        on = .6 if i < 0 else E.clamp((t - self.on[i][0]) / .12) * E.clamp((self.on[i][1] - t) / .12)
        for w, al in ((34, 60), (12, 255)):
            pts = [(x, 1070 + 190 * (.05 + .95 * on) * math.sin(x / 1080 * cyc * 6.2832 - t * 9) * math.sin(math.pi * x / 1080)) for x in range(0, 1081, 3)]
            d.line(pts, fill=(120, 230, 255, al), width=w, joint="curve")
        if i < 0:
            sp = ic(T.get("start", "👂"))
            blit(img, sp, 540, 690, fitw(sp, 330))
            card(img, T["card"], 290)
            return img
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - .4, e, s[0], s[3])
        sp = ic(s[1])
        blit(img, sp, 540, 660, fitw(sp, 330) * (1 + .05 * on * math.sin(t * 40)), alpha=E.clamp((t - self.at[i] + .4) / .2))
        if on > .3:
            put(img, txt("LISTEN", 64, E.YELLOW), 540, 1330, on, 1 + .05 * math.sin(t * 12))
        return img


class Nest(Base):
    MOVE = .9

    def build(self):
        self.seq()
        self.SC = [(s[5] if len(s) > 5 else 680) / s[2] for s in self.it]

    def draw(self, t):
        T, img, i = self.T, ST._bg(self.T.get("bg", "space")).copy(), self.idx(t)
        n0 = T.get("first", 0)
        if i < 0:
            S = self.SC[n0] * (1.05 - .03 * t)
        else:
            a = self.at[i]
            s0 = self.SC[i - 1] * .97 if i else self.SC[n0] * .96
            k = E.smooth((t - a + self.move) / self.move)
            S = math.exp(math.log(s0) * (1 - k) + math.log(self.SC[i]) * k) * (1 - .03 * E.clamp((t - a) / self.hold[i]))
        K.zoom_stars(img, -math.log(S) * .6, t, 900)
        for s, sc in reversed(list(zip(self.it, self.SC))):
            w = s[2] * S
            if 3 < w < 9000:
                blit(img, ic(s[1]), 540, 900, w, alpha=E.clamp((w - 3) / 12) * E.clamp((s[2] * sc * 6 - w) / (s[2] * sc * 3)))
        d = ImageDraw.Draw(img, "RGBA")
        if i < 0:
            card(img, T["card"])
            return img
        if i and t > self.at[i]:
            w = self.it[i - 1][2] * S
            if w < 120:
                r = max(24, w / 2 + 16) + 3 * math.sin(t * 6)
                q = E.clamp((t - self.at[i]) / .3)
                d.ellipse([540 - r, 900 - r, 540 + r, 900 + r], outline=(255, 214, 64, int(230 * q)), width=5)
                put(img, txt(self.it[i - 1][0], 36, E.YELLOW, False), 540, 900 + r + 28, q)
        s, e = self.it[i], self.until(i)
        head(img, t, self.at[i] - .3, e, s[0], s[3])
        return img


STYLES = dict(zoom=Zoom, journey=Journey, race=Race, beat=Beat, count=Count, dots=Dots, gauge=Gauge, trip=Trip, clock=Clock, columns=Columns, orbits=Orbits, spin=Spin, fall=Fall, tone=Tone, nest=Nest)
