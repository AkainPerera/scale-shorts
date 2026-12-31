"""beasts.py - animals drawn from splines at true proportions: dinosaurs that can walk, sharks, whales, an ostrich and a runner.
Every animal faces right. Coordinates are metres (x to the right, y up from the ground or from the body line)."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import engine as E
import kit as K


def crv(pts, n=16):
    """Open Catmull-Rom curve through pts (any number of columns)."""
    p = np.array(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.vstack(out + [p[-2:-1]])


def tube(pts, n=16):
    """(x, y, radius) spine to outline points."""
    c = crv(pts, n)
    g = np.gradient(c[:, :2], axis=0)
    g /= np.hypot(*g.T)[:, None] + 1e-9
    r = np.maximum(c[:, 2], .004)[:, None]
    nrm = np.stack([-g[:, 1], g[:, 0]], 1)
    a, b = c[:, :2] + nrm * r, c[:, :2] - nrm * r
    e, q = c[-1, :2], math.atan2(g[-1, 1], g[-1, 0])
    cap = [e + r[-1] * np.array([math.cos(q + v), math.sin(q + v)]) for v in np.linspace(math.pi / 2, -math.pi / 2, 9)]
    e0, q0 = c[0, :2], math.atan2(g[0, 1], g[0, 0]) + math.pi
    cap0 = [e0 + r[0] * np.array([math.cos(q0 + v), math.sin(q0 + v)]) for v in np.linspace(math.pi / 2, -math.pi / 2, 9)]
    return [tuple(v) for v in a] + [tuple(v) for v in cap] + [tuple(v) for v in b[::-1]] + [tuple(v) for v in cap0]


class Art:
    """Canvas in metres; layers are shaded separately so near legs stand out from the body."""
    def __init__(self, x0, x1, y0, y1, px=1500):
        self.S = 2 * px / (x1 - x0)
        self.x0, self.y1 = x0, y1
        self.w, self.h = int((x1 - x0) * self.S), int((y1 - y0) * self.S)
        self.im = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        self.wm = x1 - x0

    def p(self, pts):
        return [((x - self.x0) * self.S, (self.y1 - y) * self.S) for x, y in pts]

    def layer(self, polys, light=1.0, belly=None, spots=None, soft=.10):
        """polys: [(points, colour)]. The first one gets the pattern. Light from above, dark below."""
        L = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        d = ImageDraw.Draw(L)
        for pts, c in polys:
            d.polygon(self.p(pts), fill=tuple(c) + (255,))
        if belly:                                 # paler underside, kept inside the outline
            m = Image.new("L", L.size, 0)
            ImageDraw.Draw(m).polygon(self.p(belly[0]), fill=255)
            m = m.filter(ImageFilter.GaussianBlur(self.S * belly[2]))
            al = L.getchannel("A")
            L.paste(Image.new("RGBA", L.size, tuple(belly[1]) + (255,)), (0, 0), m)
            L.putalpha(al)
        if spots:
            al = L.getchannel("A")
            d = ImageDraw.Draw(L)
            for pts, c in spots:
                d.polygon(self.p(pts), fill=tuple(c) + (255,))
            L.putalpha(al)
        small = L.getchannel("A").resize((self.w // 4, self.h // 4), Image.BILINEAR)
        r = max(2, self.S * soft / 4)
        a = np.asarray(small.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255
        gy = np.gradient(a, axis=0) * r * 2.2      # >0 at the top edge
        gx = np.gradient(a, axis=1) * r * 2.2
        sh = np.clip(1.0 + .42 * gy - .16 * gx, .52, 1.42) * light
        n = E.fbm(self.h // 4, self.w // 4, 12, 5, 9, 1)
        sh = sh * (.86 + .28 * n)
        sh = np.asarray(Image.fromarray(sh.astype(np.float32)).resize((self.w, self.h), Image.BILINEAR))
        q = np.asarray(L, np.float32).copy()
        q[..., :3] = np.clip(q[..., :3] * sh[..., None], 0, 255)
        self.im.alpha_composite(Image.fromarray(q.astype(np.uint8), "RGBA"))

    def dots(self, items):
        d = ImageDraw.Draw(self.im)
        for x, y, r, c in items:
            X, Y = self.p([(x, y)])[0]
            d.ellipse([X - r * self.S, Y - r * self.S, X + r * self.S, Y + r * self.S], fill=tuple(c) + (255,))

    def lines(self, L, w, c, a=255):
        o = Image.new("RGBA", self.im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(o)
        for pts in L:
            d.line(self.p(pts), fill=tuple(c) + (a,), width=max(2, int(w * self.S)), joint="curve")
        al = self.im.getchannel("A")
        self.im.alpha_composite(o)
        self.im.putalpha(al)

    def done(self):
        im = self.im.resize((self.w // 2, self.h // 2), Image.LANCZOS)
        return K.Sprite(im)


def dk(c, k):
    return tuple(int(v * k) for v in c)


def leg(hip, L, R, ang, foot, c):
    """Bones from the hip: lengths L, radii R (one more than L), absolute angles in degrees (270 = straight down). foot = toe length."""
    x, y = hip
    P = [(x, y, R[0])]
    for l, r, a in zip(L, R[1:], ang):
        x, y = x + l * math.cos(math.radians(a)), y + l * math.sin(math.radians(a))
        P.append((x, y, r))
    out = [(tube(P, 10), c)]
    if foot:
        a = min(0.0, math.radians(ang[-1] - 270) * .5)
        t = (x + foot * math.cos(a), y - R[-1] * .4 + foot * math.sin(a))
        out.append((tube([(x - foot * .15, y, R[-1] * .9), (x + foot * .4, y - R[-1] * .1, R[-1] * .9), (t[0], t[1], R[-1] * .4)], 8), c))
    return out


def stride(ph, base, swing, lift):
    """Joint angles of a two-legged runner; ph 0..1."""
    s, u = math.sin(2 * math.pi * ph), max(0, math.cos(2 * math.pi * ph))
    return [base[0] + swing * s, base[1] + swing * .55 * s - lift * u, base[2] + swing * .8 * s - lift * .35 * u]


def theropod(kind, ph):
    """ph None = standing."""
    P = dict(
        trex=dict(w=12.3, h=5.6, c=(112, 124, 66), b=(206, 190, 138), body=[(0, 4.15, .03), (1.6, 3.9, .16), (3.4, 3.6, .42), (5.0, 3.5, .84), (6.6, 3.45, 1.10), (8.0, 3.75, .98), (9.0, 4.25, .66), (9.8, 4.75, .52)],
                  hip=(5.35, 3.25), L=(1.35, 1.35, .95), R=(.78, .42, .21, .16), foot=.85, arm=((8.35, 3.15), .45, .11)),
        spino=dict(w=14, h=6.2, c=(150, 104, 66), b=(222, 196, 148), body=[(0, 3.3, .05), (1.8, 3.0, .24), (3.8, 2.75, .46), (5.6, 2.75, .80), (7.4, 2.8, 1.0), (9.0, 3.1, .84), (10.2, 3.75, .50), (11.2, 4.2, .40)],
                   hip=(5.9, 2.6), L=(1.0, 1.05, .72), R=(.62, .36, .19, .15), foot=.75, arm=((9.2, 2.6), 1.1, .19)),
        raptor=dict(w=2.0, h=.85, c=(58, 112, 128), b=(232, 214, 178), body=[(0, .60, .012), (.35, .57, .022), (.75, .52, .045), (1.0, .49, .10), (1.25, .50, .125), (1.45, .56, .10), (1.58, .68, .052), (1.66, .77, .045)],
                    hip=(1.02, .46), L=(.17, .20, .15), R=(.09, .045, .02, .014), foot=.10, arm=((1.42, .50), .22, .03)))[kind]
    A = Art(-.02 * P["w"], P["w"] * 1.02, -.02 * P["h"], P["h"] * 1.04, 1300)
    c, w = P["c"], P["w"]
    stand = [292, 232, 268]
    f = stand if ph is None else stride(ph, stand, 34, 46)
    g = [276, 226, 262] if ph is None else stride(ph + .5, stand, 34, 46)
    A.layer(leg(P["hip"], P["L"], P["R"], g, P["foot"], dk(c, .62)), soft=.02 * w)
    k = P["R"][0]
    if kind == "spino":                           # the sail
        top = crv([(4.6, 3.3), (5.2, 4.6), (6.4, 5.7), (7.7, 5.95), (8.8, 5.2), (9.6, 3.9)])
        A.layer([([tuple(v) for v in top] + [(9.4, 3.2), (4.8, 3.0)], (178, 74, 50))], soft=.02 * w)
        A.lines([[(4.9 + i * .42, 3.2), (4.9 + i * .42 + .1, 3.2 + 2.7 * math.sin(math.pi * (i + .8) / 12))] for i in range(12)], .045, (90, 34, 24), 150)
    b = P["body"]
    out = [(tube(b), c)]
    bx, by, br = b[-1]
    if kind == "trex":
        head = [(9.25, 4.9), (9.45, 5.45), (10.1, 5.62), (10.6, 5.58), (11.2, 5.42), (11.95, 5.28), (12.28, 5.02), (12.24, 4.78), (11.7, 4.72), (10.9, 4.70), (10.2, 4.55), (9.6, 4.35)]
        jaw = [(9.7, 4.75), (10.4, 4.62), (11.2, 4.36), (11.85, 4.34), (11.95, 4.20), (11.6, 4.05), (10.8, 4.02), (10.0, 4.12), (9.5, 4.3)]
        tee = [[(10.55 + i * .2, 4.74), (10.71 + i * .2, 4.74), (10.63 + i * .2, 4.50 + .04 * (i % 3))] for i in range(8)] + [[(10.75 + i * .2, 4.42), (10.88 + i * .2, 4.40), (10.82 + i * .2, 4.58)] for i in range(5)]
        A.layer([([(10.2, 4.75), (11.9, 4.8), (11.8, 4.3), (10.2, 4.4)], (120, 40, 44))])
        eye = (10.35, 5.28, .11)
    elif kind == "spino":
        head = [(10.7, 4.25), (10.9, 4.72), (11.4, 4.86), (11.9, 4.66), (12.7, 4.42), (13.6, 4.30), (13.98, 4.14), (13.9, 3.96), (13.2, 3.98), (12.3, 4.02), (11.4, 3.95), (10.9, 3.85)]
        jaw = [(11.0, 4.0), (12.2, 3.90), (13.3, 3.76), (13.75, 3.74), (13.7, 3.58), (12.8, 3.52), (11.8, 3.52), (11.0, 3.65)]
        tee = [[(12.2 + i * .19, 4.02), (12.31 + i * .19, 4.02), (12.25 + i * .19, 3.84)] for i in range(9)]
        eye = (11.55, 4.52, .08)
    else:
        head = [(1.60, .76), (1.63, .835), (1.72, .85), (1.80, .83), (1.93, .795), (1.995, .765), (1.98, .742), (1.86, .74), (1.75, .73), (1.66, .70)]
        jaw = [(1.66, .735), (1.80, .725), (1.93, .72), (1.93, .705), (1.80, .69), (1.68, .69)]
        tee, eye = [[(1.80 + i * .022, .742), (1.815 + i * .022, .742), (1.807 + i * .022, .727)] for i in range(7)], (1.725, .81, .013)
    sm = lambda q: [tuple(v) for v in crv(q + [q[0]])]
    belly = [(x, y - r * .30) for x, y, r in crv(b)] + [(x, y - r * 1.6) for x, y, r in crv(b)[::-1]]
    out += [(sm(jaw), dk(c, .84)), (sm(head), c)]
    cc = crv(b)
    st = []
    for i in range(12 if kind != "spino" else 0):  # dark stripes over the back
        x, y, r = cc[int(len(cc) * (.12 + .062 * i))]
        z = .012 * w * (1 if i % 2 else .7)
        st.append(([(x - z, y + r * 1.1), (x + z, y + r * 1.1), (x + z * .5 - .01 * w, y + r * .1)], dk(c, .62)))
    if kind == "raptor":                          # feathers: tail fan and arm wing
        out = [(sm([(-.02, .63), (.10, .665), (.32, .65), (.62, .56), (.62, .50), (.30, .50), (.08, .53)]), dk(c, .72))] + out
    A.layer(out, belly=(belly, P["b"], .015 * w), spots=st, soft=.028 * w)
    d = ImageDraw.Draw(A.im)
    for q in tee:
        d.polygon(A.p(q), fill=(248, 244, 226, 255))
    x, y, r = eye
    A.dots([(x, y, r * 1.35, dk(c, .45)), (x, y, r, (250, 206, 60)), (x + r * .15, y, r * .5, (16, 14, 10))])
    (ax, ay), al, ar = P["arm"]
    if kind == "raptor":
        A.layer([(sm([(1.44, .55), (1.40, .42), (1.22, .30), (1.10, .27), (1.16, .38), (1.28, .52)]), dk(c, .72))], soft=.01 * w)
    else:
        A.layer([(tube([(ax, ay, ar * 1.25), (ax - al * .12, ay - al * .6, ar), (ax + al * .55, ay - al, ar * .7)], 8), dk(c, .9)), (tube([(ax + al * .5, ay - al, ar * .5), (ax + al * .9, ay - al * 1.25, ar * .15)], 6), (40, 34, 30))], soft=.01 * w)
    A.layer(leg(P["hip"], P["L"], P["R"], f, P["foot"], dk(c, .93)), soft=.02 * w)
    return A.done(), A.wm


def sauropod(kind):
    if kind == "diplo":
        w, h, c, b = 26, 7.6, (108, 130, 132), (206, 212, 196)
        body = [(0, 2.6, .02), (4, 2.9, .10), (8, 3.6, .34), (10.6, 4.1, .82), (12.8, 4.1, 1.22), (15.0, 3.9, 1.12), (16.6, 4.2, .74), (19.0, 5.2, .44), (22.0, 6.3, .31), (24.6, 6.95, .24)]
        head = (24.5, 6.95, 1.35, .30)
        F, H = (15.4, 3.4), (11.6, 3.7)
        LF, LH, RR = (1.6, 1.45), (1.75, 1.55), (.62, .42, .33)
    else:
        w, h, c, b = 35, 14.6, (142, 110, 84), (222, 200, 166)
        body = [(0, 3.4, .06), (4.5, 4.2, .34), (9, 5.4, .86), (12.6, 6.3, 1.75), (15.6, 6.4, 2.45), (18.6, 6.5, 2.35), (21.0, 7.4, 1.60), (24.4, 9.4, .98), (28.2, 11.7, .72), (32.0, 13.3, .54)]
        head = (31.9, 13.3, 2.3, .55)
        F, H = (19.6, 5.6), (13.4, 5.7)
        LF, LH, RR = (2.7, 2.35), (2.75, 2.35), (1.25, .82, .72)
    A = Art(-.02 * w, w * 1.02, -.01 * w, h * 1.02, 1500)
    for hip, L, da in ((F, LF, 8), (H, LH, 10)):
        A.layer(leg((hip[0] - .035 * w, hip[1]), L, RR, [270 - da, 270 + da * .4], RR[-1] * 1.1, dk(c, .58)), soft=.012 * w)
    cc = crv(body)
    hx, hy, hl, hr = head
    hd = tube([(hx, hy, hr * .95), (hx + hl * .30, hy + hr * .35, hr * 1.02), (hx + hl * .65, hy - hr * .05, hr * .78), (hx + hl * .95, hy - hr * .45, hr * .55)], 10)
    belly = [(x, y - r * .25) for x, y, r in cc] + [(x, y - r * 1.6) for x, y, r in cc[::-1]]
    st = []
    rng = np.random.default_rng(3)
    for _ in range(60):
        x, y, r = cc[int(rng.uniform(.18, .95) * len(cc))]
        z, yy = r * rng.uniform(.10, .24), y + r * rng.uniform(.2, .95)
        st.append(([(x + z * 1.5 * math.cos(q), yy + z * math.sin(q)) for q in np.linspace(0, 6.28, 10)], dk(c, .80)))
    A.layer([(tube(body), c), (hd, c)], belly=(belly, b, .012 * w), spots=st, soft=.022 * w)
    A.dots([(hx + hl * .42, hy + hr * .55, hr * .17, (18, 14, 12))])
    A.lines([[(hx + hl * .62, hy - hr * .45), (hx + hl * .98, hy - hr * .72)]], hr * .10, (50, 38, 32), 200)
    for hip, L, da in ((F, LF, 3), (H, LH, -4)):
        A.layer(leg(hip, L, RR, [270 + da, 270 - da * .3], RR[-1] * 1.1, dk(c, .94)), soft=.012 * w)
    return A.done(), A.wm


def fish(kind):
    """great white, megalodon, whale shark, blue whale; y = 0 is the body line."""
    sm = lambda q: [tuple(v) for v in crv(q + [q[0]])]
    if kind in ("white", "meg"):
        c, b = ((104, 118, 132), (236, 240, 240)) if kind == "white" else ((84, 92, 104), (214, 218, 214))
        k = 1.0 if kind == "white" else 1.06       # unit length 1, stouter for the giant
        body = [(.03, .006, .012), (.12, .004, .022), (.26, .002, .055 * k), (.42, 0, .092 * k), (.58, 0, .112 * k), (.72, .002, .108 * k), (.84, .006, .086 * k), (.93, .012, .052 * k), (.985, .016, .016)]
        A = Art(-.06, 1.03, -.26, .26, 1500)
        tail = [(.05, .0), (.03, .05), (-.01, .13), (-.055, .195), (-.045, .20), (.0, .175), (.055, .10), (.09, .03), (.10, 0), (.07, -.035), (.035, -.09), (-.005, -.13), (-.012, -.125), (.012, -.07), (.03, -.02)]
        dors = [(.62, .085), (.575, .14), (.53, .205), (.505, .22), (.505, .20), (.515, .15), (.505, .085)]
        pec = [(.72, -.055), (.68, -.12), (.61, -.20), (.565, -.225), (.57, -.205), (.605, -.13), (.625, -.06)]
        A.layer([(sm([(.76, -.06), (.735, -.11), (.69, -.17), (.66, -.185), (.67, -.15), (.68, -.06)]), dk(c, .6))], soft=.01)
        A.layer([(tail, dk(c, .92)), (sm(dors), dk(c, .92)), (sm([(.24, .045), (.215, .075), (.20, .078), (.205, .04)]), dk(c, .85)), (sm([(.30, -.05), (.275, -.085), (.255, -.09), (.265, -.04)]), dk(c, .8)), (sm([(.43, -.08), (.405, -.125), (.375, -.135), (.385, -.075)]), dk(c, .8))], soft=.012)
        cc = crv(body)
        belly = [(x, y - r * .18) for x, y, r in cc] + [(x, y - r * 1.6) for x, y, r in cc[::-1]]
        A.layer([(tube(body), c)], belly=(belly, b, .006), soft=.03)
        A.lines([[(.745 + i * .013, .035 - i * .001), (.738 + i * .013, -.008), (.745 + i * .013, -.05)] for i in range(5)], .0028, (40, 46, 54), 220)
        mouth = [(.955, -.016), (.915, -.030), (.875, -.050), (.862, -.062), (.885, -.066), (.925, -.052), (.957, -.030)]
        d = ImageDraw.Draw(A.im)
        d.polygon(A.p(sm(mouth)), fill=(110, 34, 40, 255))
        for i in range(8):
            q = i / 8
            x, y = .950 - .078 * q, -.018 - .036 * q
            d.polygon(A.p([(x, y), (x - .010, y - .0045), (x - .0065, y - .017)]), fill=(250, 250, 246, 255))
            d.polygon(A.p([(x - .002, y - .029 + .012 * q), (x - .010, y - .031 + .012 * q), (x - .007, y - .018 + .006 * q)]), fill=(250, 250, 246, 255))
        A.dots([(.905, .026, .0088, (24, 26, 32)), (.9075, .0285, .0026, (230, 236, 240))])
        A.lines([[(.945, .010), (.953, .006)]], .003, (30, 34, 40), 220)
        A.layer([(sm(pec), dk(c, .88))], soft=.01)
        return A.done(), A.wm
    if kind == "whaleshark":
        c, b = (62, 92, 112), (222, 228, 224)
        body = [(.03, .02, .012), (.14, .016, .024), (.30, .008, .062), (.48, 0, .098), (.66, 0, .112), (.80, 0, .108), (.90, .000, .094), (.955, -.002, .072), (.985, -.004, .044)]
        A = Art(-.06, 1.05, -.24, .26, 1500)
        tail = [(.05, .02), (.02, .10), (-.03, .18), (-.05, .215), (-.04, .215), (.02, .16), (.075, .07), (.10, .02), (.07, -.01), (.03, -.07), (.012, -.085), (.018, -.05), (.035, 0)]
        A.layer([(tail, dk(c, .9)), (sm([(.46, .09), (.425, .14), (.39, .175), (.375, .17), (.385, .085)]), dk(c, .9)), (sm([(.27, .06), (.25, .09), (.235, .09), (.24, .05)]), dk(c, .85))], soft=.012)
        cc = crv(body)
        belly = [(x, y - r * .45) for x, y, r in cc] + [(1.08, -.05), (1.08, -.25)] + [(x, y - r * 1.6) for x, y, r in cc[::-1]]
        rng, sp = np.random.default_rng(5), []
        for i in range(26):                       # rows of pale spots with thin bars between them
            x, y, r = cc[int((.10 + .031 * i) * len(cc))]
            sp.append(([(x - .0012, y + r), (x + .0012, y + r), (x + .0012, y - r * .35), (x - .0012, y - r * .35)], (128, 158, 172)))
            for j in range(6):
                q, z = .92 - .24 * j, .0042 * (.7 + .5 * rng.random()) * (.45 + r * 6)
                sp.append(([(x + .012 + z * math.cos(v), y + r * q + z * math.sin(v)) for v in np.linspace(0, 6.28, 10)], (226, 236, 236)))
        A.layer([(tube(body), c)], belly=(belly, b, .006), spots=sp, soft=.03)
        A.lines([[(1.026, -.022), (.985, -.034), (.935, -.034)]], .006, (26, 34, 42), 230)
        A.lines([[(.785 + i * .014, .03), (.780 + i * .014, -.05)] for i in range(5)], .0026, (30, 42, 52), 200)
        A.dots([(.948, -.014, .0066, (16, 18, 22))])
        A.layer([(sm([(.76, -.06), (.71, -.12), (.65, -.175), (.615, -.185), (.63, -.15), (.665, -.06)]), dk(c, .85))], soft=.01)
        return A.done(), A.wm
    c, b = (92, 122, 150), (196, 212, 218)         # blue whale
    body = [(.045, .004, .010), (.12, .002, .020), (.24, 0, .036), (.40, -.002, .058), (.56, -.006, .072), (.72, -.010, .076), (.84, -.010, .064), (.94, -.006, .040), (.99, -.002, .014)]
    A = Art(-.02, 1.02, -.13, .11, 1700)
    A.layer([(sm([(.06, .004), (.03, .030), (-.005, .052), (-.012, .046), (.002, .018), (.0, -.010), (-.008, -.024), (.02, -.018), (.05, -.006)]), dk(c, .85)), (sm([(.27, .030), (.255, .050), (.243, .052), (.248, .028)]), dk(c, .85))], soft=.008)
    cc = crv(body)
    belly = [(x, y - r * (1.25 - .90 * min(1, max(0, (x - .30) / .26)))) for x, y, r in cc if x > .30] + [(x, y - r * 1.6) for x, y, r in cc[::-1] if x > .30]
    rng, sp = np.random.default_rng(7), []
    for _ in range(150):
        x, y, r = cc[int(rng.uniform(.1, .92) * len(cc))]
        z, yy = .0035 * rng.uniform(.4, 1.2), y + r * rng.uniform(-.2, .9)
        sp.append(([(x + z * 1.6 * math.cos(v), yy + z * math.sin(v)) for v in np.linspace(0, 6.28, 9)], (118, 148, 174)))
    A.layer([(tube(body), c)], belly=(belly, b, .005), spots=sp, soft=.022)
    A.lines([[(.975 - .01 * i, -.020 - .0052 * i), (.80 - .004 * i, -.036 - .0060 * i), (.58 + .01 * i, -.034 - .0060 * i)] for i in range(7)], .0016, (120, 140, 154), 200)
    A.lines([[(.985, -.008), (.93, -.022), (.87, -.030), (.845, -.022)]], .0030, (44, 62, 82), 230)
    A.dots([(.842, -.014, .0034, (16, 20, 26))])
    A.layer([(sm([(.79, -.050), (.755, -.080), (.70, -.108), (.675, -.112), (.69, -.092), (.735, -.050)]), dk(c, .82))], soft=.006)
    return A.done(), A.wm


def ostrich(ph):
    A = Art(-.15, 1.75, -.05, 2.65, 700)
    skin, blk = (206, 160, 142), (44, 40, 46)
    f, g = stride(ph, [284, 238, 276], 40, 60), stride(ph + .5, [284, 238, 276], 40, 60)
    L, R = (.40, .50, .42), (.15, .055, .032, .028)
    A.layer(leg((.62, 1.22), L, R, g, .18, dk(skin, .6)), soft=.03)
    A.layer([(tube([(1.02, 1.42, .11), (1.18, 1.62, .055), (1.22, 1.95, .042), (1.30, 2.28, .04)], 10), skin)], soft=.04)
    A.layer([(tube([(1.27, 2.32, .055), (1.36, 2.36, .07), (1.46, 2.34, .045)], 8), dk(skin, .92)), (tube([(1.44, 2.33, .032), (1.58, 2.30, .012)], 6), (214, 150, 84))], soft=.03)
    A.dots([(1.375, 2.385, .024, (20, 14, 12)), (1.382, 2.392, .007, (255, 255, 255))])
    A.layer([(tube([(.02, 1.42, .10), (.12, 1.44, .17), (.28, 1.42, .16)], 8), (236, 234, 228)), (tube([(.22, 1.40, .20), (.52, 1.36, .30), (.86, 1.38, .25), (1.05, 1.42, .12)], 10), blk)], soft=.07)
    A.layer([(tube([(.30, 1.40, .10), (.55, 1.32, .16), (.80, 1.36, .11)], 8), (64, 58, 64))], soft=.05)
    A.layer(leg((.68, 1.22), L, R, f, .18, skin), soft=.03)
    return A.done(), A.wm


def runner(ph, shirt=(255, 214, 64), shorts=(54, 80, 140), skin=(240, 200, 160)):
    """1.75 m person running."""
    A = Art(-.75, .85, -.06, 1.86, 520)
    s = math.sin(2 * math.pi * ph)
    def lg(p, c1, c2):
        q, u = math.sin(2 * math.pi * p), max(0, math.cos(2 * math.pi * p))
        a, b = 276 + 42 * q, 262 + 30 * q - 62 * u
        x, y = 0, .94
        k = (x + .45 * math.cos(math.radians(a)), y + .45 * math.sin(math.radians(a)))
        e = (k[0] + .44 * math.cos(math.radians(b)), k[1] + .44 * math.sin(math.radians(b)))
        t = math.radians(b + 82)
        return [(tube([(x, y, .10), (*k, .068)], 6), c1), (tube([(*k, .062), (*e, .042)], 6), c2), (tube([(*e, .045), (e[0] + .19 * math.cos(t), e[1] + .19 * math.sin(t), .034)], 6), (240, 240, 244))]
    def arm(q, c1, c2):
        a = 268 + 52 * q
        x, y = .10, 1.42
        k = (x + .28 * math.cos(math.radians(a)), y + .28 * math.sin(math.radians(a)))
        e = (k[0] + .27 * math.cos(math.radians(a + 84)), k[1] + .27 * math.sin(math.radians(a + 84)))
        return [(tube([(x, y, .062), (*k, .048)], 6), c1), (tube([(*k, .046), (*e, .038)], 6), c2)]
    A.layer(arm(s, dk(shirt, .65), dk(skin, .7)), soft=.03)
    A.layer(lg(ph + .5, dk(shorts, .65), dk(skin, .7)), soft=.03)
    A.layer([(tube([(0, .92, .125), (.05, 1.18, .125), (.11, 1.42, .135)], 8), shirt)], soft=.05)
    A.layer([(tube([(.13, 1.50, .05), (.15, 1.60, .05)], 6), skin), ([(.18 + .125 * math.cos(v), 1.68 + .14 * math.sin(v)) for v in np.linspace(0, 6.28, 30)], skin)], soft=.05)
    A.layer([([(.165 + .14 * math.cos(v), 1.715 + .13 * math.sin(v)) for v in np.linspace(.75, 3.7, 20)], (70, 44, 30) if skin[0] > 150 else (26, 20, 18))], soft=.03)
    A.dots([(.262, 1.69, .016, (30, 24, 22))])
    A.layer(lg(ph, shorts, skin), soft=.03)
    A.layer(arm(-s, shirt, skin), soft=.03)
    return A.done(), A.wm


@lru_cache(160)
def get(kind, f=None):
    """(sprite, width in metres of the whole picture). f = one of 12 running poses."""
    ph = None if f is None else (f % 12) / 12
    if kind in ("trex", "spino", "raptor"):
        return theropod(kind, ph)
    if kind in ("diplo", "argen"):
        return sauropod(kind)
    if kind == "ostrich":
        return ostrich(ph or 0)
    if kind == "you":
        return runner(ph or 0)
    if kind == "bolt":
        return runner(ph or 0, (20, 140, 78), (30, 30, 34), (122, 82, 58))
    return fish(kind)


@lru_cache(16)
def still(kind):
    """Standing picture cut off at the soles, so the feet touch the ground."""
    sp, w = get(kind)
    im = sp.m[0]
    b = im.getchannel("A").point(lambda v: 255 * (v > 90)).getbbox()[3]
    return K.Sprite(im.crop((0, 0, im.width, b))), w


if __name__ == "__main__":
    import os
    bg = Image.new("RGB", (1500, 1900), (120, 160, 190))
    y = 10
    for row in (("trex", "spino"), ("diplo", "argen"), ("raptor", "ostrich", "you", "bolt"), ("white", "meg"), ("whaleshark", "blue")):
        x, mh = 10, 0
        for k in row:
            sp = get(k, 1 if k in ("trex", "ostrich", "you", "bolt") else None)[0]
            w = int(1440 / len(row))
            if sp.ratio > 1:
                w = int(370 / sp.ratio)
            K_ = sp.m[0].resize((w, int(w * sp.ratio)), Image.LANCZOS)
            bg.paste(K_, (x, y), K_)
            x, mh = x + w + 15, max(mh, K_.height)
        y += mh + 8
    bg.save(os.path.join(E.HERE, "out", "beasts.jpg"), quality=85)
