"""backdrops.py - procedural Earth strata and sky-to-orbit backdrops for vertical scenes."""
import math

import numpy as np
from PIL import Image, ImageDraw

import engine as E
import kit as K

EARTH_PALETTE = [
    (0, (146, 100, 62)),
    (100, (124, 92, 72)),
    (2200, (92, 84, 92)),
    (4000, (104, 62, 54)),
    (9000, (124, 48, 34)),
    (12262, (156, 54, 26)),
]

SKY_PALETTE = [
    (0, (126, 192, 238)),
    (3000, (92, 166, 230)),
    (11000, (46, 104, 190)),
    (25000, (18, 46, 110)),
    (41000, (6, 16, 48)),
    (100000, (2, 5, 18)),
    (400000, (1, 2, 9)),
]


@K.lru_cache(1)
def rockwall():
    h, w = 2600, E.W
    n, y = E.fbm(h, h, 21, 8, 7, 1)[:, :w], np.arange(h)[:, None] / h
    band = np.sin((y * 9 + 0.55 * n) * 2 * math.pi) * 0.5 + 0.5
    n = np.minimum(n, n[::-1]) * 0.5 + n * 0.5
    v = 0.55 + 0.5 * n + 0.16 * band
    fade = np.clip(np.minimum(y, 1 - y) * 12, 0, 1)
    v = v * fade + v[::-1] * (1 - fade)
    return v.astype(np.float32)


def earth_bg(v, pos, t):
    wall = rockwall()
    off = int(pos * 1700 * 1.0) % 2600
    rows = (np.arange(E.H) + off) % 2600
    c = E.ramp(np.array([v]), EARTH_PALETTE)[0]
    a = wall[rows][..., None] * c
    a = a * np.clip(1.25 - np.abs(np.arange(E.W) - 540) / 760, 0.3, 1)[None, :, None]
    if pos < 0.75:
        sy = int(1000 - pos * 1700)
        if sy > 0:
            a[:sy] = E.ramp(np.linspace(0, 1, sy), [(0, (70, 150, 226)), (1, (190, 226, 246))])[:, None]
            a[sy:sy + 34] = (84, 156, 66)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    top = max(0, 1000 - pos * 1700)
    if pos > 0.02:
        d.rectangle([505, top, 575, 1000 if pos < 5 else E.H], fill=(10, 8, 12, 235))
        for k in range(-1, 24):
            y = k * 90 - (pos * 1700) % 90
            if top < y < 1000:
                d.line([505, y, 575, y], fill=(90, 84, 80, 200), width=5)
    return img


@K.lru_cache(1)
def cloud():
    n = E.fbm(420, 1000, 15, 6, 3, 2)
    yy, xx = np.mgrid[-1:1:420j, -1:1:1000j]
    a = np.clip((n - 0.44) * 5, 0, 1) * np.clip(1.15 - (xx ** 2 + yy ** 2) * 1.2, 0, 1)
    return K.Sprite(K.rgba(np.zeros((420, 1000, 3)) + 250 - 40 * np.clip(yy, 0, 1)[..., None], a * 0.9))


def sky_bg(v, pos, t):
    y = np.arange(E.H)
    local = np.clip(v * (1 + (960 - y) / 2600) + (960 - y) * 1.5, 0, 4.2e5)
    a = np.repeat(E.ramp(local, SKY_PALETTE)[:, None], E.W, 1)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    dk = E.clamp((v - 22000) / 40000)
    if dk > 0:
        for u, s, b, c in K._dust():
            r, yy = 0.8 + 1.7 * b, (s * E.H * 1.1 + pos * 500 * (0.3 + b)) % E.H
            d.ellipse([u * E.W - r, yy - r, u * E.W + r, yy + r], fill=(228, 234, 255, int(220 * dk * (0.3 + 0.7 * c))))
    if v > 9000:
        k = E.clamp((v - 9000) / 90000)
        R, top = 9000 - 6900 * E.clamp(v / 4.2e5) ** 0.7, 1500 + 60 * k
        xs = np.linspace(-540, 540, 50)
        ys = top + R - np.sqrt(R * R - xs * xs)
        for w, al in ((60, 26), (34, 50), (14, 120)):
            d.line([(540 + x, q) for x, q in zip(xs, ys)], fill=(130, 200, 255, int(al * E.clamp(k * 4))), width=w)
        d.polygon([(540 + x, q) for x, q in zip(xs, ys)] + [(1080, 1920), (0, 1920)], fill=(24, 74, 140, int(255 * E.clamp(k * 5))))
        for i in range(6):
            K.blit(img, cloud(), (i * 311 + t * 10) % 1500 - 200, 1690 + 60 * (i % 3), 420, alpha=0.4 * E.clamp((v - 14000) / 20000))
    if v < 14000:
        for i in range(7):
            cy = (i * 330 + pos * 1700 * (0.7 + 0.1 * (i % 3))) % 2400 - 240
            K.blit(img, cloud(), (i * 397 + t * 16) % 1500 - 200, cy, 480 + 90 * (i % 4), alpha=0.85 * E.clamp(pos * 3) * E.clamp((13000 - v) / 4000))
    if pos < 1.2:
        gy = 1330 + pos * 1700
        if gy < E.H:
            d.rectangle([0, gy, E.W, E.H], fill=(92, 148, 78, 255))
    return img
