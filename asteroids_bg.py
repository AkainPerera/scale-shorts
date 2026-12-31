"""asteroids_bg.py - Eiffel Tower, bus, mountain and the sky that thins to space as the view grows (metres)."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

import engine as E
import kit as K

STEEL = (122, 98, 80, 255)


@lru_cache(1)
def eiffel():
    im = Image.new("RGBA", (500, 1320), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    prof = lambda y: 8 + 232 * ((y / 1320) ** 2.6)
    for y in range(60, 1320, 2):
        w = prof(y)
        inner = max(0, w - 26 - 40 * (y / 1320) ** 2) if y > 560 else 0
        d.rectangle([250 - w, y, 250 - inner, y + 2], fill=STEEL)
        d.rectangle([250 + inner, y, 250 + w, y + 2], fill=STEEL)
    for y, e in ((380, 16), (860, 26), (1090, 30)):
        d.rectangle([250 - prof(y) - e, y, 250 + prof(y) + e, y + 26], fill=(96, 76, 62, 255))
    d.rectangle([247, 0, 253, 70], fill=STEEL)
    for y in range(80, 1300, 34):
        w = prof(y)
        d.line([250 - w, y, 250 + w if y < 560 else 250 - w + 40, y + 30], fill=(70, 54, 44, 255), width=3)
        d.line([250 + w, y, 250 - w if y < 560 else 250 + w - 40, y + 30], fill=(70, 54, 44, 255), width=3)
    return K.Sprite(im)


@lru_cache(1)
def mountain():
    w, h = 1300, 620
    n = E.fbm(h, w, 8, 6, 5, 1)
    x = np.linspace(-1, 1, w)
    top = h * (1 - np.clip(1 - np.abs(x) ** 0.85 + (E.fbm(8, w, 5, 6, 7, 1)[3] - 0.5) * 0.35 * (1 - np.abs(x)), 0, 1) * 0.98)
    y = np.arange(h)[:, None]
    a = np.clip(y - top[None], 0, 1)
    rel = (y - top[None]) / h
    lit = np.clip(0.5 + (np.gradient(n * 60, axis=1) * 0.5) - x[None] * 0.25, 0.2, 1.1)
    snow = np.clip((0.30 + 0.5 * (n - 0.5) - rel + 0.25 * (1 - y / h) - 0.15) * 9, 0, 1)
    col = (np.array([86, 88, 104]) * (1 - snow[..., None]) + np.array([236, 242, 252]) * snow[..., None]) * lit[..., None]
    return K.Sprite(K.rgba(col, a))


@lru_cache(1)
def bus():
    p = [("r", (0, 0, 480, 120), 18, (232, 64, 58, 255)), ("r", (12, 22, 468, 62), 6, (190, 226, 244, 255))]
    p += [("r", (70 + 76 * i, 22, 76 + 76 * i, 62), 0, (232, 64, 58, 255)) for i in range(6)]
    return K.Sprite(K.poly(480, 142, p + [("e", (60, 96, 106, 142), (24, 26, 32, 255)), ("e", (374, 96, 420, 142), (24, 26, 32, 255))]))


@lru_cache(1)
def hills():
    return np.random.default_rng(6).random((60, 3))


def bg(S, t):
    """Daylight at human scale; the sky thins to space as the view grows past ~20 km. Earth's real curvature appears."""
    view = 1330 / S
    k = E.clamp((math.log10(view) - 4.1) / 1.3)
    y = np.linspace(0, 1, E.H)
    day = E.ramp(y, [(0, (58, 128, 206)), (.45, (128, 188, 236)), (.7, (222, 232, 236))])
    spc = E.ramp(y, [(0, (4, 6, 16)), (.5, (8, 14, 38)), (.66, (40, 90, 170)), (.7, (150, 200, 245))])
    img = Image.fromarray(np.repeat((day * (1 - k) + spc * k)[:, None], E.W, 1).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    if k > 0.05:
        for u, a, b, c in K._dust():
            if a < 0.66:
                d.ellipse([u * E.W - 1.4, a * 1300 - 1.4, u * E.W + 1.4, a * 1300 + 1.4], fill=(230, 236, 255, int(200 * k * c)))
    R = 6371000 * S
    xs = np.linspace(-540, 540, 60)
    drop = R - np.sqrt(np.maximum(R * R - xs * xs, 0)) if R < 4e6 else xs * 0
    g = tuple(int(v) for v in np.array([92, 138, 74]) * (1 - k) + np.array([34, 86, 120]) * k)
    d.polygon([(540 + x, 1330 + q) for x, q in zip(xs, drop)] + [(1080, 1920), (0, 1920)], fill=g + (255,))
    d.line([(540 + x, 1330 + q) for x, q in zip(xs, drop)], fill=(255, 255, 255, 90), width=4)
    L = math.log2(S) % 1                                # ground bands that slide with the zoom
    for j in range(8):
        yy = 1330 + 24 * 2 ** (j * 0.75 + L * 0.75)
        d.line([(0, yy), (1080, yy)], fill=(0, 0, 0, 26), width=int(3 + j * 2))
    return img
