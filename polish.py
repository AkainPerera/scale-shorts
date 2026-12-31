"""polish.py - camera hits, a slam opening, a looping ending and real recorded sounds for every scene.
engine.py calls shot() for each picture and sample() for each sound event, so old and new scenes get the same treatment.
Sounds: CC0 recordings from the sound-effects skill (skills/sound-effects, credits in its TOP-PICKS.md and LICENSES.md)."""
import os
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SFX = os.path.join(HERE, "skills", "sound-effects", "sfx")
KIT = {  # event: [(file, seconds, gain)], takes rotate so repeats do not sound robotic
    "whoosh": [("kit/whoosh", .9, .50), ("whoosh/fs810485", .6, .50), ("transition/fs-816262-broomstick-whoosh-3-quiet-okm1", .45, .55), ("whoosh/fs-127197-fast-simple-chop-5-aif", .5, .45), ("transition/fs-702773-swipe-wav", .8, .45)],
    "pop": [("kit/pop", .4, .55), ("pop/fs-824189-pop-in-sfx", .45, .50), ("pop/fs-447910-plop", .3, .55), ("pop/fs527522", .2, .55)],
    "tick": [("kit/tick", .15, .30), ("tick/fs528561", .15, .30)],
    "riser": [("kit/riser", 1.7, .42), ("riser/fs867126", 1.7, .42), ("riser/fs-685256-riser-sound-effect-short-wav", 1.7, .40)],
    "open": [("impact/kenney-sci-lowfrequency-explosion-001", 1.0, .75)],
    "boom": [("impact/fs-177242-cinematic-impact", 2.6, .85), ("impact/fs-222517-dramatic-hit", 2.4, .80), ("impact/fs-347561-micheal-bay-hit", 2.4, .80)]}
OPEN, LOOP = 0.36, 0.30


# ---------- sound ----------
@lru_cache(64)
def _load(name, sec, sr):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(SFX, name + ".ogg"), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


@lru_cache(64)
def _cut(kind, i, sr):
    """Returns (samples, index of the sample that must land on the event time)."""
    name, sec, gain = KIT[kind][i % len(KIT[kind])]
    a, n = _load(name, sec, sr), int(sec * sr)
    env = np.convolve(np.abs(a), np.ones(int(.02 * sr)) / int(.02 * sr), "same")
    pk = int(env.argmax())
    if kind == "riser":                        # a riser must end on the hit
        a = a[max(0, pk - n):pk + int(.03 * sr)].copy()
        a[:int(.25 * sr)] *= np.linspace(0, 1, int(.25 * sr))[:len(a)]
        hit = len(a)
    elif kind == "whoosh":                     # the loudest point is the moment of the move
        a = a[max(0, pk - n // 2):pk + n // 2].copy()
        hit = min(pk, n // 2)
    else:
        on = int(np.argmax(env > env.max() * .15))
        a = a[max(0, on - int(.004 * sr)):on + n].copy()
        hit = 0
    f = min(len(a), int(.12 * sr))
    a[-f:] *= np.linspace(1, 0, f)
    return a / (np.abs(a).max() + 1e-9) * gain, hit


def sample(kind, i, t0, sr, seed=0):
    """Recorded sound for the i-th event of its kind, or None to keep the generated one."""
    k = "open" if kind == "boom" and t0 < .05 else kind
    return _cut(k, i + (seed if k != "open" else 0), sr) if k in KIT and os.path.isdir(SFX) else None


# ---------- camera ----------
def _state(t, dur, ev):
    """Zoom, horizontal and vertical shake (px) at time t."""
    first = min([e for e, k in ev if e > .6], default=2.0)
    q = min(1.0, t / OPEN)
    z = .14 * (1 - q) ** 3 + (.05 * t / first if t < first else .05 * np.exp(-(t - first) / .16))
    x = y = hit = 0.0
    for e, k in ev:
        d = t - e
        if e < .05 and k == "boom":
            s = 16 * np.exp(-d / .11)
        elif 0 <= d < .9 and k in ("boom", "pop"):
            a, s = ((.075, 13 * np.exp(-d / .13)) if k == "boom" else (.022, 0))
            hit = max(hit, a * min(1, d / .05 + .3) * np.exp(-d / .17))
        else:
            continue
        x, y = x + s * np.sin(d * 88), y + s * np.cos(d * 71)
    c = max(0.0, (t - (dur - LOOP)) / LOOP)
    return 1 + z + hit + .16 * c ** 3, x, y


def _warp(img, z, x, y):
    w, h = img.size
    cx, cy = w / 2, h * .46
    return img.transform((w, h), Image.AFFINE, (1 / z, 0, cx - cx / z - x / z, 0, 1 / z, cy - cy / z - y / z), Image.BICUBIC)


def shot(frame, t, dur, ev, fps=30):
    img = frame(t).convert("RGB")
    z, x, y = _state(t, dur, ev)
    v = abs(z - _state(max(0, t - 1 / fps), dur, ev)[0]) if t >= 1 / fps else .05
    m = abs(x) + abs(y)                        # keep the edges covered while shaking
    z = max(z, 1 + 2.2 * m / 1080)
    if z < 1.0008:
        return img
    if v < .012:
        return _warp(img, z, x, y)
    n = 9                                      # motion blur on the fast zooms
    acc = sum(np.asarray(_warp(img, z + v * (i / (n - 1) - .5), x, y), np.float32) for i in range(n)) / n
    return Image.fromarray(acc.astype(np.uint8))
