"""align.py scene... : finds the start second of the music track at which its hits land best on the scene's big moves."""
import json
import os
import subprocess
import sys

import numpy as np

import scene

SR, HOP = 22050, 220                              # 10 ms steps
for k in sys.argv[1:]:
    m = scene.load(k)
    v = getattr(m, "VO", None) or m.V
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"music/{v.music}.mp3", "-ac", "1", "-ar", str(SR), "-af", "lowpass=f=160", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    e = np.sqrt(np.mean(a[:len(a) // HOP * HOP].reshape(-1, HOP) ** 2, 1))
    o = np.clip(np.diff(np.log(e + 1e-4), prepend=0), 0, None)
    o = np.convolve(o / o.std(), np.hanning(9), "same")
    ev = np.array(sorted({round(t, 2) for t, n in m.EVENTS if n in ("boom", "pop") and t > .3}))
    n = int(m.DUR * 100)
    lv = np.array([e[i:i + n].mean() for i in range(0, len(e) - n)])
    sc = np.array([o[i + (ev * 100).astype(int)].mean() for i in range(len(lv))])
    sc[lv < np.quantile(lv, .5)] = -1              # skip the quiet intro
    b = int(sc.argmax())
    json.dump({"start": b / 100}, open(os.path.join(v.dir, "music.json"), "w"))
    print(k, "start", b / 100, "score", round(sc[b], 2), "average", round(sc[sc > -1].mean(), 2))
