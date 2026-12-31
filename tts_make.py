"""tts_make.py key... [--voice af_heart] [--speed 1.12] : speaks scripts_vo.py (or scripts_example.py) with Kokoro TTS.
Writes voice/<key>/<line>.wav (44.1 kHz mono, silence trimmed) and voice/<key>/words.json with word-level timestamps."""
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
from kokoro import KPipeline
from scipy.signal import resample_poly

try:
    import scripts_vo as V
except ModuleNotFoundError:
    import scripts_example as V

HERE = os.path.dirname(os.path.abspath(__file__))


def opt(n, d):
    return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def words(line):
    """[(shown word, spoken words)]"""
    return [(m.group(1), m.group(2)) if m.group(1) else (m.group(0), m.group(0)) for m in re.finditer(r"\{([^|}]*)\|([^}]*)\}|[^\s{}]+", line)]


voice, speed = opt("--voice", "af_heart"), float(opt("--speed", "1.12"))
bad = []
P = KPipeline(lang_code=voice[0], repo_id="hexgrad/Kokoro-82M")
for key in [a for a in sys.argv[1:] if a in V.S]:
    d = os.path.join(HERE, "voice", opt("--out", key))
    os.makedirs(d, exist_ok=True)
    out = {}
    for name, line in V.S[key]:
        au, tk, off = [], [], 0.0
        for r in P(V.spoken(line), voice=voice, speed=speed):
            a = r.audio.numpy()
            tk += [(norm(t.text), (t.start_ts or 0) + off, (t.end_ts or 0) + off) for t in r.tokens if norm(t.text) and t.start_ts is not None]
            au.append(a)
            off += len(a) / 24000
        a = np.concatenate(au)
        e = np.convolve(np.abs(a), np.ones(240) / 240, "same") > 0.006
        i0, i1 = max(0, int(e.argmax()) - 480), min(len(a), len(a) - int(e[::-1].argmax()) + 1200)
        a = a[i0:i1]
        s0 = i0 / 24000
        ws, j, full = [], 0, "".join(x[0] for x in tk)
        pos = [k for k, x in enumerate(tk) for _ in x[0]]
        for sh, sp in words(line):
            n = len(norm(sp))
            if n:
                if full[j:j + n] != norm(sp):
                    bad.append((key, name, sh, norm(sp), full[j:j + n]))
                    break
                ws.append([sh, round(max(0, tk[pos[j]][1] - s0), 3), round(tk[pos[j + n - 1]][2] - s0, 3)])
                j += n
        a = resample_poly(a, 147, 80)
        a = a / np.sqrt(np.mean(a[np.abs(a) > .01] ** 2)) * .13
        sf.write(os.path.join(d, name + ".wav"), np.clip(a, -.98, .98), 44100, subtype="PCM_16")
        out[name] = {"dur": round(len(a) / 44100, 3), "words": ws}
    json.dump(out, open(os.path.join(d, "words.json"), "w"), indent=0)
    print(key, voice, round(sum(x["dur"] for x in out.values()), 1), {k: x["dur"] for k, x in out.items()})
print("BAD", bad)
