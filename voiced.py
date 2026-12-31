"""voiced.py - spoken lines, word-by-word captions and a recorded music bed for a scene. Lines come from tts_make.py."""
import json
import os
import subprocess
import wave

import numpy as np

import engine as E

HERE = os.path.dirname(os.path.abspath(__file__))


class Voice:
    def __init__(self, key, music, gain=.20):
        self.dir = os.path.join(HERE, "voice", key)
        self.L = json.load(open(os.path.join(self.dir, "words.json")))
        m = os.path.join(self.dir, "music.json")                 # start second found by align.py
        self.at, self.music, self.gain, self.start = {}, music, gain, json.load(open(m))["start"] if os.path.exists(m) else 0.0

    def d(self, n):
        return self.L[n]["dur"]

    def put(self, n, t):
        """Line n starts at t, or right after the line before it. Returns its end."""
        last = max([a + self.d(k) for k, a in self.at.items()], default=-1)
        self.at[n] = round(max(t, last + .06), 3)
        return self.at[n] + self.d(n)

    def end(self, n):
        return self.at[n] + self.d(n)

    def word(self, n, w):
        """Start time of the first word of line n that begins with w."""
        return self.at[n] + next(x[1] for x in self.L[n]["words"] if x[0].lower().startswith(w.lower()))

    # ----- sound -----
    def extra(self, out, sr):
        """Replaces the generated music with the recorded track, ducks it under the voice, adds the voice."""
        n = len(out)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(self.start), "-t", str(n / sr), "-i", os.path.join(HERE, "music", self.music + ".mp3"), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout
        m = np.frombuffer(raw, np.float32).astype(np.float64)[:n]
        m = m / np.sqrt(np.mean(m ** 2)) * self.gain
        v, duck = np.zeros(n), np.zeros(n)
        for k, a in self.at.items():
            with wave.open(os.path.join(self.dir, k + ".wav")) as w:
                s = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767
            p = int(a * sr)
            s = s[:n - p]
            v[p:p + len(s)] += s
            duck[max(0, p - int(.08 * sr)):p + len(s) + int(.10 * sr)] = 1
        k = int(.12 * sr)
        c = np.cumsum(np.concatenate([np.zeros(k), duck]))
        duck = (c[k:] - c[:-k]) / k
        out[:] = 0
        out[:len(m)] = m * (1 - .68 * duck[:len(m)])                 # about -10 dB while someone speaks
        out += v * 2.1

    # ----- captions -----
    def groups(self, n):
        g, cur = [], []
        for w in self.L[n]["words"]:
            cur.append(w)
            if w[0][-1] in ".?!," or len(cur) == 4 or sum(len(x[0]) + 1 for x in cur) > 15:
                g.append(cur)
                cur = []
        if cur:
            if g and len(cur) == 1 and g[-1][-1][0][-1] not in ".?!," and sum(len(x[0]) + 1 for x in g[-1] + cur) < 27:
                g[-1] += cur
            else:
                g.append(cur)
        return g

    def caption(self, img, t, y, size=74, skip=()):
        for n, a in self.at.items():
            nxt = min([b for b in self.at.values() if b > a], default=1e9) - .035      # never two captions at once
            stop = min(a + self.d(n) + .12, nxt)
            if n in skip or not a - .035 <= t < stop:
                continue
            G = self.groups(n)
            for i, g in enumerate(G):
                s = a + g[0][1] - .03
                e = a + G[i + 1][0][1] - .03 if i + 1 < len(G) else stop
                if not s <= t < e:
                    continue
                f = E.font(size)
                sp = f.getlength(" ")
                ws = [f.getlength(w[0]) for w in g]
                tot = sum(ws) + sp * (len(g) - 1)
                k = min(1.0, 940 / tot) * (.86 + .14 * E.out_back((t - s) / .16))
                x = 540 - tot * k / 2
                for w, L in zip(g, ws):
                    on = a + w[1] - .03 <= t
                    E.put(img, E.text_sprite(w[0], size, E.YELLOW if on and t < a + w[2] + .05 else E.WHITE), x + L * k / 2, y, 1.0, k)
                    x += (L + sp) * k
        return img
