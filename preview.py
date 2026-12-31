"""preview.py part n_parts [keys...] - one strip of 5 small frames per topic into out/prev/"""
import os
import sys
import traceback

from PIL import Image

import styles

try:
    import topics
except ModuleNotFoundError:
    import topics_example as topics

p, n, keys = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
os.makedirs("out/prev", exist_ok=True)
for t in [x for x in topics.L if not keys or x["k"] in keys][p::n]:
    try:
        s = styles.STYLES[t["s"]](t)
        ts = [1.2, s.DUR * 0.27, s.DUR * 0.5, s.DUR * 0.74, s.DUR - 0.7]
        if hasattr(s, "at"):
            a = [x + 1.1 for x in s.at]
            ts = [1.2, a[0], a[len(a) // 2], a[-2], s.DUR - 0.7]
        im = Image.new("RGB", (216 * 5, 384))
        for i, x in enumerate(ts):
            im.paste(s.frame(x).convert("RGB").resize((216, 384), Image.LANCZOS), (216 * i, 0))
        im.save(f"out/prev/{t['k']}.png")
        print(t["k"], s.DUR, flush=True)
    except Exception:
        print("FAIL", t["k"], traceback.format_exc().strip().splitlines()[-3:], flush=True)
