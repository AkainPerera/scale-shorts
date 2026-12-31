"""grid.py scene... : 8 frames of each scene, one row each, in out/grid.jpg; prints the length or the error."""
import sys
import traceback
from multiprocessing import get_context

from PIL import Image


def one(k):
    o = Image.new("RGB", (8 * 162, 288))
    try:
        import scene
        m = scene.load(k)
        for i, p in enumerate((.02, .14, .28, .42, .56, .70, .84, .97)):
            o.paste(m.frame(m.DUR * p).convert("RGB").resize((162, 288), Image.LANCZOS), (162 * i, 0))
        return k, o, f"{m.DUR:.1f}"
    except Exception:
        return k, o, "FAILED " + traceback.format_exc()[-500:]


if __name__ == "__main__":
    a = sys.argv[1:]
    with get_context("fork").Pool(2, maxtasksperchild=1) as p:
        R = p.map(one, a, 1)
    g = Image.new("RGB", (8 * 162, 288 * len(a)))
    for j, (k, o, s) in enumerate(R):
        g.paste(o, (0, 288 * j))
        print(k, s)
    g.save("out/grid.jpg", quality=80)
