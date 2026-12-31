"""scene.py - loads a voiced data-driven scene or standalone module.
Usage: python scene.py <key> render [workers] | sheet"""
import importlib
import os
import sys
import types


def load(k):
    try:
        import scripts_all
    except ModuleNotFoundError:
        import scripts_example as scripts_all

    if k not in scripts_all.A:
        return importlib.import_module(k)

    import vstyles
    try:
        import topics
    except ModuleNotFoundError:
        import topics_example as topics

    a = scripts_all.A[k]
    T = dict(topics.BY[k]) | a | dict(k=k)
    ch = T.get("icons", {})
    n = dict(journey=3, clock=5).get(T["s"], 1)
    T["it"] = [tuple(x[:n]) + (ch[i],) + tuple(x[n + 1:]) if i in ch else x for i, x in enumerate(T["it"])]
    s = vstyles.STYLES[T["s"]](T)
    return types.SimpleNamespace(DUR=s.DUR, EVENTS=s.EVENTS, CHORDS=s.CHORDS, frame=s.frame, V=s.V, EXTRA=s.EXTRA, SFX=s.SFX, MUSIC=1.0, BPM=96, S=s)


if __name__ == "__main__" and len(sys.argv) > 1:
    os.environ["VID"] = sys.argv.pop(1)
if os.environ.get("VID") and __name__ in ("__main__", "scene"):
    if __name__ == "scene" or len(sys.argv) > 1:
        globals().update({n: v for n, v in vars(load(os.environ["VID"])).items() if n != "S"})
if __name__ == "__main__":
    import engine as E
    E.main(os.environ["VID"], sys.modules["__main__"], "scene")
