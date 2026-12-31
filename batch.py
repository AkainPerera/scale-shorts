"""batch.py - renders one data-driven topic.  python batch.py <key> render [workers] | sheet [n frames]"""
import os
import sys

if __name__ == "__main__" and len(sys.argv) > 1:
    os.environ["VID"] = sys.argv.pop(1)

import engine as E
import styles

try:
    import topics
except ModuleNotFoundError:
    import topics_example as topics

T = topics.BY[os.environ["VID"]]
S = styles.STYLES[T["s"]](T)
DUR, EVENTS, CHORDS, frame, BPM = S.DUR, S.EVENTS, S.CHORDS, S.frame, T.get("bpm", 96)
EXTRA, MUSIC = getattr(S, "EXTRA", None), getattr(S, "MUSIC", 1.0)

if __name__ == "__main__":
    E.main(os.environ["VID"], sys.modules["__main__"], "batch")
