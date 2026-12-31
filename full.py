"""full.py out.jpg key@time ... - full-size frames side by side"""
import sys
from PIL import Image
import styles

try:
    import topics
except ModuleNotFoundError:
    import topics_example as topics

S = Image.new("RGB", (540 * (len(sys.argv) - 2), 960))
for i, a in enumerate(sys.argv[2:]):
    k, t = a.split("@")
    T = topics.BY[k]
    s = styles.STYLES[T["s"]](T)
    S.paste(s.frame(min(float(t), s.DUR - 0.5)).convert("RGB").resize((540, 960), Image.LANCZOS), (540 * i, 0))
S.save(sys.argv[1], quality=88)
