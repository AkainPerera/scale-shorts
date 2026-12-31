"""topics_example.py - minimal example topic catalog showing the schema consumed by batch.py and styles.py.
Create your own local topics.py (gitignored) with L = [...] to batch-render custom comparisons."""

L = [
    {
        "k": "demo_planets",
        "s": "zoom",
        "h": "HOW BIG ARE\nTHE PLANETS?",
        "hs": "TRUE SCALE BY DIAMETER",
        "end": "Jupiter dwarfs the inner worlds",
        "it": [
            ("Mercury", "p:mercury", 4879, "w", "4,879 km", "smallest major planet"),
            ("Earth", "p:earth", 12742, "w", "12,742 km", "home world baseline"),
            ("Neptune", "p:neptune", 49244, "w", "49,244 km", "nearly 4x wider than Earth"),
            ("Jupiter", "p:jupiter", 139820, "w", "139,820 km", "gas giant king"),
        ],
    },
]

BY = {t["k"]: t for t in L}
