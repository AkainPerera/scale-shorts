"""scripts_example.py - minimal example voiced script schema for scene.py, tts_make.py, and voice_check.py.
Create your own local scripts_all.py / scripts_vo.py (gitignored) for custom narration pipelines."""
import re


def spoken(line):
    return re.sub(r"\{([^|}]*)\|([^}]*)\}", r"\2", line)


def shown(line):
    return re.sub(r"\{([^|}]*)\|([^}]*)\}", r"\1", line)


# Voiced topic metadata (used by scene.py & vstyles.py)
A = {
    "demo_planets": {
        "card": "PLANET SCALE",
        "music": "dark",
    },
}

# TTS line script map (used by tts_make.py & voice_check.py)
S = {
    "demo_planets": [
        ("hook", "Mercury looks large until it sits beside Earth."),
        ("0", "Mercury is {4,879 km|four thousand eight hundred seventy nine kilometers} across."),
        ("1", "Earth measures {12,742 km|twelve thousand seven hundred forty two kilometers} wide."),
        ("2", "Neptune expands to {49,244 km|forty nine thousand two hundred forty four kilometers}."),
        ("loop", "And Jupiter reaches {139,820 km|one hundred thirty nine thousand eight hundred twenty kilometers}."),
    ],
}
