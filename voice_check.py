"""voice_check.py key... : transcribes synthesized voice/*.wav files with Faster-Whisper for pronunciation QC."""
import sys
from faster_whisper import WhisperModel

try:
    import scripts_vo as S
except ModuleNotFoundError:
    import scripts_example as S

m = WhisperModel("small", device="cpu", compute_type="int8", download_root="/data/models", local_files_only=True)
for k in sys.argv[1:]:
    for n, l in S.S[k]:
        r = " ".join(x.text.strip() for x in m.transcribe(f"voice/{k}/{n}.wav", language="en", beam_size=3)[0])
        print(f"{k:13} {S.shown(l)}\n{'':10}->  {r}")
