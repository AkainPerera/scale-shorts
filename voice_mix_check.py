import sys
from faster_whisper import WhisperModel
m = WhisperModel("small", device="cpu", compute_type="int8", download_root="/data/models", local_files_only=True)
for k in sys.argv[1:]:
    print(k, "|", " ".join(x.text.strip() for x in m.transcribe(f"out/v3/{k}.mp4", language="en", beam_size=3)[0]))
