"""Turn the caller script into 16 kHz WAVs with macOS `say` (free, offline).

Usage:  uv run python scripts/eval/make_audio.py

Writes eval_audio/<call>-<n>.wav (ignored by git, like all *.wav). Only
missing or changed lines are regenerated: the text and voice are hashed
into the file name, so editing a line can never reuse stale audio.
"""

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/eval/calls.json"
OUT = ROOT / "eval_audio"


def audio_path(call: str, n: int, voice: str, text: str) -> pathlib.Path:
    digest = hashlib.sha1(f"{voice}|{text}".encode()).hexdigest()[:8]
    return OUT / f"{call}-{n}-{digest}.wav"


def main() -> None:
    if sys.platform != "darwin":
        sys.exit("needs macOS `say`")
    OUT.mkdir(exist_ok=True)
    made = 0
    for call in json.loads(SCRIPT.read_text())["calls"]:
        for n, turn in enumerate(call["turns"], start=1):
            path = audio_path(call["name"], n, call["voice"], turn["say"])
            if path.exists():
                continue
            # A list of arguments, no shell: the text can't run anything.
            subprocess.run(["say", "-v", call["voice"], "-o", str(path),
                            "--data-format=LEI16@16000", turn["say"]], check=True)
            made += 1
    print(f"{made} made, audio in {OUT}")


if __name__ == "__main__":
    main()
