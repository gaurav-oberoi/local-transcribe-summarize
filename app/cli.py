"""CLI: transcribe an audio file and print the transcript + summary."""

from __future__ import annotations

import json
import sys

from .pipeline import process


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python -m app.cli <audio-file>")
    audio = sys.argv[1]

    print(f"Transcribing {audio} (loads a local Whisper model) ...", file=sys.stderr)
    result = process(audio)

    print("\n--- transcript ---")
    print(result.transcript.text)
    print("\n--- summary ---")
    print(json.dumps(result.summary.as_dict(), indent=2))


if __name__ == "__main__":
    main()
