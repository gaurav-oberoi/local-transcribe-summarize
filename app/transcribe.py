"""Speech-to-text via faster-whisper, running locally on CPU.

The Transcriber protocol lets the pipeline be tested with a fake, while the real
WhisperTranscriber loads a local Whisper model (no API, model cached after first
use).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    text: str
    segments: list[Segment]
    language: str


class Transcriber(Protocol):
    def transcribe(self, audio_path: str) -> Transcript: ...


def join_segments(segments: list[Segment]) -> str:
    return " ".join(s.text.strip() for s in segments if s.text.strip())


class WhisperTranscriber:
    """faster-whisper backend. Defaults to a small English model for CPU speed."""

    def __init__(self, model_size: str | None = None, device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size or os.getenv("WHISPER_MODEL", "base.en")
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_path: str) -> Transcript:
        model = self._load()
        raw_segments, info = model.transcribe(audio_path)
        segments = [Segment(start=s.start, end=s.end, text=s.text) for s in raw_segments]
        return Transcript(text=join_segments(segments), segments=segments, language=info.language)
