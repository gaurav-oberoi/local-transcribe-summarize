"""Glue: audio file → transcript → summary. The transcriber and summariser are
injected so the orchestration is testable with fakes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .summarize import Summary, summarize
from .transcribe import Transcriber, Transcript, WhisperTranscriber

SummarizeFn = Callable[[str], Summary]


@dataclass
class Result:
    transcript: Transcript
    summary: Summary

    def as_dict(self) -> dict:
        return {
            "language": self.transcript.language,
            "transcript": self.transcript.text,
            "segments": [
                {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                for s in self.transcript.segments
            ],
            "summary": self.summary.as_dict(),
        }


def process(
    audio_path: str,
    transcriber: Transcriber | None = None,
    summarize_fn: SummarizeFn | None = None,
) -> Result:
    transcriber = transcriber or WhisperTranscriber()
    summarize_fn = summarize_fn or summarize
    transcript = transcriber.transcribe(audio_path)
    summary = summarize_fn(transcript.text)
    return Result(transcript=transcript, summary=summary)
