"""Offline tests with a fake transcriber + fake summariser — no Whisper model,
no Ollama, no audio file needed."""

from app.pipeline import process
from app.summarize import Summary, build_prompt, parse_summary
from app.transcribe import Segment, Transcript, join_segments


class FakeTranscriber:
    def __init__(self, transcript: Transcript):
        self._t = transcript

    def transcribe(self, audio_path: str) -> Transcript:
        return self._t


def test_join_segments_trims_and_skips_blanks():
    segs = [Segment(0, 1, " hello "), Segment(1, 2, ""), Segment(2, 3, "world")]
    assert join_segments(segs) == "hello world"


def test_build_prompt_includes_transcript():
    assert "the meeting notes" in build_prompt("the meeting notes")


def test_parse_summary_json():
    s = parse_summary('{"summary":"did x","key_points":["a","b"],"action_items":["ship it"]}')
    assert s.summary == "did x"
    assert s.key_points == ["a", "b"]
    assert s.action_items == ["ship it"]


def test_parse_summary_fallback_to_plain_text():
    s = parse_summary("just a plain summary, no json")
    assert s.summary == "just a plain summary, no json"
    assert s.key_points == []


def test_parse_summary_tolerates_surrounding_prose():
    s = parse_summary('Here you go:\n{"summary":"ok","key_points":[],"action_items":[]}\nThanks!')
    assert s.summary == "ok"


def test_process_pipeline_with_fakes():
    transcript = Transcript(
        text="we will ship the release on friday and email the customer",
        segments=[Segment(0.0, 3.0, "we will ship the release on friday and email the customer")],
        language="en",
    )
    fake_summary = Summary(summary="Ship Friday.", key_points=["release friday"], action_items=["email customer"])
    result = process("ignored.wav", transcriber=FakeTranscriber(transcript), summarize_fn=lambda _t: fake_summary)

    d = result.as_dict()
    assert d["language"] == "en"
    assert "ship the release" in d["transcript"]
    assert d["summary"]["action_items"] == ["email customer"]
    assert len(d["segments"]) == 1
