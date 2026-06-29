# local-transcribe-summarize

Drop in an audio file (a meeting recording, a voice note) and get back a **transcript** plus a
structured **summary** — TL;DR, key points, and action items. Speech-to-text runs locally with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper); the summary comes from a local LLM. No
audio ever leaves your machine, no API key.

![whisper](https://img.shields.io/badge/faster--whisper-local-1c3c3c) ![python](https://img.shields.io/badge/python-3.10%2B-blue)

```
$ python -m app.cli meeting.wav
--- transcript ---
Hi team, quick update. We finished the API migration and it's deployed to staging. ...

--- summary ---
{
  "summary": "API migration is done and on staging; load test and client email pending.",
  "key_points": ["API migration completed and staged", "Load test scheduled"],
  "action_items": ["Priya: run the load test tomorrow", "Email the client about the Friday release"]
}
```

## How it works

- **Transcribe** ([`app/transcribe.py`](app/transcribe.py)) — faster-whisper (CTranslate2) runs a
  local Whisper model on CPU (default `base.en`, `int8`). Returns text + timestamped segments.
- **Summarise** ([`app/summarize.py`](app/summarize.py)) — a local LLM turns the transcript into
  JSON `{summary, key_points, action_items}`; parsing tolerates extra prose.
- **Pipeline** ([`app/pipeline.py`](app/pipeline.py)) — both stages are injected, so the
  orchestration is unit-tested with fakes (no model, no audio).

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # installs faster-whisper

# need an audio file? on macOS you can make one:
say -o note.wav --data-format=LEI16@16000 "this is a quick test voice note"

python -m app.cli note.wav               # CLI
uvicorn app.main:app --reload            # API: POST /api/process (multipart file upload)
```

Config via env: `WHISPER_MODEL` (`tiny.en`/`base.en`/`small`…), `OLLAMA_MODEL`, `OLLAMA_BASE_URL`.
Smaller Whisper models are faster; larger ones are more accurate.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The 6 tests run fully offline with a fake transcriber and fake summariser — segment joining, prompt
building, JSON-summary parsing (incl. fallback + surrounding prose), and the end-to-end pipeline
shape. No Whisper model or Ollama needed in CI.

## Docker

```bash
docker build -t local-transcribe-summarize .   # image includes ffmpeg
docker run --rm -p 8000:8000 --network host \
  -e OLLAMA_BASE_URL=http://localhost:11434 local-transcribe-summarize
```

## License

MIT
