"""FastAPI service: upload audio, get back a transcript + summary."""

from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile

from .pipeline import process
from .transcribe import WhisperTranscriber

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Construct the transcriber once; the model loads lazily on first request.
    state["transcriber"] = WhisperTranscriber()
    yield
    state.clear()


app = FastAPI(title="local-transcribe-summarize", version="1.0.0", lifespan=lifespan)


@app.post("/api/process")
async def process_endpoint(file: UploadFile) -> dict:
    suffix = Path(file.filename or "audio").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        result = process(tmp.name, transcriber=state["transcriber"])
    return result.as_dict()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
