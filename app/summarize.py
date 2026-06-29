"""Summarise a transcript into a TL;DR, key points, and action items with a
local LLM (Ollama by default). The prompt-building and reply-parsing are pure
functions so they can be tested without the model."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

_SYSTEM = (
    "You summarise meeting/voice-note transcripts. Reply with ONLY JSON: "
    '{"summary": "<2-3 sentence TL;DR>", "key_points": ["..."], "action_items": ["..."]}.'
)


@dataclass
class Summary:
    summary: str
    key_points: list[str] = field(default_factory=list)
    action_items: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"summary": self.summary, "key_points": self.key_points, "action_items": self.action_items}


def build_prompt(transcript: str) -> str:
    return f"Summarise this transcript:\n\n{transcript}"


def parse_summary(content: str) -> Summary:
    """Extract the JSON summary, tolerating extra prose around it."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return Summary(
                summary=str(obj.get("summary", "")).strip(),
                key_points=[str(x) for x in obj.get("key_points", []) if str(x).strip()],
                action_items=[str(x) for x in obj.get("action_items", []) if str(x).strip()],
            )
        except (json.JSONDecodeError, ValueError):
            pass
    # Fallback: treat the whole reply as the summary.
    return Summary(summary=content.strip())


def summarize(transcript: str, model: str | None = None, base_url: str | None = None) -> Summary:
    model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    payload = json.dumps({
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": build_prompt(transcript)},
        ],
    }).encode()
    req = urllib.request.Request(f"{base_url}/api/chat", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    return parse_summary(data.get("message", {}).get("content", ""))
