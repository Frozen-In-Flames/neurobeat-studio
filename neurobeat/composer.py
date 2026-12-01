"""Neural composer: a local instruct model behind one adapter, with a
validated schema and a deterministic fallback.

Best-way choice, recorded in the name sheet: the article names
Mistral-7B-Instruct-v0.1. A local instruct model already runs in this
workspace (Qwen2.5-3B-Instruct via llama.cpp, used by the survey-to-book
engine), which is free, offline, and already installed. v1 defaults to
the llama.cpp adapter and uses the deterministic fallback composer
whenever parsing fails or no model is reachable. Downloading Mistral-7B
is a later option, not a v1 requirement.

The adapter talks to a llama.cpp server's OpenAI-compatible endpoint
over stdlib urllib. No model weights are vendored here.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

from neurobeat.midi_json import MidiStructureError, fallback_compose, validate_structure

logger = logging.getLogger("neurobeat.composer")

DEFAULT_LLAMA_URL = os.environ.get(
    "NEUROBEAT_LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions"
)
DEFAULT_TIMEOUT_S = 30
DEFAULT_MAX_TOKENS = 512


def build_prompt(prompt: str, style: str, duration_seconds: float) -> str:
    return (
        "You are a music composition assistant. Write a MIDI structure as "
        "a single JSON object with these exact keys: tempo (integer BPM, "
        "60 to 180), time_signature (two integers, for example [4, 4]), "
        "duration_seconds (number), tracks (a list of tracks; each track "
        "has name, program (0-127), and notes; each note has pitch "
        "(0-127), start (seconds), duration (seconds), velocity (0-127)). "
        f"Compose a {style} piece titled {prompt!r} lasting about "
        f"{duration_seconds} seconds. Reply with JSON only, no prose."
    )


def extract_json(text: str) -> dict:
    """Extract the first JSON object from a model reply."""
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise MidiStructureError("no JSON object found in model reply")
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise MidiStructureError(f"model reply is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MidiStructureError("model reply JSON is not an object")
    return parsed


class LlamaCppAdapter:
    """Adapter for a local llama.cpp server (OpenAI-compatible endpoint)."""

    def __init__(self, url: str = DEFAULT_LLAMA_URL, timeout_s: int = DEFAULT_TIMEOUT_S):
        self.url = url
        self.timeout_s = timeout_s

    def complete(self, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        payload = json.dumps(
            {
                "model": "local-instruct",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.2,
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
            raise ConnectionError(f"llama.cpp server unreachable at {self.url}: {exc}") from exc
        choices = body.get("choices", [])
        if not choices:
            raise ValueError("llama.cpp server returned no choices")
        return choices[0]["message"]["content"]


class Composer:
    """Prompt to validated MIDI structure, with deterministic fallback.

    `compose` returns (structure, source, note) where source is "model"
    or "fallback" and the note records what happened, so the demo
    report can say honestly which path produced the MIDI.
    """

    def __init__(self, adapter: LlamaCppAdapter | None = None, use_model: bool = True):
        self.adapter = adapter or LlamaCppAdapter()
        self.use_model = use_model

    def compose(
        self, prompt: str, style: str, duration_seconds: float
    ) -> tuple[dict, str, str]:
        if not self.use_model:
            structure = fallback_compose(prompt, style, duration_seconds)
            return structure, "fallback", "model path disabled by flag; deterministic fallback used"
        try:
            reply = self.adapter.complete(build_prompt(prompt, style, duration_seconds))
            parsed = extract_json(reply)
            parsed.setdefault("title", prompt)
            parsed.setdefault("style", style)
            structure = validate_structure(parsed)
            return structure, "model", "local instruct model produced a valid MIDI structure"
        except Exception as exc:  # model failure is expected; fall back, do not crash
            logger.warning("model composer failed (%s); using deterministic fallback", exc)
            structure = fallback_compose(prompt, style, duration_seconds)
            return structure, "fallback", f"model path failed ({exc}); deterministic fallback used"
