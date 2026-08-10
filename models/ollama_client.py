"""Shared Ollama REST client (Phase 3).

A single native HTTP wrapper around Ollama's ``/api/generate`` used by both
the script generator (Phase 1) and the edit-decision engine (Phase 3). All
generation requests demand ``format="json"`` and strict JSON extraction so
responses validate on first parse.

Connectivity methods (``is_available`` / ``list_models`` / ``pull_model``)
never raise. ``generate_json`` raises :class:`OllamaError` on any failure so
callers can catch one exception type and fall back to deterministic data.
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")


class OllamaError(Exception):
    """An Ollama request or JSON-parse failure with a user-facing message."""


def extract_json_object(raw: str) -> dict:
    """Locate the first balanced JSON object inside model output.

    Handles Ollama wrapping the object in code fences or stray prose.
    """
    raw = raw.strip()
    start = raw.find("{")
    if start == -1:
        raise json.JSONDecodeError("no JSON object found", raw, 0)

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(raw[start : i + 1])
    raise json.JSONDecodeError("unbalanced JSON object", raw, start)


class OllamaClient:
    """Minimal, resilient client for Ollama's REST API."""

    def __init__(self, host: str | None = None, model: str | None = None) -> None:
        self.host = (host or DEFAULT_OLLAMA_HOST).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.session = requests.Session()
        self.session.timeout = (2.0, 300.0)  # (connect, read) — generous read for slow CPU LLMs

    # -- connectivity ------------------------------------------------------

    def is_available(self) -> bool:
        """Return True when a reachable Ollama responds to ``GET /api/tags``."""
        try:
            resp = self.session.get(f"{self.host}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return model names currently pulled into Ollama."""
        try:
            resp = self.session.get(f"{self.host}/api/tags", timeout=3.0)
            resp.raise_for_status()
            return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        except requests.RequestException:
            return []

    def pull_model(self, model: str, stream: bool = False) -> bool:
        """Best-effort ``POST /api/pull`` so first-run can fetch a model."""
        try:
            resp = self.session.post(
                f"{self.host}/api/pull",
                json={"name": model, "stream": stream},
                timeout=(3.0, 600.0),
            )
            resp.raise_for_status()
            return True
        except requests.RequestException:
            return False

    # -- generation --------------------------------------------------------

    def generate_json(
        self,
        system: str,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        num_predict: int = 2048,
    ) -> dict:
        """Generate a JSON object via ``/api/generate`` with ``format="json"``.

        Raises:
            OllamaError: on connection failure, HTTP error, or unparseable output.
        """
        payload: dict[str, Any] = {
            "model": model or self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        try:
            resp = self.session.post(f"{self.host}/api/generate", json=payload)
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            if not raw.strip():
                raise json.JSONDecodeError("empty model response", raw, 0)
            return extract_json_object(raw)
        except (requests.RequestException, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama generation failed: {exc}") from exc
