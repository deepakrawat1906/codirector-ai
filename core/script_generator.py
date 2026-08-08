"""Ollama-backed script generation engine (Phase 1).

Expands a short creator idea into a validated :class:`~core.schema.Script`
via the local Ollama REST API. If Ollama is offline, misconfigured or returns
invalid JSON, the engine degrades gracefully to a deterministic mock script so
the Streamlit UI always has something to render (per PROJECT_SPEC.md directive 3).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests
import yaml
from pydantic import ValidationError

from core.schema import Script, ScriptSection, VideoType

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
EDITING_PROFILES_PATH = CONFIG_DIR / "editing_profiles.yaml"

DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.environ.get("OLLAMA_SCRIPT_MODEL", "mistral")

# Short-form formats have no room for a 5-section arc; keep it tight.
_SECTION_LENGTHS: dict[VideoType, list[float]] = {
    "shorts_1_2min": [8.0, 10.0, 18.0, 12.0, 10.0],
    "vlog_10_15min": [30.0, 60.0, 180.0, 90.0, 45.0],
    "cinematic": [25.0, 50.0, 160.0, 80.0, 40.0],
}


def load_editing_profiles() -> dict:
    """Load ``config/editing_profiles.yaml`` into a nested dict."""
    with EDITING_PROFILES_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("profiles", {})


def get_profile(profile_key: str) -> dict:
    """Return one profile dict, falling back to the ``default: true`` profile."""
    profiles = load_editing_profiles()
    if profile_key in profiles:
        return profiles[profile_key]
    for profile in profiles.values():
        if profile.get("default"):
            return profile
    return {}


def get_profile_names() -> list[str]:
    """Return available profile keys in YAML order."""
    return list(load_editing_profiles().keys())


def default_profile_key() -> str:
    """Return the key of the profile flagged ``default: true`` (or first)."""
    profiles = load_editing_profiles()
    for key, profile in profiles.items():
        if profile.get("default"):
            return key
    return next(iter(profiles)) if profiles else "cinematic"


def _pacing_summary(profile: dict) -> str:
    pacing = profile.get("pacing", {})
    strategy = profile.get("cut_strategy", {})
    parts = [
        f"mode={pacing.get('mode', 'moderate')}",
        f"target duration {profile.get('description', '')}".strip(),
    ]
    if pacing.get("min_clip_sec"):
        parts.append(f"clip range {pacing['min_clip_sec']}–{pacing['max_clip_sec']}s")
    if strategy.get("jump_cuts"):
        parts.append("jump cuts allowed")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Mock fallback
# ---------------------------------------------------------------------------

def generate_mock_script(idea: str, video_type: VideoType, profile_key: str = "") -> Script:
    """Deterministic, offline script used when Ollama is unavailable.

    Uses a fixed 5-section narrative arc (hook → intro → body → climax → outro)
    scaled to the requested video type. The idea text is woven into every section
    so the preview feels real even without an LLM.
    """
    idea_clean = idea.strip() or "a spontaneous day out that took an unexpected turn"
    idea_clean = idea_clean.removesuffix(".")

    profile = get_profile(profile_key) if profile_key else {}
    display = profile.get("display_name", "Cinematic")
    lengths = _SECTION_LENGTHS.get(video_type, _SECTION_LENGTHS["vlog_10_15min"])

    titles = {
        "hook": "The Cold Open",
        "intro": "Setting The Scene",
        "body": "The Main Build",
        "climax": "The Turning Point",
        "outro": "Payoff & CTA",
    }
    emotional_beats = {
        "hook": "intrigue / curiosity",
        "intro": "grounded / warm",
        "body": "buildup / momentum",
        "climax": "tension / revelation",
        "outro": "relief / call to action",
    }
    b_roll = {
        "hook": [
            "fast-cut close-up of the first surprise moment",
            "location establishing shot with punchy text overlay",
            "shaky handheld reaction clip",
        ],
        "intro": [
            "walking / travel transition shot",
            "wide establishing shot of the setting",
            "detail macro shots (hands, props, signs)",
        ],
        "body": [
            "timelapse of the main activity",
            "interview or guest reaction b-roll",
            "close-ups of key objects/actions",
            "screen recording or process overlay",
        ],
        "climax": [
            "slow-motion replay of the pivotal moment",
            "dramatic zoom on the reaction",
            "silence-stripped music swell under the reveal",
        ],
        "outro": [
            "wrap-around shot with recap thumbnails",
            "bloopers or behind-the-scenes cut",
            "end card with channel subscribe call",
        ],
    }

    spoken = {
        "hook": (
            f"I did not expect {idea_clean} to go the way it did — but by the "
            f"end of this video you're going to understand exactly why I can't "
            f"stop thinking about it."
        ),
        "intro": (
            f"Okay, quick context. The plan was simple: {idea_clean}. Here's "
            f"the setup you need before we dive into what actually happened."
        ),
        "body": (
            "Now here's where things started to escalate. The moment we got "
            "into the thick of it, every expectation I had went out the window. "
            "I'll walk you through the biggest moments step by step, so you can "
            "see how it all unfolded in real time."
        ),
        "climax": (
            f"And then came the turning point. This is the moment that changed "
            f"everything — the part that makes {idea_clean} a story worth telling. "
            f"Pay attention here, because the payoff is coming."
        ),
        "outro": (
            f"So that's the full story of {idea_clean}. If this resonated with "
            f"you at all, drop a comment below and tell me about your own version "
            f"of this moment. Don't forget to subscribe for the next adventure."
        ),
    }

    sections: list[ScriptSection] = []
    for i, (section_type, title) in enumerate(titles.items()):
        sections.append(
            ScriptSection(
                section_type=section_type,  # type: ignore[arg-type]
                title=title,
                spoken_text=spoken[section_type],
                estimated_duration_sec=lengths[i],
                b_roll_suggestions=b_roll[section_type],
                emotional_beat=emotional_beats[section_type],
            )
        )

    full_text = "\n\n".join(
        f"[{sec.section_type.upper()}] {sec.title}\n{sec.spoken_text}"
        for sec in sections
    )

    return Script(
        title=f"{idea_clean.title()} — A CoDirector Mock ({display})",
        target_video_type=video_type,
        sections=sections,
        full_text=full_text,
    )


# ---------------------------------------------------------------------------
# Ollama client + generation
# ---------------------------------------------------------------------------

class ScriptGenerator:
    """Minimal, resilient client for Ollama ``/api/generate`` (Phase 3 expands it)."""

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
        """Best-effort ``POST /api/pull`` so first-run can fetch ``mistral``."""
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

    def generate_script(
        self,
        idea: str,
        video_type: VideoType = "vlog_10_15min",
        profile_key: str = "",
    ) -> Script:
        """Generate a script via Ollama, transparently falling back to mock data.

        Falls back to :func:`generate_mock_script` when Ollama is offline or the
        response fails Pydantic validation. Any real error is reported through
        :attr:`last_error` so the UI can surface it.
        """
        self.last_error: str | None = None
        from models.prompt_templates import (
            SCRIPT_GENERATION_SYSTEM_PROMPT,
            build_script_generation_prompt,
        )

        if not self.is_available():
            self.last_error = (
                f"Ollama is offline at {self.host}. Using mock script data."
            )
            return generate_mock_script(idea, video_type, profile_key)

        profile = get_profile(profile_key)
        profile_name = profile.get("display_name", profile_key or "Cinematic")
        prompt = build_script_generation_prompt(
            idea=idea,
            video_type=video_type,
            profile_name=profile_name,
            pacing_summary=_pacing_summary(profile),
        )

        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "system": SCRIPT_GENERATION_SYSTEM_PROMPT,
                "stream": False,
                "format": "json",
            }
            resp = self.session.post(f"{self.host}/api/generate", json=payload)
            resp.raise_for_status()

            raw = resp.json().get("response", "")
            data = _extract_json_object(raw)
            script = Script.model_validate(data)
            return script
        except (requests.RequestException, json.JSONDecodeError, ValidationError) as exc:
            self.last_error = f"Ollama returned invalid output ({exc}). Using mock data."
            return generate_mock_script(idea, video_type, profile_key)


def _extract_json_object(raw: str) -> dict:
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


def strip_idea(idea: str) -> str:
    """Normalize a raw idea for use in titles / URLs."""
    return re.sub(r"\s+", " ", idea).strip()
