"""Ollama-backed script generation engine (Phase 1).

Expands a short creator idea into a validated :class:`~core.schema.Script`
via the local Ollama REST API. If Ollama is offline, misconfigured or returns
invalid JSON, the engine degrades gracefully to a deterministic mock script so
the Streamlit UI always has something to render (per PROJECT_SPEC.md directive 3).

Profile loading and the HTTP client live in :mod:`core.profiles` and
:mod:`models.ollama_client` respectively (shared with the Phase 3 edit engine).
"""

from __future__ import annotations

import os
import re

from pydantic import ValidationError

from core.profiles import (
    get_profile,
    pacing_summary,
)
from core.schema import Script, ScriptSection, VideoType
from models.ollama_client import OllamaClient, OllamaError

DEFAULT_SCRIPT_MODEL = os.environ.get("OLLAMA_SCRIPT_MODEL", "mistral")

# Short-form formats have no room for a 5-section arc; keep it tight.
_SECTION_LENGTHS: dict[VideoType, list[float]] = {
    "shorts_1_2min": [8.0, 10.0, 18.0, 12.0, 10.0],
    "vlog_10_15min": [30.0, 60.0, 180.0, 90.0, 45.0],
    "cinematic": [25.0, 50.0, 160.0, 80.0, 40.0],
}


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
# Script generation (wraps the shared Ollama client)
# ---------------------------------------------------------------------------

class ScriptGenerator:
    """Thin facade over :class:`~models.ollama_client.OllamaClient` for scripts.

    Keeps the same public API used since Phase 1 (``is_available``,
    ``list_models``, ``generate_script``, ``host``, ``last_error``) so the UI
    and tests are untouched while the HTTP layer is shared with the edit engine.
    """

    def __init__(self, host: str | None = None, model: str | None = None) -> None:
        self._client = OllamaClient(host=host, model=model or DEFAULT_SCRIPT_MODEL)
        self.host = self._client.host
        self.model = self._client.model
        self.last_error: str | None = None

    # -- connectivity (delegated) ------------------------------------------

    def is_available(self) -> bool:
        return self._client.is_available()

    def list_models(self) -> list[str]:
        return self._client.list_models()

    def pull_model(self, model: str, stream: bool = False) -> bool:
        return self._client.pull_model(model, stream=stream)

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
        self.last_error = None
        from models.prompt_templates import (
            SCRIPT_GENERATION_SYSTEM_PROMPT,
            build_script_generation_prompt,
        )

        if not self._client.is_available():
            self.last_error = f"Ollama is offline at {self.host}. Using mock script data."
            return generate_mock_script(idea, video_type, profile_key)

        profile = get_profile(profile_key)
        profile_name = profile.get("display_name", profile_key or "Cinematic")
        prompt = build_script_generation_prompt(
            idea=idea,
            video_type=video_type,
            profile_name=profile_name,
            pacing_summary=pacing_summary(profile),
        )

        try:
            data = self._client.generate_json(
                system=SCRIPT_GENERATION_SYSTEM_PROMPT,
                prompt=prompt,
                model=self.model,
            )
            return Script.model_validate(data)
        except (OllamaError, ValidationError) as exc:
            self.last_error = f"Ollama returned invalid output ({exc}). Using mock data."
            return generate_mock_script(idea, video_type, profile_key)


def strip_idea(idea: str) -> str:
    """Normalize a raw idea for use in titles / URLs."""
    return re.sub(r"\s+", " ", idea).strip()
