"""Core Pydantic schemas shared across the CoDirector AI stack.

Every boundary between the Streamlit UI, LLM engines, ML models and FFmpeg
uses these models so data is validated at the edges. See PROJECT_SPEC.md
("Data Schemas") for the canonical definitions.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------

SectionType = Literal["hook", "intro", "body", "climax", "outro"]
VideoType = Literal["vlog_10_15min", "shorts_1_2min", "cinematic"]


class ScriptSection(BaseModel):
    """One chapter/beat of a generated script."""

    section_type: SectionType
    title: str
    spoken_text: str
    estimated_duration_sec: float = Field(ge=0, description="Approximate speaking time for this section")
    b_roll_suggestions: list[str] = Field(
        default_factory=list,
        description="B-roll / overlay footage ideas to cut over this section",
    )
    emotional_beat: str = Field(default="", description="Emotional tone to hit (e.g. 'nervous', 'relief')")


class Script(BaseModel):
    """A full structured vlog / short-form script."""

    title: str
    target_video_type: VideoType
    sections: list[ScriptSection]
    full_text: str = Field(default="", description="Raw, copy-pasteable narration of every section")


# ---------------------------------------------------------------------------
# Editing / captions
# ---------------------------------------------------------------------------


class Caption(BaseModel):
    """A timed caption placed on the frame."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str
    x_pos: str = Field(default="center", description="left/center/right")
    y_pos: str = Field(default="bottom_safe", description="Auto-adjusted via MediaPipe face position")
    style_preset: str = Field(default="cinematic")

    @field_validator("end")
    @classmethod
    def end_after_start(cls, value: float, info) -> float:
        """Guard against inverted caption timing."""
        start = info.data.get("start")
        if start is not None and value <= start:
            raise ValueError(f"caption end ({value}) must be > start ({start})")
        return value


CutAction = Literal["keep", "cut", "speed_up", "zoom_in"]


class CutSegment(BaseModel):
    """A single clip decision within an EditPlan timeline."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    action: CutAction
    speed_factor: float = Field(default=1.0, ge=0.25, le=4.0, description=">1 fast, <1 slow motion")
    caption: Caption | None = None
    reasoning: str = Field(default="", description="Why the engine chose this action")
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("end")
    @classmethod
    def end_after_start(cls, value: float, info) -> float:
        start = info.data.get("start")
        if start is not None and value <= start:
            raise ValueError(f"segment end ({value}) must be > start ({start})")
        return value

    @property
    def duration(self) -> float:
        return round(max(self.end - self.start, 0.0), 3)


ExecutionMode = Literal["manual_approval", "fully_automated"]


class EditPlan(BaseModel):
    """Deterministic edit manifest produced by the Ollama decision engine."""

    video_title: str
    target_pacing: str
    timeline: list[CutSegment]
    suggested_music_bpm: int = Field(default=0, ge=0)
    execution_mode: ExecutionMode = Field(default="manual_approval")


# ---------------------------------------------------------------------------
# Job queue
# ---------------------------------------------------------------------------


JobStatus = Literal["pending", "analyzing", "review_ready", "rendering", "completed", "failed"]


class EditJob(BaseModel):
    """A batch render job tracked in data/jobs.json."""

    job_id: str
    video_path: str
    profile: str
    execution_mode: ExecutionMode
    status: JobStatus = Field(default="pending")
    created_at: datetime = Field(default_factory=datetime.now)
    finished_at: datetime | None = None
