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

StoryBeatStatus = Literal["matched", "off_script", "missing"]


class StoryBeatMatch(BaseModel):
    """An alignment between one script beat and a span of the raw video.

    Produced by the story alignment engine (``core/story_aligner.py``): a beat
    is ``matched`` when transcript speech overlaps its keywords at or above a
    confidence floor, ``off_script`` when the span is speech that belongs to no
    beat (rambling / filler), and ``missing`` when a beat never appears on tape
    (empty span). ``match_confidence`` is a 0–1 keyword-overlap score.
    """

    script_beat_id: str = Field(description="Unique beat id — section_type for scripts, beat_N for outlines")
    video_start: float = Field(default=0.0, ge=0)
    video_end: float = Field(default=0.0, ge=0)
    match_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: StoryBeatStatus = Field(default="missing")
    matched_text: str = Field(default="", description="Transcript text aligned to this beat")

    @property
    def duration(self) -> float:
        return round(max(self.video_end - self.video_start, 0.0), 3)


class EditPlan(BaseModel):
    """Deterministic edit manifest produced by the Ollama decision engine.

    When a user script / outline was supplied, ``user_script``/``story_outline``
    record the story the editor was asked to follow and ``story_matches`` the
    script-beat → raw-video alignments that guided the decisions (Rules A–C).
    """

    video_title: str
    target_pacing: str
    timeline: list[CutSegment]
    suggested_music_bpm: int = Field(default=0, ge=0)
    execution_mode: ExecutionMode = Field(default="manual_approval")
    user_script: Script | None = Field(default=None, description="Structured script that steered the edit")
    story_outline: str | None = Field(default=None, description="Free-text outline when no structured script was used")
    story_matches: list[StoryBeatMatch] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Audio analysis (Phase 2 — Whisper + Librosa)
# ---------------------------------------------------------------------------


class TranscriptSegment(BaseModel):
    """A single timestamped line of speech (word-level timestamps come in Phase 3)."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("end")
    @classmethod
    def end_after_start(cls, value: float, info) -> float:
        start = info.data.get("start")
        if start is not None and value <= start:
            raise ValueError(f"transcript end ({value}) must be > start ({start})")
        return value


class SilenceRegion(BaseModel):
    """A dead-air span the edit engine may choose to cut."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @field_validator("end")
    @classmethod
    def end_after_start(cls, value: float, info) -> float:
        start = info.data.get("start")
        if start is not None and value <= start:
            raise ValueError(f"silence end ({value}) must be > start ({start})")
        return value

    @property
    def duration(self) -> float:
        return round(max(self.end - self.start, 0.0), 3)


class EnergyWindow(BaseModel):
    """A span of elevated audio energy, useful for syncing cuts/b-roll."""

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    peak_rms: float = Field(default=0.0, ge=0.0, le=1.0, description="Normalized peak RMS (0–1)")
    label: str = Field(default="high_energy")


class AudioAnalysis(BaseModel):
    """Aggregated output of the Phase 2 analysis pipeline (audio only)."""

    video_title: str
    duration_sec: float = Field(default=0.0, ge=0)
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    silence_regions: list[SilenceRegion] = Field(default_factory=list)
    high_energy_windows: list[EnergyWindow] = Field(default_factory=list)
    bpm: float = Field(default=0.0, ge=0)
    beats: list[float] = Field(default_factory=list, description="Beat timestamps in seconds")
    downbeats: list[float] = Field(default_factory=list, description="Measure downbeats in seconds")
    source: str = Field(default="mock", description="'real' when Whisper/Librosa ran, 'mock' on fallback")


# ---------------------------------------------------------------------------
# Vision analysis (Phase 5 — scenes, quality, CLIP/YOLO)
# ---------------------------------------------------------------------------


class QualityMetrics(BaseModel):
    """OpenCV-derived quality scores for one time span of the video.

    ``blur_score`` is the variance of the Laplacian (higher = sharper),
    ``shake_score`` the mean frame-to-frame motion (higher = shakier), and
    ``exposure_score`` a 0–1 score where 0.5 is an ideal exposure.
    """

    start: float = Field(ge=0)
    end: float = Field(gt=0)
    blur_score: float = Field(default=0.0, ge=0)
    shake_score: float = Field(default=0.0, ge=0)
    exposure_score: float = Field(default=0.0, ge=0, le=1)
    is_blurry: bool = Field(default=False)
    has_shake: bool = Field(default=False)
    exposure_bad: bool = Field(default=False)

    @property
    def flags(self) -> list[str]:
        """Human-readable flag names for display / prompt injection."""
        return [name for name, on in (("blurry", self.is_blurry), ("shaky", self.has_shake), ("exposure", self.exposure_bad)) if on]


class VisionAnalysis(BaseModel):
    """Combined Phase 5 visual enrichment for one video.

    ``scene_boundaries`` are shot cut points (PySceneDetect or a deterministic
    fallback), ``scene_tags`` CLIP zero-shot frame labels, ``objects`` YOLOv8
    class labels, and ``quality`` per-span OpenCV metrics.
    """

    video_title: str
    duration_sec: float = Field(default=0.0, ge=0)
    scene_boundaries: list[float] = Field(default_factory=list, description="Shot cut points in seconds")
    scene_tags: list[str] = Field(default_factory=list, description="CLIP zero-shot tags for sampled frames")
    objects: list[str] = Field(default_factory=list, description="YOLOv8 object class labels")
    quality: list[QualityMetrics] = Field(default_factory=list)
    source: str = Field(default="vision", description="'real' when models ran, 'mock' on fallback")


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
    output_path: str | None = Field(default=None, description="Rendered file when the job completes")
    error: str | None = Field(default=None, description="Failure detail when the job fails")


class FeedbackEntry(BaseModel):
    """One logged manual override of an AI cut decision (Phase 6).

    Stored in data/feedback.json and summarized into prompt rules so the Ollama
    edit engine learns which of its decisions the user rejects.
    """

    type: Literal["override", "accept"] = Field(default="override")
    video_title: str
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    original_action: CutAction
    new_action: CutAction
    original_speed: float = Field(default=1.0, ge=0.25, le=4.0)
    new_speed: float = Field(default=1.0, ge=0.25, le=4.0)
    reasoning: str = Field(default="", description="The AI's stated reason for the overridden segment")
    profile: str = Field(default="")
    created_at: datetime = Field(default_factory=datetime.now)
