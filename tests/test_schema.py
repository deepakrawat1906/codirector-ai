"""Unit tests for the core Pydantic schemas."""

import json

import pytest
from pydantic import ValidationError

from core.schema import (
    AudioAnalysis,
    Caption,
    CutSegment,
    EditJob,
    EditPlan,
    EnergyWindow,
    Script,
    ScriptSection,
    SilenceRegion,
    StoryBeatMatch,
    TranscriptSegment,
)


def _sample_section(**overrides) -> ScriptSection:
    data = {
        "section_type": "hook",
        "title": "The Cold Open",
        "spoken_text": "Hello world!",
        "estimated_duration_sec": 10.0,
        "b_roll_suggestions": ["establishing shot"],
        "emotional_beat": "curiosity",
    }
    data.update(overrides)
    return ScriptSection(**data)


def test_script_section_roundtrip():
    section = _sample_section()
    assert section.section_type == "hook"
    assert section.estimated_duration_sec == 10.0
    assert "establishing shot" in section.b_roll_suggestions


def test_script_section_rejects_bad_type():
    with pytest.raises(ValidationError):
        _sample_section(section_type="teaser")  # not in allowed literal


def test_script_builds():
    script = Script(
        title="My Vlog",
        target_video_type="vlog_10_15min",
        sections=[_sample_section()],
        full_text="Hello world!",
    )
    assert len(script.sections) == 1
    assert script.model_dump()["target_video_type"] == "vlog_10_15min"


def test_script_serializes_to_json():
    script = Script(
        title="Short",
        target_video_type="shorts_1_2min",
        sections=[_sample_section()],
    )
    payload = json.loads(script.model_dump_json())
    assert payload["title"] == "Short"
    assert payload["target_video_type"] == "shorts_1_2min"
    assert len(payload["sections"]) == 1


def test_caption_requires_end_after_start():
    with pytest.raises(ValidationError):
        Caption(start=10.0, end=5.0, text="bad timing")


def test_cut_segment_defaults():
    seg = CutSegment(start=0.0, end=4.0, action="keep", reasoning="ok")
    assert seg.speed_factor == 1.0
    assert seg.confidence_score == 1.0
    assert seg.duration == 4.0


def test_cut_segment_rejects_inverted_range():
    with pytest.raises(ValidationError):
        CutSegment(start=6.0, end=2.0, action="cut")


def test_cut_segment_rejects_bad_speed():
    with pytest.raises(ValidationError):
        CutSegment(start=0.0, end=4.0, action="speed_up", speed_factor=9.0)


def test_edit_plan_default_execution_mode():
    plan = EditPlan(
        video_title="clip.mp4",
        target_pacing="moderate",
        timeline=[
            CutSegment(start=0.0, end=4.0, action="keep"),
        ],
    )
    assert plan.execution_mode == "manual_approval"
    assert plan.suggested_music_bpm == 0


def test_story_beat_match_defaults_and_status():
    match = StoryBeatMatch(script_beat_id="hook", video_start=1.0, video_end=5.0, match_confidence=0.9, status="matched")
    assert match.duration == 4.0
    assert match.matched_text == ""
    missing = StoryBeatMatch(script_beat_id="outro", status="missing")
    assert missing.video_end == 0.0 and missing.duration == 0.0
    with pytest.raises(ValidationError):
        StoryBeatMatch(script_beat_id="x", status="mismatched")  # not a valid literal


def test_edit_plan_accepts_story_fields():
    script = Script(
        title="My Vlog",
        target_video_type="vlog_10_15min",
        sections=[_sample_section()],
    )
    match = StoryBeatMatch(script_beat_id="hook", video_start=0.0, video_end=4.0, status="matched")
    plan = EditPlan(
        video_title="clip.mp4",
        target_pacing="moderate",
        timeline=[CutSegment(start=0.0, end=4.0, action="keep")],
        user_script=script,
        story_outline="custom outline",
        story_matches=[match],
    )
    assert plan.user_script == script
    assert plan.story_outline == "custom outline"
    assert plan.story_matches == [match]
    payload = json.loads(plan.model_dump_json())
    assert payload["user_script"]["title"] == "My Vlog"
    assert payload["story_matches"][0]["script_beat_id"] == "hook"


def test_edit_job_status_lifecycle():
    job = EditJob(
        job_id="job-001",
        video_path="temp/a.mp4",
        profile="cinematic",
        execution_mode="fully_automated",
    )
    assert job.status == "pending"
    assert job.finished_at is None
    job = job.model_copy(update={"status": "completed"})
    assert job.status == "completed"


# ---------------------------------------------------------------------------
# Audio analysis models (Phase 2)
# ---------------------------------------------------------------------------


def test_transcript_segment_requires_end_after_start():
    with pytest.raises(ValidationError):
        TranscriptSegment(start=5.0, end=2.0, text="bad")


def test_silence_region_duration_property():
    region = SilenceRegion(start=1.0, end=3.5)
    assert region.duration == 2.5
    with pytest.raises(ValidationError):
        SilenceRegion(start=3.0, end=1.0)


def test_energy_window_defaults_and_bounds():
    window = EnergyWindow(start=0.0, end=2.0)
    assert window.peak_rms == 0.0
    assert window.label == "high_energy"
    with pytest.raises(ValidationError):
        EnergyWindow(start=0.0, end=2.0, peak_rms=1.5)  # > 1.0


def test_audio_analysis_aggregates():
    analysis = AudioAnalysis(
        video_title="clip.mp4",
        duration_sec=10.0,
        transcript=[TranscriptSegment(start=0.0, end=2.0, text="hi")],
        silence_regions=[SilenceRegion(start=2.0, end=3.0)],
        high_energy_windows=[EnergyWindow(start=3.0, end=5.0)],
        bpm=120.0,
        beats=[0.5, 1.0, 1.5],
        downbeats=[0.5],
        source="mock",
    )
    assert len(analysis.transcript) == 1
    assert analysis.bpm == 120.0
    assert analysis.source == "mock"
