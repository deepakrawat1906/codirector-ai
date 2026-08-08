"""Unit tests for the core Pydantic schemas."""

import json

import pytest
from pydantic import ValidationError

from core.schema import Caption, CutSegment, EditJob, EditPlan, Script, ScriptSection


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
