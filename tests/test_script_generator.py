"""Unit tests for the script generator (mock fallback path)."""

import json

import pytest

from core.profiles import (
    default_profile_key,
    get_profile,
    get_profile_names,
    load_editing_profiles,
)
from core.schema import Script, ScriptSection
from core.script_generator import ScriptGenerator, generate_mock_script
from models.ollama_client import extract_json_object


def test_mock_script_has_full_arc():
    script = generate_mock_script("tried a cafe, got sick", "vlog_10_15min", "cinematic")
    types = [s.section_type for s in script.sections]
    assert types == ["hook", "intro", "body", "climax", "outro"]
    assert script.target_video_type == "vlog_10_15min"
    assert isinstance(script, Script)
    assert all(isinstance(s, ScriptSection) for s in script.sections)


def test_mock_script_durations_match_video_type():
    short = generate_mock_script("x", "shorts_1_2min")
    vlog = generate_mock_script("x", "vlog_10_15min")
    assert sum(s.estimated_duration_sec for s in short.sections) < sum(
        s.estimated_duration_sec for s in vlog.sections
    )


def test_mock_script_weaves_idea_into_text():
    script = generate_mock_script("lost my passport", "vlog_10_15min")
    assert "lost my passport" in script.full_text
    assert any("lost my passport" in s.spoken_text for s in script.sections)


def test_mock_script_blank_idea_falls_back():
    script = generate_mock_script("   ", "vlog_10_15min")
    assert script.full_text


def test_profiles_loaded_with_default():
    profiles = load_editing_profiles()
    assert {"cinematic", "fast_vlog", "instagram_shorts"} <= set(profiles.keys())
    assert profiles[default_profile_key()]["default"] is True


def test_get_profile_falls_back_to_default():
    profile = get_profile("does-not-exist")
    assert profile.get("display_name")


def test_get_profile_names_order():
    names = get_profile_names()
    assert names[0] == "cinematic"
    assert default_profile_key() == "cinematic"


def test_extract_json_object_from_fenced_output():
    raw = 'Here you go:\n```json\n{"title": "T", "target_video_type": "cinematic", "sections": []}\n```'
    obj = extract_json_object(raw)
    assert obj["title"] == "T"


def test_extract_json_object_plain():
    obj = extract_json_object('{"a": 1, "b": {"c": [1, 2]}}')
    assert obj == {"a": 1, "b": {"c": [1, 2]}}


def test_extract_json_object_nested_braces_in_string():
    raw = '{"text": "say {hello} world", "ok": true}'
    obj = extract_json_object(raw)
    assert obj["text"] == "say {hello} world"


def test_extract_json_object_missing_raises():
    with pytest.raises(json.JSONDecodeError):
        extract_json_object("no json here at all")


def test_generator_offline_falls_back_to_mock():
    generator = ScriptGenerator(host="http://127.0.0.1:1")  # unroutable port
    assert generator.is_available() is False
    script = generator.generate_script("test idea", "shorts_1_2min", "instagram_shorts")
    assert isinstance(script, Script)
    assert generator.last_error is not None
    assert "mock" in generator.last_error.lower()
