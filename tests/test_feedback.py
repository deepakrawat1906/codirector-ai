"""Unit tests for the Phase 6 feedback store.

Covers recording manual overrides/accepts, plan diffing, persistence to
``data/feedback.json``, and the compact prompt-rule summarization that gets
injected into the Ollama edit engine.
"""

from __future__ import annotations

from core.feedback import FeedbackStore
from core.schema import CutSegment, EditPlan


def _seg(start: float, end: float, action: str = "keep", speed: float = 1.0, reasoning: str = "") -> dict:
    return {"start": start, "end": end, "action": action, "speed_factor": speed, "reasoning": reasoning}


def _plan(*segments: dict) -> EditPlan:
    return EditPlan(
        video_title="clip.mp4",
        target_pacing="moderate",
        timeline=[CutSegment(**s) for s in segments],
        suggested_music_bpm=90,
        execution_mode="manual_approval",
    )


def test_log_override_persists_and_counts(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    store.log_override(video_title="clip.mp4", start=2.0, end=5.0, original_action="keep", new_action="cut", profile="cinematic")
    assert store.count() == 1
    assert store.count("override") == 1
    assert store.count("accept") == 0

    reloaded = FeedbackStore(tmp_path / "feedback.json")
    assert reloaded.count() == 1
    assert reloaded.entries[0].original_action == "keep"
    assert reloaded.entries[0].new_action == "cut"
    assert reloaded.entries[0].profile == "cinematic"


def test_log_accept_records_confirmed_segment(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    segment = CutSegment(start=0.0, end=4.0, action="keep", speed_factor=1.0, reasoning="good hook")
    store.log_accept("clip.mp4", segment, profile="cinematic")
    assert store.count("accept") == 1
    entry = store.entries[0]
    assert entry.original_action == entry.new_action == "keep"
    assert entry.start == 0.0
    assert entry.reasoning == "good hook"


def test_plan_overrides_diff_start_anchored(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    original = _plan(_seg(0, 4, "keep"), _seg(4, 9, "speed_up", speed=1.8))
    edited = _plan(_seg(0, 4, "cut"), _seg(4, 9, "keep"))
    count = store.log_plan_overrides(original, edited, video_title="clip.mp4", profile="cinematic")
    assert count == 2
    assert store.count("override") == 2


def test_plan_overrides_ignores_unchanged_segments(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    original = _plan(_seg(0, 4, "keep"), _seg(4, 9, "cut"))
    count = store.log_plan_overrides(original, original, video_title="clip.mp4")
    assert count == 0


def test_feedback_rules_aggregate_then_newest_first(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    store.log_override(video_title="clip.mp4", start=0.0, end=4.0, original_action="keep", new_action="cut", reasoning="dead air")
    store.log_override(video_title="clip.mp4", start=8.0, end=12.0, original_action="keep", new_action="cut", reasoning="silence")
    rules = store.feedback_rules()
    assert "Prefer cut over keep (2×)" in rules
    assert "User overrode keep → cut at [0.0-4.0]s (dead air)" in rules
    assert "User overrode keep → cut at [8.0-12.0]s (silence)" in rules
    # Newest override renders before the older one.
    assert rules.index("[8.0-12.0]s") < rules.index("[0.0-4.0]s")


def test_feedback_rules_include_confirms(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    store.log_accept("clip.mp4", CutSegment(start=0.0, end=4.0, action="keep"))
    assert "User confirmed keep at [0.0-4.0]s" in store.feedback_rules()


def test_feedback_rules_empty_without_entries(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    assert store.feedback_rules() == ""


def test_load_corrupt_file_degrades_to_empty(tmp_path):
    path = tmp_path / "feedback.json"
    path.write_text("{not json", encoding="utf-8")
    assert FeedbackStore(path).count() == 0


def test_clear_wipes_entries(tmp_path):
    store = FeedbackStore(tmp_path / "feedback.json")
    store.log_accept("clip.mp4", CutSegment(start=0.0, end=4.0, action="keep"))
    store.clear()
    assert store.count() == 0
    assert FeedbackStore(tmp_path / "feedback.json").count() == 0
