"""Unit tests for the script-guided story alignment engine.

The aligner is pure keyword matching — no models, no network — so every test
here runs offline and hermetically.
"""

from __future__ import annotations

from core.audio_analyzer import generate_mock_audio_analysis
from core.schema import AudioAnalysis, Script, ScriptSection, TranscriptSegment
from core.story_aligner import (
    StoryAligner,
    generate_mock_story_matches,
    outline_to_beats,
    script_to_beats,
)

# ---------------------------------------------------------------------------
# Beat derivation
# ---------------------------------------------------------------------------


def _script() -> Script:
    return Script(
        title="Gadget test",
        target_video_type="vlog_10_15min",
        sections=[
            ScriptSection(section_type="hook", title="Cold open", spoken_text="we test a new kitchen gadget", estimated_duration_sec=6),
            ScriptSection(section_type="climax", title="Turning point", spoken_text="the gadget exploded", estimated_duration_sec=8),
            ScriptSection(section_type="outro", title="CTA", spoken_text="thanks for watching subscribe", estimated_duration_sec=4),
        ],
    )


def test_script_to_beats_uses_section_types():
    beats = script_to_beats(_script())
    assert [b[0] for b in beats] == ["hook", "climax", "outro"]
    assert beats[0][1] == "we test a new kitchen gadget"


def test_script_to_beats_none_returns_empty():
    assert script_to_beats(None) == []


def test_outline_to_beats_splits_on_lines():
    beats = outline_to_beats("Part one: setup.\nPart two: action.\nPart three: payoff.")
    assert [b[0] for b in beats] == ["beat_1", "beat_2", "beat_3"]
    assert beats[0][1] == "Part one: setup."


def test_outline_to_beats_splits_single_paragraph_on_sentences():
    beats = outline_to_beats("Setup the scene. Main action happens. Big payoff.")
    assert len(beats) == 3
    assert beats[2][0] == "beat_3"


def test_outline_to_beats_blank_returns_empty():
    assert outline_to_beats("   \n  ") == []
    assert outline_to_beats(None) == []


# ---------------------------------------------------------------------------
# Keyword alignment
# ---------------------------------------------------------------------------


def _analysis(transcript: list[TranscriptSegment], duration: float = 24.0) -> AudioAnalysis:
    return AudioAnalysis(video_title="clip.mp4", duration_sec=duration, transcript=transcript)


def _gadget_transcript() -> list[TranscriptSegment]:
    return [
        TranscriptSegment(start=0.0, end=5.0, text="today we test the new kitchen gadget"),
        TranscriptSegment(start=6.0, end=10.0, text="some rambling about the weather"),
        TranscriptSegment(start=11.0, end=18.0, text="the turning point the gadget exploded"),
        TranscriptSegment(start=19.0, end=23.0, text="thanks for watching please subscribe"),
    ]


def test_align_matches_beats_in_script_order():
    matches = StoryAligner().align(_gadget_transcript(), [], script_to_beats(_script()))
    by_id = {m.script_beat_id: m for m in matches}
    assert by_id["hook"].status == "matched"
    assert by_id["hook"].video_start == 0.0 and by_id["hook"].video_end == 5.0
    assert by_id["hook"].match_confidence > 0.5
    assert by_id["climax"].status == "matched"
    assert by_id["climax"].video_start == 11.0
    assert by_id["outro"].status == "matched"
    # matched beats keep script order in the output list
    ids = [m.script_beat_id for m in matches if m.status == "matched"]
    assert ids == ["hook", "climax", "outro"]


def test_align_detects_off_script_rambling():
    matches = StoryAligner().align(_gadget_transcript(), [], script_to_beats(_script()))
    off = [m for m in matches if m.status == "off_script"]
    assert len(off) == 1
    assert off[0].video_start == 6.0 and off[0].video_end == 10.0
    assert "weather" in off[0].matched_text


def test_align_marks_missing_beat_with_no_overlap():
    transcript = [TranscriptSegment(start=0.0, end=5.0, text="nothing about the story here")]
    beats = [("hook", "testing kitchen gadgets"), ("outro", "subscribe for part two")]
    matches = StoryAligner().align(transcript, [], beats)
    assert matches[0].status == "missing"
    assert matches[0].match_confidence == 0.0
    assert matches[0].video_end == 0.0


def test_align_enforces_sequential_order():
    # The outro is spoken FIRST on tape — it must not be matched to the hook's
    # slot; greedy forward matching keeps beats sequential (Rule A).
    transcript = [
        TranscriptSegment(start=0.0, end=4.0, text="thanks for watching subscribe"),
        TranscriptSegment(start=5.0, end=9.0, text="we test the kitchen gadget today"),
    ]
    beats = [("hook", "we test the kitchen gadget"), ("outro", "thanks for watching subscribe")]
    matches = StoryAligner().align(transcript, [], beats)
    assert matches[0].script_beat_id == "hook"
    assert matches[0].status == "matched" and matches[0].video_start == 5.0
    assert matches[1].status == "missing"  # outro footage already passed


def test_align_snaps_boundaries_to_scene_cuts():
    matches = StoryAligner().align(_gadget_transcript(), [5.2], script_to_beats(_script()))
    hook = next(m for m in matches if m.script_beat_id == "hook")
    assert hook.video_end == 5.2  # 5.0 snapped to the 5.2s scene cut


def test_align_empty_inputs_return_empty():
    aligner = StoryAligner()
    assert aligner.align([], [], [("hook", "text")]) == []
    assert aligner.align([TranscriptSegment(start=0, end=1, text="hi")], [], []) == []


def test_align_script_with_outline_and_script():
    aligner = StoryAligner()
    outline_matches = aligner.align_script(_analysis(_gadget_transcript()), script=None, outline="Hook: testing a kitchen gadget.\nOutro: subscribe.")
    assert any(m.script_beat_id == "beat_1" and m.status == "matched" for m in outline_matches)
    script_matches = aligner.align_script(_analysis(_gadget_transcript()), script=_script())
    assert len([m for m in script_matches if m.status == "matched"]) >= 2


# ---------------------------------------------------------------------------
# Mock fallback (deterministic offline preview)
# ---------------------------------------------------------------------------


def test_mock_matches_show_all_three_statuses():
    analysis = generate_mock_audio_analysis("clip.mp4", duration_sec=120.0)
    beats = outline_to_beats("one.\ntwo.\nthree.\nfour.\nfive.")
    matches = generate_mock_story_matches(analysis, beats)
    statuses = [m.status for m in matches]
    assert statuses.count("matched") == 4
    assert statuses.count("off_script") == 1
    assert statuses.count("missing") == 1
    # last beat is missing with an empty span
    assert matches[-1].script_beat_id == "beat_5"
    assert matches[-1].video_end == 0.0
    # matched beats fill the start of the timeline, off-script the tail
    assert matches[0].video_start == 0.0
    off = next(m for m in matches if m.status == "off_script")
    assert off.video_end == 120.0
    # deterministic given the same inputs
    again = generate_mock_story_matches(analysis, beats)
    assert [(m.script_beat_id, m.status, m.video_start) for m in matches] == [
        (m.script_beat_id, m.status, m.video_start) for m in again
    ]


def test_mock_matches_without_transcript_still_render():
    analysis = AudioAnalysis(video_title="clip.mp4", duration_sec=30.0)
    matches = generate_mock_story_matches(analysis, outline_to_beats("a.\nb.\nc."))
    # 2 matched + off-script tail + 1 missing — synthetic segments keep the demo valid.
    assert [m.status for m in matches] == ["matched", "matched", "off_script", "missing"]
    assert matches[0].video_end > 0.0
