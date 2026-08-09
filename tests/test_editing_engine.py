"""Unit tests for the Phase 3 Ollama editing-decision engine.

Covers the LLM path (via a scripted fake client), normalization invariants,
and the deterministic rule-based fallback derived from an AudioAnalysis.
"""

from __future__ import annotations

from core.editing_engine import (
    EditingEngine,
    build_plan_from_analysis,
    normalize_plan,
)
from core.schema import (
    AudioAnalysis,
    CutSegment,
    EditPlan,
    EnergyWindow,
    QualityMetrics,
    Script,
    ScriptSection,
    SilenceRegion,
    StoryBeatMatch,
    TranscriptSegment,
    VisionAnalysis,
)
from models.ollama_client import OllamaError

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_analysis(**overrides) -> AudioAnalysis:
    """40s clip: speech at [0,10] & [12,20], silence at [10,12] & [30,36].

    Downbeats land every 2s (0, 2, 4, …) so cut starts can be snapped.
    """
    defaults = {
        "video_title": "clip.mp4",
        "duration_sec": 40.0,
        "transcript": [
            TranscriptSegment(start=0.0, end=10.0, text="intro line"),
            TranscriptSegment(start=12.0, end=20.0, text="main body"),
        ],
        "silence_regions": [
            SilenceRegion(start=10.0, end=12.0),
            SilenceRegion(start=30.0, end=36.0),
        ],
        "high_energy_windows": [EnergyWindow(start=14.0, end=16.0, peak_rms=0.9)],
        "bpm": 120.0,
        "beats": [0.5 * i for i in range(80)],
        "downbeats": [2.0 * i for i in range(21)],
        "source": "mock",
    }
    defaults.update(overrides)
    return AudioAnalysis(**defaults)


def _plan(*segments: dict) -> EditPlan:
    return EditPlan(
        video_title="clip.mp4",
        target_pacing="moderate",
        timeline=[CutSegment(**s) for s in segments],
        suggested_music_bpm=90,
        execution_mode="manual_approval",
    )


class _FakeClient:
    """Scripted stand-in for OllamaClient — no network involved."""

    def __init__(self, *, available: bool = True, responses: list | None = None, errors: list | None = None) -> None:
        self.available = available
        self.responses = list(responses or [])
        self.errors = list(errors or [])
        self.host = "http://fake:11434"
        self.model = "mistral"
        self.calls: list[dict] = []

    def is_available(self) -> bool:
        return self.available

    def generate_json(self, system: str, prompt: str, *, model: str | None = None, temperature: float = 0.2, num_predict: int = 2048) -> dict:
        self.calls.append({"system": system, "prompt": prompt, "model": model, "temperature": temperature, "num_predict": num_predict})
        if self.errors:
            raise self.errors.pop(0)
        if not self.responses:
            raise OllamaError("no scripted responses left")
        return self.responses.pop(0)


def _engine_with(client: _FakeClient) -> EditingEngine:
    engine = EditingEngine(host="http://127.0.0.1:1")
    engine._client = client
    return engine


# ---------------------------------------------------------------------------
# Normalization invariants
# ---------------------------------------------------------------------------


def test_normalize_sorts_segments_and_covers_duration():
    plan = _plan(
        {"start": 8.0, "end": 12.0, "action": "keep"},
        {"start": 0.0, "end": 4.0, "action": "cut"},
    )
    out = normalize_plan(plan, duration_sec=20.0)
    starts = [s.start for s in out.timeline]
    assert starts == sorted(starts)
    assert out.timeline[0].start == 0.0
    assert out.timeline[-1].end == 20.0  # tail fill
    # the 4–8s gap becomes a keep bridge
    assert any(s.action == "keep" and s.start == 4.0 and s.end == 8.0 for s in out.timeline)


def test_normalize_clamps_segments_to_duration():
    plan = _plan({"start": 18.0, "end": 30.0, "action": "keep"})
    out = normalize_plan(plan, duration_sec=20.0)
    assert all(s.end <= 20.0 + 1e-6 for s in out.timeline)
    assert out.timeline[-1].end == 20.0


def test_normalize_drops_segments_fully_outside_duration():
    plan = _plan({"start": 25.0, "end": 30.0, "action": "keep"})
    out = normalize_plan(plan, duration_sec=20.0)
    assert len(out.timeline) == 1  # only the 0–20s tail fill survives
    assert out.timeline[0].start == 0.0
    assert out.timeline[0].end == 20.0


def test_normalize_earlier_segment_wins_on_overlap():
    plan = _plan(
        {"start": 0.0, "end": 10.0, "action": "cut"},
        {"start": 5.0, "end": 15.0, "action": "speed_up", "speed_factor": 1.8},
    )
    out = normalize_plan(plan, duration_sec=20.0)
    seg2 = out.timeline[1]
    assert seg2.start == 10.0  # clipped back to the earlier segment's end
    assert seg2.end == 15.0
    assert seg2.action == "speed_up"


def test_normalize_forces_speed_one_on_neutral_actions():
    plan = _plan(
        {"start": 0.0, "end": 4.0, "action": "keep", "speed_factor": 2.0},
        {"start": 4.0, "end": 8.0, "action": "cut", "speed_factor": 0.5},
        {"start": 8.0, "end": 12.0, "action": "speed_up", "speed_factor": 1.8},
    )
    out = normalize_plan(plan, duration_sec=12.0)
    by_action = {s.action: s for s in out.timeline}
    assert by_action["keep"].speed_factor == 1.0
    assert by_action["cut"].speed_factor == 1.0
    assert by_action["speed_up"].speed_factor == 1.8


def test_normalize_round_trips_contiguous_plan():
    plan = _make_analysis()
    from core.editing_engine import build_plan_from_analysis

    rule_based = build_plan_from_analysis(plan)
    out = normalize_plan(rule_based, plan.duration_sec)
    for prev, cur in zip(out.timeline, out.timeline[1:]):
        assert abs(prev.end - cur.start) < 1e-6


# ---------------------------------------------------------------------------
# Rule-based fallback (deterministic, derived from the analysis)
# ---------------------------------------------------------------------------


def test_rule_based_keeps_speech_and_cuts_silence():
    plan = build_plan_from_analysis(_make_analysis())
    cuts = [s for s in plan.timeline if s.action == "cut"]
    assert len(cuts) == 2  # both silence gaps are cut
    assert all("snapped" in s.reasoning for s in cuts)
    keeps = [s for s in plan.timeline if s.action == "keep"]
    assert keeps  # speech spans are kept


def test_rule_based_plan_is_contiguous_and_valid():
    plan = build_plan_from_analysis(_make_analysis())
    assert isinstance(plan, EditPlan)
    assert plan.video_title == "clip.mp4"
    assert plan.timeline[0].start == 0.0
    assert plan.timeline[-1].end == 40.0
    for prev, cur in zip(plan.timeline, plan.timeline[1:]):
        assert abs(prev.end - cur.start) < 1e-6


def test_rule_based_uses_jump_cuts_with_fast_vlog_profile():
    fast = build_plan_from_analysis(_make_analysis(), profile_key="fast_vlog")
    speeds = [s for s in fast.timeline if s.action == "speed_up"]
    assert len(speeds) == 2  # silence gaps jump-cut instead of cut
    assert all(abs(s.speed_factor - 1.8) < 1e-6 for s in speeds)
    assert all("jump-cut" in s.reasoning for s in speeds)


def test_rule_based_snaps_cut_starts_to_downbeats():
    # A silence gap starting 0.1s off a downbeat snaps onto it (tolerance 0.15).
    analysis = _make_analysis(silence_regions=[SilenceRegion(start=29.9, end=36.0)])
    plan = build_plan_from_analysis(analysis)
    cuts = [s for s in plan.timeline if s.action == "cut" and s.start >= 28.0]
    assert cuts
    assert abs(cuts[0].start - 30.0) < 1e-6
    assert "snapped" in cuts[0].reasoning


def test_rule_based_honors_execution_mode_and_bpm():
    plan = build_plan_from_analysis(_make_analysis(), execution_mode="fully_automated")
    assert plan.execution_mode == "fully_automated"
    assert plan.suggested_music_bpm > 0


# ---------------------------------------------------------------------------
# EditingEngine orchestration (scripted LLM)
# ---------------------------------------------------------------------------


def test_engine_offline_falls_back_to_rule_based():
    engine = EditingEngine(host="http://127.0.0.1:1")  # unroutable port
    plan = engine.build_edit_plan(_make_analysis())
    assert engine.used_fallback is True
    assert "offline" in (engine.last_error or "").lower()
    assert plan.video_title == "clip.mp4"
    assert plan.timeline[-1].end == 40.0


def test_engine_uses_llm_output_when_available():
    engine = _engine_with(
        _FakeClient(
            responses=[
                {
                    "video_title": "clip.mp4",
                    "target_pacing": "high_energy",
                    "suggested_music_bpm": 120,
                    "execution_mode": "fully_automated",
                    "timeline": [
                        {"start": 0.0, "end": 8.0, "action": "keep", "reasoning": "hook"},
                        {"start": 8.0, "end": 12.0, "action": "speed_up", "speed_factor": 1.8, "reasoning": "slow section"},
                    ],
                }
            ]
        )
    )
    plan = engine.build_edit_plan(_make_analysis())
    assert engine.used_fallback is False
    assert engine.last_error is None
    # LLM decisions survived normalization…
    speeds = [s for s in plan.timeline if s.action == "speed_up"]
    assert speeds and abs(speeds[0].start - 8.0) < 1e-6
    assert plan.target_pacing == "high_energy"
    assert plan.suggested_music_bpm == 120
    # …and the manifest was normalized to cover the full clip.
    assert plan.timeline[-1].end == 40.0


def test_engine_requests_large_num_predict_to_avoid_truncation():
    # Manifests routinely exceed the 2048-token default; truncation corrupts JSON.
    client = _FakeClient(responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}])
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis())
    assert client.calls, "LLM path should have called generate_json"
    assert client.calls[0]["num_predict"] >= 4096


def test_engine_retries_then_falls_back_on_invalid_llm_json():
    engine = _engine_with(_FakeClient(responses=[{"video_title": "clip.mp4"}, {"video_title": "clip.mp4"}]))
    plan = engine.build_edit_plan(_make_analysis())
    assert engine.used_fallback is True
    assert "attempt" in (engine.last_error or "")
    assert plan.video_title == "clip.mp4"
    assert plan.timeline[-1].end == 40.0  # rule-based fallback is contiguous


def test_engine_llm_error_then_falls_back():
    engine = _engine_with(_FakeClient(errors=[OllamaError("boom"), OllamaError("boom")]))
    plan = engine.build_edit_plan(_make_analysis())
    assert engine.used_fallback is True
    assert "Falling back" in (engine.last_error or "")
    assert plan.timeline[-1].end == 40.0


def test_engine_force_rule_based_never_contacts_llm():
    engine = _engine_with(_FakeClient(responses=[{"video_title": "clip.mp4", "target_pacing": "x", "timeline": []}]))
    calls: list = []

    original = engine._client.generate_json

    def _spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    engine._client.generate_json = _spy
    plan = engine.build_edit_plan(_make_analysis(), force_rule_based=True)
    assert engine.used_fallback is True
    assert calls == []
    assert plan.timeline[-1].end == 40.0  # rule-based fallback still produced a plan


def test_engine_empty_timeline_from_llm_is_normalized():
    engine = _engine_with(
        _FakeClient(
            responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
        )
    )
    plan = engine.build_edit_plan(_make_analysis())
    assert engine.used_fallback is False  # valid JSON, empty list — no fallback
    assert len(plan.timeline) == 1
    assert plan.timeline[0].start == 0.0
    assert plan.timeline[0].end == 40.0


# ---------------------------------------------------------------------------
# Phase 5 vision context injection
# ---------------------------------------------------------------------------


def _vision() -> VisionAnalysis:
    return VisionAnalysis(
        video_title="clip.mp4",
        duration_sec=40.0,
        scene_boundaries=[4.0, 9.0, 17.0],
        scene_tags=["talking head", "indoor scene"],
        objects=["person", "laptop"],
        quality=[
            QualityMetrics(start=0.0, end=4.0, blur_score=30.0, is_blurry=True),
            QualityMetrics(start=9.0, end=12.0, shake_score=8.0, has_shake=True),
        ],
        source="real",
    )


def test_engine_injects_vision_context_into_prompt():
    client = _FakeClient(
        responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis(), vision=_vision())
    prompt = client.calls[0]["prompt"]
    assert "VISION CONTEXT:" in prompt
    assert "SCENE TAGS: talking head, indoor scene" in prompt
    assert "DETECTED OBJECTS: person, laptop" in prompt
    assert "QUALITY FLAGS:" in prompt
    assert "blurry at [0.00-4.00]s" in prompt
    assert "shaky at [9.00-12.00]s" in prompt


def test_engine_prefers_vision_scene_boundaries():
    client = _FakeClient(
        responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis(), vision=_vision())
    prompt = client.calls[0]["prompt"]
    # Real scene cuts from PySceneDetect beat the synthesized downbeat proxy.
    assert "SHOT BOUNDARIES (sec): [4.0, 9.0, 17.0]" in prompt


def test_engine_explicit_shot_boundaries_win_over_vision():
    client = _FakeClient(
        responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis(), shot_boundaries=[2.0, 8.0], vision=_vision())
    assert "SHOT BOUNDARIES (sec): [2.0, 8.0]" in client.calls[0]["prompt"]


def test_engine_without_vision_omits_vision_block():
    client = _FakeClient(
        responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis())
    prompt = client.calls[0]["prompt"]
    assert "VISION CONTEXT:" not in prompt
    assert "SCENE TAGS" not in prompt
    assert "QUALITY FLAGS" not in prompt


def test_engine_injects_past_feedback_rules():
    client = _FakeClient(
        responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis(), past_feedback="Prefer cut over keep (2×)")
    prompt = client.calls[0]["prompt"]
    assert "LEARNED FEEDBACK RULES (respect these preferences):" in prompt
    assert "Prefer cut over keep (2×)" in prompt


def test_engine_without_feedback_omits_feedback_block():
    client = _FakeClient(
        responses=[{"video_title": "clip.mp4", "target_pacing": "moderate", "timeline": []}]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_make_analysis())
    assert "LEARNED FEEDBACK RULES" not in client.calls[0]["prompt"]


# ---------------------------------------------------------------------------
# Script-guided story editing (story matches -> Rules A/B/C)
# ---------------------------------------------------------------------------


def _story_analysis(**overrides) -> AudioAnalysis:
    """20s clip with speech at [0,4] & [10,14], off-script ramble at [5,9]."""
    defaults = {
        "video_title": "clip.mp4",
        "duration_sec": 20.0,
        "transcript": [
            TranscriptSegment(start=0.0, end=4.0, text="intro line"),
            TranscriptSegment(start=5.0, end=9.0, text="ramble about nothing"),
            TranscriptSegment(start=10.0, end=14.0, text="climax line"),
        ],
        "silence_regions": [],
        "high_energy_windows": [],
        "bpm": 120.0,
        "downbeats": [2.0 * i for i in range(11)],
        "source": "mock",
    }
    defaults.update(overrides)
    return AudioAnalysis(**defaults)


def _story_matches() -> list[StoryBeatMatch]:
    return [
        StoryBeatMatch(script_beat_id="intro", video_start=0.0, video_end=4.0, match_confidence=0.9, status="matched"),
        StoryBeatMatch(script_beat_id="off_script_1", video_start=5.0, video_end=9.0, match_confidence=0.0, status="off_script"),
        StoryBeatMatch(script_beat_id="climax", video_start=10.0, video_end=14.0, match_confidence=0.8, status="matched"),
    ]


def test_rule_based_story_keeps_beats_and_cuts_offscript():
    plan = build_plan_from_analysis(_story_analysis(), story_matches=_story_matches())
    intro = next(s for s in plan.timeline if s.start == 0.0 and s.end == 4.0)
    assert intro.action == "keep" and "Rule A" in intro.reasoning
    off = next(s for s in plan.timeline if s.start == 5.0 and s.end == 9.0)
    assert off.action == "cut" and "Rule B" in off.reasoning
    climax = next(s for s in plan.timeline if s.start == 10.0 and s.end == 14.0)
    assert climax.action == "keep" and "Rule A" in climax.reasoning


def test_rule_based_story_keeps_high_energy_offscript():
    # Rule B override: off-script speech overlapping a high-energy window is kept.
    analysis = _story_analysis(high_energy_windows=[EnergyWindow(start=6.0, end=8.0, peak_rms=0.9)])
    plan = build_plan_from_analysis(analysis, story_matches=_story_matches())
    off = next(s for s in plan.timeline if s.start == 5.0 and s.end == 9.0)
    assert off.action == "keep" and "high-energy" in off.reasoning


def test_rule_based_story_compresses_oversized_beat():
    # Rule C: a matched beat beyond the profile's max clip length is compressed.
    matches = [StoryBeatMatch(script_beat_id="intro", video_start=0.0, video_end=14.0, match_confidence=0.9, status="matched")]
    plan = build_plan_from_analysis(_story_analysis(), story_matches=matches)  # cinematic max_clip_sec=12
    beat = next(s for s in plan.timeline if s.action in ("keep", "speed_up") and s.start == 0.0)
    assert beat.action == "speed_up" and beat.speed_factor == 1.8
    assert "Rule A" in beat.reasoning


def test_rule_based_story_is_contiguous_and_attaches_story():
    story = Script(
        title="My story",
        target_video_type="vlog_10_15min",
        sections=[ScriptSection(section_type="intro", title="Setup", spoken_text="intro", estimated_duration_sec=4)],
    )
    plan = build_plan_from_analysis(
        _story_analysis(),
        story_matches=_story_matches(),
        story=story,
        story_outline="custom outline",
    )
    for prev, cur in zip(plan.timeline, plan.timeline[1:]):
        assert abs(prev.end - cur.start) < 1e-6
    assert plan.user_script == story
    assert plan.story_outline == "custom outline"
    assert plan.story_matches == _story_matches()


def test_engine_fallback_attaches_story_fields():
    engine = EditingEngine(host="http://127.0.0.1:1")  # unroutable -> rule-based
    matches = _story_matches()
    story = Script(
        title="My story",
        target_video_type="vlog_10_15min",
        sections=[ScriptSection(section_type="hook", title="Cold open", spoken_text="hook", estimated_duration_sec=5)],
    )
    plan = engine.build_edit_plan(_story_analysis(), story=story, story_outline=None, story_matches=matches)
    assert engine.used_fallback is True
    assert plan.user_script == story
    assert plan.story_matches == matches
    assert plan.story_outline is None


def test_engine_llm_injects_story_context_and_attaches_fields():
    client = _FakeClient(
        responses=[
            {
                "video_title": "clip.mp4",
                "target_pacing": "moderate",
                "timeline": [{"start": 0.0, "end": 4.0, "action": "keep"}],
                "suggested_music_bpm": 90,
                "execution_mode": "manual_approval",
            }
        ]
    )
    engine = _engine_with(client)
    matches = _story_matches()
    story = Script(
        title="My story",
        target_video_type="vlog_10_15min",
        sections=[ScriptSection(section_type="intro", title="Setup", spoken_text="intro line", estimated_duration_sec=4)],
    )
    plan = engine.build_edit_plan(_story_analysis(), story=story, story_matches=matches)
    assert engine.used_fallback is False
    assert plan.user_script == story
    assert plan.story_matches == matches
    prompt = client.calls[0]["prompt"]
    assert "STORY CONTEXT:" in prompt
    assert "SCRIPT TITLE: My story" in prompt
    assert "intro" in prompt
    # the script-guided rules live in the system prompt
    assert "SCRIPT-GUIDED RULES" in client.calls[0]["system"]


def test_engine_llm_without_story_omits_story_block():
    client = _FakeClient(
        responses=[
            {
                "video_title": "clip.mp4",
                "target_pacing": "moderate",
                "timeline": [{"start": 0.0, "end": 4.0, "action": "keep"}],
                "suggested_music_bpm": 90,
                "execution_mode": "manual_approval",
            }
        ]
    )
    engine = _engine_with(client)
    engine.build_edit_plan(_story_analysis())
    assert "STORY CONTEXT:" not in client.calls[0]["prompt"]
