"""App smoke tests using Streamlit's AppTest framework.

These execute app.py top-to-bottom exactly like a browser session and assert
no runtime exception is raised — including the mock-data fallback paths for
script generation and the cut manifest, which is what the Phase 1 UI promises.

Each test gets a fresh app instance (function-scoped fixture) so mutations in
one test never leak into another.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture
def app():
    """A fresh AppTest instance that has run once (initial render)."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception, f"initial render failed: {at.exception}"
    return at


def test_app_renders_all_six_tabs(app):
    tabs = [t.label for t in app.tabs]
    assert len(tabs) == 6
    assert "🖊️ Script Generator" in tabs
    assert "📹 Raw Video & Analysis" in tabs
    assert "✂️ AI Cut Manifest & Timeline" in tabs
    assert "💬 Captions & Style Preview" in tabs
    assert "🎞️ Render & Export" in tabs
    assert "📦 Batch & Feedback" in tabs


def test_batch_and_feedback_tab_renders(app):
    assert not app.exception
    assert any("📦 Batch & Feedback" in s.value for s in app.subheader)


def test_manifest_bulk_override_logs_feedback(tmp_path, monkeypatch):
    # Redirect the feedback store so this test never writes the real data file.
    monkeypatch.setattr("core.feedback.DEFAULT_FEEDBACK_PATH", tmp_path / "feedback.json")
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    plan = at.session_state["edit_plan"]
    assert plan is not None and len(plan.timeline) >= 1

    cut_btn = next(b for b in at.button if b.label == "All Cut")
    cut_btn.click()
    at.run()
    assert not at.exception, f"bulk override failed: {at.exception}"

    payload = json.loads((tmp_path / "feedback.json").read_text(encoding="utf-8"))
    assert len(payload) >= 1
    assert all(entry["type"] == "override" for entry in payload)
    assert all(entry["new_action"] == "cut" for entry in payload)


def test_header_present(app):
    assert any("CoDirector AI" in t.value for t in app.title)


def test_ollama_status_banner(app):
    # Ollama may be online (success) or offline (warning) — either banner is fine.
    texts = " ".join(w.value for w in [*app.success, *app.warning])
    assert "Ollama" in texts


def test_generate_script_uses_mock_fallback(app):
    # Force the mock path so the test is deterministic regardless of local models.
    force_mock = next(c for c in app.checkbox if "mock" in c.label.lower())
    force_mock.check()
    app.run()

    app.text_area[0].set_value("tried street food, got sick")
    app.run()
    gen_btn = next(b for b in app.button if b.label == "✨ Generate Script")
    gen_btn.click()
    app.run()

    assert not app.exception, f"script generation failed: {app.exception}"
    script = app.session_state["script"]
    assert script is not None
    assert len(script.sections) == 5
    assert [s.section_type for s in script.sections] == ["hook", "intro", "body", "climax", "outro"]


def test_edit_plan_mock_manifest_renders(app):
    # The manifest tab builds a mock EditPlan lazily on first render.
    assert not app.exception
    plan = app.session_state["edit_plan"]
    assert plan is not None
    assert len(plan.timeline) >= 5
    assert all(seg.end > seg.start for seg in plan.timeline)
    assert app.session_state["timeline_df"] is not None


def test_caption_style_preview_has_presets(app):
    assert not app.exception
    # Captions tab renders its style selectbox with the YAML presets loaded.
    style_options = []
    for select in app.selectbox:
        style_options.extend(select.options)
    assert "cinematic" in style_options


def _tiny_wav_bytes(sr: int = 8000) -> bytes:
    """A 0.25s silent WAV — enough to stage an upload without any model work."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(b"\x00\x00" * (sr // 4))
    return buf.getvalue()


def test_audio_analysis_flow_with_mock(app):
    # Upload a tiny clip, force mock analysis (no Whisper/Librosa download),
    # and run the analysis trigger from Tab 2. The uploader only accepts video
    # extensions, so we name the payload *.mp4 (content is never decoded here).
    app.file_uploader[0].set_value(("tone.mp4", _tiny_wav_bytes(), "video/mp4"))
    app.run()

    mock_box = next(c for c in app.checkbox if "mock analysis" in c.label.lower())
    mock_box.check()
    app.run()

    run_btn = next(b for b in app.button if b.label == "🔍 Run Audio Analysis")
    run_btn.click()
    app.run()

    assert not app.exception, f"audio analysis failed: {app.exception}"
    analysis = app.session_state["audio_analysis"]
    assert analysis is not None
    assert analysis.source == "mock"
    assert len(analysis.transcript) == 5


def test_run_vision_analysis_flow(app):
    # Upload a tiny clip, tick "Force mock vision" (no CLIP/YOLO model work),
    # and run the Phase 5 vision trigger from Tab 2. Scene/quality stages fall
    # back gracefully because the fake payload has no decodable frames.
    app.file_uploader[0].set_value(("tone.mp4", _tiny_wav_bytes(), "video/mp4"))
    app.run()

    mock_box = next(c for c in app.checkbox if "mock vision" in c.label.lower())
    mock_box.check()
    app.run()

    run_btn = next(b for b in app.button if b.label == "👁️ Run Vision Analysis")
    run_btn.click()
    app.run()

    assert not app.exception, f"vision analysis failed: {app.exception}"
    vision = app.session_state["vision_analysis"]
    assert vision is not None
    assert vision.video_title == "tone.mp4"
    assert vision.source == "mock"
    assert vision.scene_tags == ["indoor scene", "talking head"]
    assert vision.objects == ["person"]


def test_caption_engine_flow_with_mock(app):
    # Upload a tiny clip (content never decoded), force rule-based positioning,
    # and run the Phase 3.5 caption engine from Tab 4.
    app.file_uploader[0].set_value(("tone.mp4", _tiny_wav_bytes(), "video/mp4"))
    app.run()

    mock_box = next(c for c in app.checkbox if "rule-based" in c.label.lower() and "positioning" in c.label.lower())
    mock_box.check()
    app.run()

    run_btn = next(b for b in app.button if b.label == "⚙️ Run Caption Engine")
    run_btn.click()
    app.run()

    assert not app.exception, f"caption engine failed: {app.exception}"
    captions = app.session_state["captions"]
    assert captions is not None and len(captions) >= 1
    assert all(c.style_preset == "cinematic" for c in captions)
    assert all(c.y_pos == "bottom_safe" for c in captions)


def test_generate_ai_cut_plan_button():
    # "Generate AI Cut Plan" builds an EditPlan from the (mock) analysis via the
    # editing engine. We tick "Force rule-based plan" so the test is deterministic
    # and never waits on a CPU LLM; the manifest must be contiguous over the clip.
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception, f"initial render failed: {at.exception}"

    at.file_uploader[0].set_value(("tone.mp4", _tiny_wav_bytes(), "video/mp4"))
    at.run()

    rule_based = next(c for c in at.checkbox if "rule-based" in c.label.lower())
    rule_based.check()
    at.run()

    gen_btn = next(b for b in at.button if b.label == "🤖 Generate AI Cut Plan")
    gen_btn.click()
    at.run()

    assert not at.exception, f"cut plan generation failed: {at.exception}"
    plan = at.session_state["edit_plan"]
    assert plan is not None
    assert plan.video_title == "tone.mp4"
    assert len(plan.timeline) >= 1
    cursor = 0.0
    for seg in plan.timeline:
        assert seg.start >= cursor - 1e-6
        assert seg.end > seg.start
        cursor = seg.end
    assert cursor > 0.0


def test_script_guided_cut_plan_aligns_story_beats():
    # End-to-end offline script-guided flow: generate a script (Tab 1), upload a
    # clip, force mock audio + mock story mapping + rule-based plan (Tab 2), then
    # "Generate AI Cut Plan" must attach the script and a beat->clip alignment to
    # the plan, and the Tab 3 story-mapping view must render without exceptions.
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception, f"initial render failed: {at.exception}"

    # Tab 1: mock script generation fills session_state["script"].
    force_mock = next(c for c in at.checkbox if "mock" in c.label.lower())
    force_mock.check()
    at.run()
    at.text_area[0].set_value("street food adventure")
    at.run()
    gen_btn = next(b for b in at.button if b.label == "✨ Generate Script")
    gen_btn.click()
    at.run()
    assert not at.exception, f"script generation failed: {at.exception}"
    assert at.session_state["script"] is not None

    # Tab 2: upload, force mock audio + mock story mapping + rule-based plan.
    at.file_uploader[0].set_value(("tone.mp4", _tiny_wav_bytes(), "video/mp4"))
    at.run()
    mock_audio = next(c for c in at.checkbox if "mock analysis" in c.label.lower())
    mock_audio.check()
    at.run()
    mock_story = next(c for c in at.checkbox if "mock story" in c.label.lower())
    mock_story.check()
    at.run()
    rule_based = next(c for c in at.checkbox if "rule-based" in c.label.lower())
    rule_based.check()
    at.run()

    gen_cut = next(b for b in at.button if b.label == "🤖 Generate AI Cut Plan")
    gen_cut.click()
    at.run()

    assert not at.exception, f"script-guided cut plan failed: {at.exception}"
    plan = at.session_state["edit_plan"]
    assert plan is not None
    assert plan.user_script is not None  # the Tab 1 script steered the edit
    assert plan.story_matches, "story beats should be aligned to the raw clip"
    statuses = {m.status for m in plan.story_matches}
    assert statuses >= {"matched", "off_script", "missing"}  # mock mapping shows all three
    assert at.session_state["story_matches"] == plan.story_matches


def test_custom_outline_guides_cut_plan():
    # Pasting a custom outline (no Tab 1 script) must still align beats and steer
    # the plan, exercising the outline_to_beats + mock mapping path offline.
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception

    at.file_uploader[0].set_value(("tone.mp4", _tiny_wav_bytes(), "video/mp4"))
    at.run()
    mock_audio = next(c for c in at.checkbox if "mock analysis" in c.label.lower())
    mock_audio.check()
    at.run()
    # story_source defaults to "script" but no script exists -> forces outline; paste one.
    # text_area[0] = Tab 1 idea, [1] = Tab 2 story outline (no script generated here).
    at.text_area[1].set_value("Hook: the stall.\nSetup: waiting in line.\nClimax: it went wrong.")
    at.run()
    mock_story = next(c for c in at.checkbox if "mock story" in c.label.lower())
    mock_story.check()
    at.run()
    rule_based = next(c for c in at.checkbox if "rule-based" in c.label.lower())
    rule_based.check()
    at.run()

    gen_cut = next(b for b in at.button if b.label == "🤖 Generate AI Cut Plan")
    gen_cut.click()
    at.run()

    assert not at.exception, f"outline-guided cut plan failed: {at.exception}"
    plan = at.session_state["edit_plan"]
    assert plan.user_script is None
    assert plan.story_outline and "Hook" in plan.story_outline
    assert plan.story_matches
    # mock mapping marks every beat matched except the last (missing) + one off-script tail
    ids = [m.script_beat_id for m in plan.story_matches if m.status == "matched"]
    assert ids == ["beat_1", "beat_2"]
    statuses = {m.status for m in plan.story_matches}
    assert statuses >= {"matched", "off_script", "missing"}
