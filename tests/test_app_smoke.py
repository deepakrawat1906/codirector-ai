"""App smoke tests using Streamlit's AppTest framework.

These execute app.py top-to-bottom exactly like a browser session and assert
no runtime exception is raised — including the mock-data fallback paths for
script generation and the cut manifest, which is what the Phase 1 UI promises.

Each test gets a fresh app instance (function-scoped fixture) so mutations in
one test never leak into another.
"""

from __future__ import annotations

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


def test_app_renders_all_five_tabs(app):
    tabs = [t.label for t in app.tabs]
    assert len(tabs) == 5
    assert "🖊️ Script Generator" in tabs
    assert "📹 Raw Video & Analysis" in tabs
    assert "✂️ AI Cut Manifest & Timeline" in tabs
    assert "💬 Captions & Style Preview" in tabs
    assert "🎞️ Render & Export" in tabs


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
