"""Unit tests for the Phase 3.5 intelligent caption engine.

Face detection runs through an injectable stub (no MediaPipe/cv2 loading) and
subtitle renderers are pure string builders, so tests are fast and hermetic.
"""

from __future__ import annotations

import core.caption_engine as ce
from core.caption_engine import (
    CaptionEngine,
    _avoid_faces,
    _split_transcript,
    mediapipe_available,
    render_ass,
    render_srt,
)
from core.schema import AudioAnalysis, TranscriptSegment


def _analysis(transcript: list[TranscriptSegment] | None = None) -> AudioAnalysis:
    return AudioAnalysis(
        video_title="clip.mp4",
        duration_sec=12.0,
        transcript=transcript
        or [
            TranscriptSegment(start=0.0, end=4.0, text="intro  line"),
            TranscriptSegment(start=4.0, end=12.0, text="main body here"),
        ],
    )


class _StubDetector:
    """Faces-at-timestamp stub returning one bottom-center face per sample."""

    def __init__(self, faces: list[tuple[float, float, float, float]] | None = None) -> None:
        self.faces = faces or [(0.35, 0.7, 0.65, 0.95)]
        self.closed = False

    def faces_at(self, seconds: float) -> list[tuple[float, float, float, float]]:
        return self.faces

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Chunking / defaults
# ---------------------------------------------------------------------------


def test_split_transcript_creates_one_caption_per_segment():
    caps = _split_transcript(_analysis(), "cinematic")
    assert [c.text for c in caps] == ["intro line", "main body here"]  # whitespace collapsed
    assert caps[0].start == 0.0 and caps[0].end == 4.0
    assert caps[0].x_pos == "center"
    assert caps[0].y_pos == "bottom_safe"  # cinematic default safe zone
    assert caps[0].style_preset == "cinematic"


def test_split_transcript_uses_style_default_zone():
    caps = _split_transcript(_analysis(), "bold")
    assert caps[0].y_pos == "upper_third"  # bold preset default


def test_split_transcript_skips_blank_segments():
    analysis = _analysis(
        [TranscriptSegment(start=0.0, end=4.0, text="ok"), TranscriptSegment(start=4.0, end=8.0, text="   ")]
    )
    assert len(_split_transcript(analysis, "cinematic")) == 1


# ---------------------------------------------------------------------------
# Face-avoidance positioning
# ---------------------------------------------------------------------------


def test_avoid_faces_flips_bottom_caption_off_bottom_face():
    assert _avoid_faces("bottom_safe", [(0.35, 0.7, 0.65, 0.95)]) == "upper_third"


def test_avoid_faces_keeps_bottom_caption_for_top_face():
    assert _avoid_faces("bottom_safe", [(0.3, 0.05, 0.7, 0.3)]) == "bottom_safe"


def test_avoid_faces_flips_top_caption_off_top_face():
    assert _avoid_faces("upper_third", [(0.3, 0.05, 0.7, 0.4)]) == "bottom_safe"


def test_avoid_faces_keeps_default_when_no_face():
    assert _avoid_faces("bottom_safe", []) == "bottom_safe"


def test_engine_repositions_captions_with_stub_detector():
    stub = _StubDetector()
    engine = CaptionEngine(face_detector=stub)
    caps = engine.generate(_analysis(), video_path="unused.mp4")
    assert all(c.y_pos == "upper_third" for c in caps)
    assert engine.repositioned == 2
    assert stub.closed is True


def test_engine_force_mock_uses_rule_based_placement():
    engine = CaptionEngine(face_detector=_StubDetector())
    caps = engine.generate(_analysis(), video_path="unused.mp4", force_mock=True)
    assert caps[0].y_pos == "bottom_safe"
    assert engine.used_fallback is True
    assert engine.repositioned == 0
    assert engine.last_error is not None


def test_engine_uses_rule_based_without_video():
    engine = CaptionEngine()
    caps = engine.generate(_analysis(), video_path=None)
    assert caps[0].y_pos == "bottom_safe"
    assert engine.used_fallback is True


def test_engine_no_transcript_returns_empty():
    engine = CaptionEngine()
    assert engine.generate(AudioAnalysis(video_title="clip.mp4")) == []
    assert engine.used_fallback is True


# ---------------------------------------------------------------------------
# Availability probes (mediapipe is installed in the venv)
# ---------------------------------------------------------------------------


def test_mediapipe_available_true_when_installed(monkeypatch):
    assert mediapipe_available() is True


def test_mediapipe_available_false_when_import_blocked(monkeypatch):
    real_import = __import__

    def blocked(name, *args, **kwargs):
        if name == "mediapipe":
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked)
    assert mediapipe_available() is False


def test_face_model_available_follows_models_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(ce, "MODELS_DIR", tmp_path)
    assert ce.face_model_available() is False
    (tmp_path / ce.FACE_MODEL_NAME).write_bytes(b"model")
    assert ce.face_model_available() is True


# ---------------------------------------------------------------------------
# Subtitle rendering
# ---------------------------------------------------------------------------


def test_render_srt_blocks_with_plain_timing():
    caps = _split_transcript(_analysis(), "cinematic")
    srt = render_srt(caps)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:04,000\nintro line\n\n2\n00:00:04,000 --> 00:00:12,000\nmain body here")
    assert srt.endswith("\n")


def test_render_srt_empty_for_no_captions():
    assert render_srt([]) == ""


def test_render_ass_contains_styles_and_dialogue():
    caps = _split_transcript(_analysis(), "cinematic")
    ass = render_ass(caps)
    assert "[V4+ Styles]" in ass
    assert "Dialogue:" in ass
    assert "0:00:04.00" in ass
