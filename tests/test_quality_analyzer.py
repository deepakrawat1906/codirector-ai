"""Unit tests for the Phase 5 OpenCV quality analyzer.

The frame-decoding path is exercised with a scripted ``cv2`` module injected
into ``sys.modules`` so the Laplacian-blur / absdiff-shake / luminance-exposure
aggregation and threshold mapping are tested without decoding real video.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from core.quality_analyzer import QualityAnalyzer, _span_bounds
from core.schema import CutSegment

# ---------------------------------------------------------------------------
# Span bound extraction
# ---------------------------------------------------------------------------


def test_span_bounds_from_tuple():
    assert _span_bounds((2.5, 4.5)) == (2.5, 4.5)
    assert _span_bounds([1.0, 3.0]) == (1.0, 3.0)


def test_span_bounds_from_cut_segment():
    seg = CutSegment(start=1.0, end=3.5, action="keep")
    assert _span_bounds(seg) == (1.0, 3.5)


# ---------------------------------------------------------------------------
# Fallback paths
# ---------------------------------------------------------------------------


def test_analyze_returns_empty_when_cv2_missing(monkeypatch):
    monkeypatch.setattr("core.quality_analyzer.opencv_available", lambda: False)
    qa = QualityAnalyzer()
    assert qa.analyze(Path("x.mp4")) == []
    assert qa.used_fallback is True
    assert "opencv not installed" in qa.last_error


def test_analyze_returns_empty_when_no_frames(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2(frames=[]))
    qa = QualityAnalyzer()
    assert qa.analyze(Path("x.mp4")) == []
    assert qa.used_fallback is True
    assert "No frames" in qa.last_error


# ---------------------------------------------------------------------------
# Real path (scripted cv2)
# ---------------------------------------------------------------------------


def test_analyze_scores_blur_shake_exposure_per_span(monkeypatch):
    # Three frames: sharp->blurry (lap 90/40/20, avg 50 < 60 => blurry),
    # shaking (diff 0/5/10, avg 5 > 4 => shaky), well-exposed (lum ~0.5).
    frames = [
        _Frame(mean=128.0, lap=90.0, diff=0.0),
        _Frame(mean=128.0, lap=40.0, diff=5.0),
        _Frame(mean=128.0, lap=20.0, diff=10.0),
    ]
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2(frames=frames, fps=1.0))
    qa = QualityAnalyzer()
    metrics = qa.analyze(Path("x.mp4"), segments=[(0.0, 3.0)])

    assert len(metrics) == 1
    m = metrics[0]
    assert m.start == 0.0 and m.end == 3.0
    assert abs(m.blur_score - 50.0) < 1e-3
    assert abs(m.shake_score - 5.0) < 1e-3
    assert abs(m.exposure_score - 1.0) < 0.01  # 128/255 ~ 0.502 -> near-perfect
    assert m.is_blurry is True
    assert m.has_shake is True
    assert m.exposure_bad is False
    assert m.flags == ["blurry", "shaky"]
    assert qa.used_fallback is False


def test_analyze_skips_spans_without_sampled_frames(monkeypatch):
    frames = [_Frame(mean=128.0, lap=100.0, diff=0.0)]
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2(frames=frames, fps=1.0))
    qa = QualityAnalyzer()
    metrics = qa.analyze(Path("x.mp4"), segments=[(0.0, 1.0), (50.0, 60.0)])
    assert len(metrics) == 1  # the far-future span has no frames in it
    assert metrics[0].start == 0.0


def test_analyze_default_span_covers_whole_video(monkeypatch):
    frames = [
        _Frame(mean=255.0, lap=30.0, diff=0.0),  # overexposed (lum 1.0)
        _Frame(mean=255.0, lap=30.0, diff=0.0),
    ]
    monkeypatch.setitem(sys.modules, "cv2", _fake_cv2(frames=frames, fps=1.0))
    qa = QualityAnalyzer()
    metrics = qa.analyze(Path("x.mp4"))
    assert len(metrics) == 1
    assert metrics[0].start == 0.0
    assert metrics[0].end == 1.0  # default span runs to the last sampled frame
    assert metrics[0].exposure_bad is True  # |1.0 - 0.5| beyond tolerance
    assert metrics[0].is_blurry is True  # lap 30 < 60


# ---------------------------------------------------------------------------
# Fake cv2
# ---------------------------------------------------------------------------


class _Frame:
    """Minimal stand-in for a numpy frame with the attributes OpenCV reads."""

    def __init__(self, mean: float, lap: float, diff: float) -> None:
        self._mean = mean  # mean luminance on a 0-255 scale
        self._lap = lap  # Laplacian variance (blur)
        self._diff = diff  # |prev - cur| mean motion (shake)

    def mean(self) -> float:
        return self._mean


class _Lap:
    def __init__(self, value: float) -> None:
        self._value = value

    def var(self) -> float:
        return self._value


class _Diff:
    def __init__(self, value: float) -> None:
        self._value = value

    def mean(self) -> float:
        return self._value


class _FakeCap:
    def __init__(self, frames: list, fps: float) -> None:
        self._frames = list(frames)
        self._fps = fps
        self._i = 0

    def get(self, prop: int) -> float:
        return self._fps  # FPS feed; frame-count prop is unused by the analyzer

    def read(self):
        if self._i < len(self._frames):
            frame = self._frames[self._i]
            self._i += 1
            return True, frame
        return False, None

    def release(self) -> None:
        pass


def _fake_cv2(frames: list, fps: float = 30.0) -> SimpleNamespace:
    def _video_capture(path):
        return _FakeCap(frames, fps)

    return SimpleNamespace(
        CAP_PROP_FPS=0,
        CAP_PROP_FRAME_COUNT=1,
        CV_64F=6,
        COLOR_BGR2GRAY=6,
        VideoCapture=_video_capture,
        cvtColor=lambda frame, code: frame,  # gray == frame in the fake
        Laplacian=lambda gray, ddepth: _Lap(gray._lap),
        absdiff=lambda a, b: _Diff(b._diff),
    )
