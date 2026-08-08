"""Unit tests for the Phase 5 shot-boundary detector.

The real PySceneDetect path is exercised with a scripted fake module injected
into ``sys.modules``; the deterministic ~5s mock grid is tested directly and
via the ImportError / failure fallback paths. No real videos are decoded.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.scene_detector import SceneDetector, _mock_scene_boundaries

# ---------------------------------------------------------------------------
# Mock grid (deterministic fallback)
# ---------------------------------------------------------------------------


def test_mock_scene_boundaries_interior_points_only():
    bounds = _mock_scene_boundaries(20.0)
    assert bounds == [5.0, 10.0, 15.0]
    assert 0.0 not in bounds  # opening is not a boundary
    assert 20.0 not in bounds  # closing is not a boundary


def test_mock_scene_boundaries_zero_duration_is_empty():
    assert _mock_scene_boundaries(0.0) == []
    assert _mock_scene_boundaries(-3.0) == []


def test_mock_scene_boundaries_stops_before_end():
    # 10.5s of footage -> interior cuts at 5.0 and 10.0 only (no cut at 15.0).
    assert _mock_scene_boundaries(10.5) == [5.0, 10.0]


# ---------------------------------------------------------------------------
# Fallback paths
# ---------------------------------------------------------------------------


def test_detect_falls_back_when_scenedetect_missing(monkeypatch):
    monkeypatch.setattr("core.scene_detector.scenedetect_available", lambda: False)
    detector = SceneDetector()
    bounds = detector.detect(Path("x.mp4"), duration_sec=20.0)
    assert bounds == [5.0, 10.0, 15.0]
    assert detector.used_fallback is True
    assert "scenedetect not installed" in detector.last_error


def test_detect_falls_back_when_detection_fails(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("decoder exploded")

    fake = SimpleNamespace(
        open_video=_boom,
        ContentDetector=object,
        SceneManager=object,
    )
    monkeypatch.setitem(sys.modules, "scenedetect", fake)
    monkeypatch.setattr("core.scene_detector.scenedetect_available", lambda: True)
    detector = SceneDetector()
    bounds = detector.detect(Path("x.mp4"), duration_sec=20.0)
    assert bounds == [5.0, 10.0, 15.0]
    assert detector.used_fallback is True
    assert "Scene detection failed" in detector.last_error


def test_detect_falls_back_when_no_cuts_found(monkeypatch):
    fake = _fake_scenedetect(scenes=[])
    monkeypatch.setitem(sys.modules, "scenedetect", fake)
    monkeypatch.setattr("core.scene_detector.scenedetect_available", lambda: True)
    detector = SceneDetector()
    bounds = detector.detect(Path("x.mp4"), duration_sec=20.0)
    assert bounds == [5.0, 10.0, 15.0]
    assert detector.used_fallback is True
    assert "No scene changes detected" in detector.last_error


# ---------------------------------------------------------------------------
# Real path (scripted scenedetect)
# ---------------------------------------------------------------------------


def test_detect_returns_real_interior_boundaries(monkeypatch):
    scenes = [
        [_FakeTime(3.0), _FakeTime(8.0)],
        [_FakeTime(8.0), _FakeTime(16.0)],
        [_FakeTime(16.0), _FakeTime(20.0)],
    ]
    monkeypatch.setitem(sys.modules, "scenedetect", _fake_scenedetect(scenes=scenes))
    monkeypatch.setattr("core.scene_detector.scenedetect_available", lambda: True)
    detector = SceneDetector()
    bounds = detector.detect(Path("x.mp4"), duration_sec=20.0)
    assert bounds == [3.0, 8.0, 16.0]  # sorted, interior only, rounded
    assert detector.used_fallback is False
    assert detector.last_error is None


def test_detect_clamps_boundaries_to_duration(monkeypatch):
    # A cut past the probed duration must not survive the interior filter.
    scenes = [[_FakeTime(5.0), _FakeTime(25.0)]]
    monkeypatch.setitem(sys.modules, "scenedetect", _fake_scenedetect(scenes=scenes))
    monkeypatch.setattr("core.scene_detector.scenedetect_available", lambda: True)
    bounds = SceneDetector().detect(Path("x.mp4"), duration_sec=20.0)
    assert bounds == [5.0]


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeTime:
    def __init__(self, seconds: float) -> None:
        self._seconds = seconds

    def get_seconds(self) -> float:
        return self._seconds


def _fake_scenedetect(scenes):
    """Build a scripted ``scenedetect`` module namespace.

    ``scenes`` is a list of ``[start, end]`` time-like lists; each scene is
    subscriptable so ``scene[0].get_seconds()`` works as in the real API.
    """

    class _FakeManager:
        def __init__(self) -> None:
            self._scenes = scenes

        def add_detector(self, detector) -> None:
            pass

        def detect_scenes(self, video, show_progress: bool = False) -> None:
            pass

        def get_scene_list(self):
            return self._scenes

    class _FakeContentDetector:
        def __init__(self, threshold: float = 27.0) -> None:
            self.threshold = threshold

    return SimpleNamespace(
        open_video=lambda path: "video",
        ContentDetector=_FakeContentDetector,
        SceneManager=_FakeManager,
    )


@pytest.mark.parametrize("duration", [0.0, 5.0])
def test_mock_scene_boundaries_short_clips_have_no_cuts(duration):
    # Footage shorter than one grid step produces no interior cuts.
    assert _mock_scene_boundaries(duration) == []
