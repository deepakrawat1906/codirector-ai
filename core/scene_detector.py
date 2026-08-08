"""PySceneDetect shot-boundary engine (Phase 5).

Detects natural cut points with scenedetect's :class:`ContentDetector` and
returns them as a sorted list of interior boundary timestamps. When scenedetect
is missing or fails, a deterministic ~5s grid is returned so the edit engine
always has a shot structure to hang its cuts on.
"""

from __future__ import annotations

from pathlib import Path

_MOCK_SCENE_STEP_SEC = 5.0


def scenedetect_available() -> bool:
    """Return True when the ``scenedetect`` package is importable."""
    try:
        import scenedetect  # noqa: F401

        return True
    except ImportError:
        return False


def _mock_scene_boundaries(duration_sec: float) -> list[float]:
    """Deterministic fallback: a cut every ~5s (interior points only)."""
    duration = max(float(duration_sec), 0.0)
    if duration <= 0:
        return []
    bounds: list[float] = []
    t = _MOCK_SCENE_STEP_SEC
    while t < duration - 1e-6:
        bounds.append(round(t, 3))
        t += _MOCK_SCENE_STEP_SEC
    return bounds


class SceneDetector:
    """Thin facade over scenedetect with a deterministic fallback."""

    def __init__(self, threshold: float = 27.0) -> None:
        self.threshold = threshold
        self.last_error: str | None = None
        self.used_fallback: bool = False

    def detect(self, video_path: Path | str, duration_sec: float | None = None) -> list[float]:
        """Return interior shot-boundary timestamps for ``video_path``.

        Always returns a list; on real detection the source is scenedetect, on
        any failure or absence the deterministic grid is returned and
        :attr:`used_fallback` is set.
        """
        self.last_error = None
        self.used_fallback = False
        duration = max(float(duration_sec or 0.0), 0.0)

        if not scenedetect_available():
            self.used_fallback = True
            self.last_error = "scenedetect not installed — using a deterministic cut grid."
            return _mock_scene_boundaries(duration)

        try:
            from scenedetect import ContentDetector, SceneManager, open_video

            video = open_video(str(Path(video_path)))
            manager = SceneManager()
            manager.add_detector(ContentDetector(threshold=self.threshold))
            manager.detect_scenes(video, show_progress=False)
            boundaries = sorted(
                {
                    round(scene[0].get_seconds(), 3)
                    for scene in manager.get_scene_list()
                    if 0 < scene[0].get_seconds() < duration - 1e-6
                }
            )
            if not boundaries:
                self.used_fallback = True
                self.last_error = "No scene changes detected — using a deterministic cut grid."
                return _mock_scene_boundaries(duration)
            return boundaries
        except Exception as exc:  # noqa: BLE001 — model/tool failures degrade gracefully
            self.used_fallback = True
            self.last_error = f"Scene detection failed ({exc}) — using a deterministic cut grid."
            return _mock_scene_boundaries(duration)
