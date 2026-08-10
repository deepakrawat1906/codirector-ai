"""OpenCV-based video quality analysis (Phase 5).

Samples frames with OpenCV and scores each requested span for **blur**
(variance of the Laplacian), **camera shake** (mean frame-to-frame motion) and
**exposure** (mean luminance vs. an ideal 0.5). Every span becomes a
:class:`~core.schema.QualityMetrics` with boolean flags derived from thresholds,
so the edit engine can prefer keeping sharp, steady, well-exposed footage.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.schema import QualityMetrics

# Thresholds on normalized 0–255 grayscale metrics.
BLUR_LAPLACIAN_THRESHOLD = 60.0  # variance of Laplacian below this reads as blurry
SHAKE_MEAN_THRESHOLD = 4.0  # mean |prev - cur| pixel delta above this reads as shaky
EXPOSURE_TOLERANCE = 0.25  # |luminance - 0.5| beyond this reads as badly exposed


def opencv_available() -> bool:
    """Return True when ``cv2`` is importable."""
    try:
        import cv2  # noqa: F401

        return True
    except ImportError:
        return False


def _span_bounds(span: Any) -> tuple[float, float]:
    """Pull (start, end) from a CutSegment-like object or a (start, end) tuple."""
    if isinstance(span, (tuple, list)) and len(span) >= 2:
        return float(span[0]), float(span[1])
    return float(span.start), float(span.end)


class QualityAnalyzer:
    """Scores video spans for blur, shake and exposure using OpenCV."""

    def __init__(
        self,
        *,
        blur_threshold: float = BLUR_LAPLACIAN_THRESHOLD,
        shake_threshold: float = SHAKE_MEAN_THRESHOLD,
        exposure_tolerance: float = EXPOSURE_TOLERANCE,
        sample_fps: float = 2.0,
    ) -> None:
        self.blur_threshold = blur_threshold
        self.shake_threshold = shake_threshold
        self.exposure_tolerance = exposure_tolerance
        self.sample_fps = sample_fps
        self.last_error: str | None = None
        self.used_fallback: bool = False

    def analyze(self, video_path: Path | str, segments: Iterable[Any] | None = None) -> list[QualityMetrics]:
        """Return quality metrics per span (or one span over the whole video).

        Returns an empty list when OpenCV is unavailable or no frames can be
        read; :attr:`last_error` / :attr:`used_fallback` describe why.
        """
        self.last_error = None
        self.used_fallback = False
        if not opencv_available():
            self.used_fallback = True
            self.last_error = "opencv not installed — quality analysis skipped."
            return []

        import cv2

        rows: list[tuple[float, float, float, float]] = []  # (t, blur, lum, shake)
        cap = cv2.VideoCapture(str(Path(video_path)))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, round(fps / max(self.sample_fps, 0.1)))
            frame_idx = 0
            prev_gray = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    lum = float(gray.mean() / 255.0)
                    shake = 0.0 if prev_gray is None else float(cv2.absdiff(prev_gray, gray).mean())
                    prev_gray = gray
                    rows.append((frame_idx / fps, blur, lum, shake))
                frame_idx += 1
        finally:
            cap.release()

        if not rows:
            self.used_fallback = True
            self.last_error = "No frames could be read for quality analysis."
            return []

        spans = list(segments) if segments else [(0.0, rows[-1][0])]
        metrics: list[QualityMetrics] = []
        for span in spans:
            start, end = _span_bounds(span)
            in_span = [(b, l, s) for t, b, l, s in rows if start <= t < end]
            if not in_span:
                continue
            blurs = [b for b, _, _ in in_span]
            lums = [l for _, l, _ in in_span]
            shakes = [s for _, _, s in in_span]
            blur = sum(blurs) / len(blurs)
            lum = sum(lums) / len(lums)
            shake = sum(shakes) / len(shakes)
            exposure = max(0.0, min(1.0, 1.0 - abs(lum - 0.5) * 2.0))
            metrics.append(
                QualityMetrics(
                    start=round(start, 3),
                    end=round(end, 3),
                    blur_score=round(blur, 3),
                    shake_score=round(shake, 3),
                    exposure_score=round(exposure, 3),
                    is_blurry=blur < self.blur_threshold,
                    has_shake=shake > self.shake_threshold,
                    exposure_bad=exposure < (1.0 - self.exposure_tolerance),
                )
            )
        return metrics
