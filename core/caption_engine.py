"""Intelligent caption engine (Phase 3.5).

Splits a transcript into timed captions, samples a frame mid-span, detects any
faces via MediaPipe, and places each caption in a safe zone that clears the
face (top margin or bottom, depending on frame composition). When MediaPipe or
the face model is unavailable the engine falls back to the style preset's
default safe zone, so the feature degrades gracefully on a local box.

Both ``render_srt`` and ``render_ass`` emit subtitle files from a caption list;
the ASS renderer reuses the executor's styling pipeline.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from core.executor import build_ass, load_caption_styles
from core.schema import AudioAnalysis, Caption

FACE_MODEL_NAME = "blaze_face_short_range.tflite"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    f"blaze_face_short_range/float16/latest/{FACE_MODEL_NAME}"
)
MODELS_DIR = Path("models")

# Safe-zone labels (``Caption.y_pos``) grouped by vertical region; used to pick
# an alternate placement when the default zone collides with a detected face.
_TOP_ZONES = ("top", "upper_third")
_BOTTOM_ZONES = ("bottom_safe", "bottom", "center_lower")


def mediapipe_available() -> bool:
    """True when the mediapipe package is importable (model checked separately)."""
    try:
        import mediapipe  # noqa: F401

        return True
    except ImportError:
        return False


def face_model_available() -> bool:
    """True when the on-demand face detector model has been downloaded."""
    return _model_path().exists()


def ensure_face_model() -> Path | None:
    """Download the MediaPipe face model on demand; returns its path or ``None``."""
    dest = _model_path()
    if dest.exists():
        return dest
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(FACE_MODEL_URL, dest)
        return dest if dest.exists() else None
    except (OSError, urllib.error.URLError):
        return None


def _model_path() -> Path:
    return MODELS_DIR / FACE_MODEL_NAME


class FaceDetector(Protocol):
    """Protocol for anything that returns face boxes at a timestamp.

    Boxes are normalized (x1, y1, x2, y2) in 0–1 frame coordinates.
    """

    def faces_at(self, seconds: float) -> list[tuple[float, float, float, float]]: ...


class MediaPipeFaceDetector:
    """MediaPipe Tasks FaceDetector over one video file (cv2 frame sampling)."""

    def __init__(self, video_path: Path | str) -> None:
        import cv2
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks.python import BaseOptions, vision

        self._vision = vision
        self._cap = cv2.VideoCapture(str(video_path))
        self._width = max(int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 1)
        self._height = max(int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 1)
        self._detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(_model_path())),
                min_detection_confidence=0.5,
            )
        )

    def faces_at(self, seconds: float) -> list[tuple[float, float, float, float]]:
        """Seek to ``seconds`` and return normalized face bounding boxes."""
        import cv2
        import mediapipe as mp

        self._cap.set(cv2.CAP_PROP_POS_MSEC, max(float(seconds), 0.0) * 1000.0)
        ok, frame = self._cap.read()
        if not ok:
            return []
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        w, h = self._width, self._height
        boxes: list[tuple[float, float, float, float]] = []
        for det in result.detections:
            bb = det.bounding_box
            boxes.append(
                (
                    bb.origin_x / w,
                    bb.origin_y / h,
                    (bb.origin_x + bb.width) / w,
                    (bb.origin_y + bb.height) / h,
                )
            )
        return boxes

    def close(self) -> None:
        self._detector.close()
        self._cap.release()


def _default_y(style_preset: str) -> str:
    """The style preset's default safe zone (falls back to bottom_safe)."""
    styles = load_caption_styles()
    style = styles.get(style_preset, next(iter(styles.values())))
    return style.get("auto_positioning", {}).get("y", "bottom_safe")


def _split_transcript(analysis: AudioAnalysis, style_preset: str) -> list[Caption]:
    """One caption per transcript segment, in playback order."""
    default_y = _default_y(style_preset)
    captions: list[Caption] = []
    for seg in analysis.transcript:
        text = " ".join(seg.text.split())
        if not text or seg.end <= seg.start:
            continue
        captions.append(
            Caption(
                start=seg.start,
                end=seg.end,
                text=text,
                x_pos="center",
                y_pos=default_y,
                style_preset=style_preset,
            )
        )
    return captions


def _avoid_faces(default_y: str, faces: list[tuple[float, float, float, float]]) -> str:
    """Return a caption y_pos that clears detected faces, or the default.

    A face collides when it sits in the same vertical half as the caption's
    default region AND horizontally overlaps the caption zone (the central 80%
    of the frame). The caption flips to the opposite region on collision.
    """
    region = "top" if default_y in _TOP_ZONES else "bottom"
    for x1, y1, x2, y2 in faces:
        face_region = "top" if y2 < 0.5 else "bottom"
        if face_region == region and x1 < 0.9 and x2 > 0.1:
            return "upper_third" if region == "bottom" else "bottom_safe"
    return default_y


class CaptionEngine:
    """Generates face-aware captions from a transcript + optional video frames.

    ``face_detector`` is injectable so tests can substitute a stub that returns
    deterministic face boxes without loading MediaPipe.
    """

    def __init__(self, face_detector: FaceDetector | None = None) -> None:
        self._face_detector = face_detector
        self.used_fallback: bool = False
        self.last_error: str | None = None
        self.repositioned: int = 0

    def generate(
        self,
        analysis: AudioAnalysis,
        *,
        video_path: str | Path | None = None,
        style_preset: str = "cinematic",
        force_mock: bool = False,
    ) -> list[Caption]:
        """Build timed captions from the transcript, positioned off faces."""
        self.used_fallback = False
        self.last_error = None
        self.repositioned = 0

        captions = _split_transcript(analysis, style_preset)
        if not captions:
            self.used_fallback = True
            self.last_error = "no transcript — no captions generated."
            return captions

        detector = self._resolve_detector(video_path=video_path, force_mock=force_mock)
        if detector is None:
            return captions  # rule-based safe-zone placement is already applied

        result: list[Caption] = []
        try:
            for cap in captions:
                faces = detector.faces_at(cap.start + (cap.end - cap.start) / 2.0)
                y_pos = _avoid_faces(cap.y_pos, faces)
                if y_pos != cap.y_pos:
                    self.repositioned += 1
                    cap = cap.model_copy(update={"y_pos": y_pos})
                result.append(cap)
        finally:
            close = getattr(detector, "close", None)
            if callable(close):
                close()
        return result

    def _resolve_detector(self, *, video_path: str | Path | None, force_mock: bool) -> FaceDetector | None:
        if force_mock:
            self.used_fallback = True
            self.last_error = "face detection skipped (mock requested) — rule-based placement used."
            return None
        if self._face_detector is not None:
            return self._face_detector
        if video_path is None or not Path(video_path).exists():
            self.used_fallback = True
            self.last_error = "no video to sample — rule-based placement used."
            return None
        if not mediapipe_available():
            self.used_fallback = True
            self.last_error = "MediaPipe not installed — rule-based placement used."
            return None
        if not face_model_available() and ensure_face_model() is None:
            self.used_fallback = True
            self.last_error = "face model unavailable — rule-based placement used."
            return None
        return MediaPipeFaceDetector(video_path)


# ---------------------------------------------------------------------------
# Subtitle rendering (.srt / .ass)
# ---------------------------------------------------------------------------


def _srt_timestamp(seconds: float) -> str:
    """Float seconds -> SRT 'HH:MM:SS,mmm'."""
    ms = round(max(float(seconds), 0.0) * 1000)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, rem = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def render_srt(captions: list[Caption]) -> str:
    """Render a plain ``.srt`` subtitle file from a caption list."""
    blocks = []
    for index, cap in enumerate(captions, start=1):
        blocks.append(
            "\n".join(
                [
                    str(index),
                    f"{_srt_timestamp(cap.start)} --> {_srt_timestamp(cap.end)}",
                    cap.text.replace("\n", " "),
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_ass(captions: list[Caption], *, width: int = 1920, height: int = 1080) -> str:
    """Render a styled ``.ass`` subtitle file using the caption style presets."""
    return build_ass(captions, load_caption_styles(), width=width, height=height)
