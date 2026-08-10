"""CLIP + YOLOv8 visual context analyzer (Phase 5).

Samples frames from the video and runs:

* **CLIP** zero-shot classification against a fixed tag vocabulary to describe
  the scene (``scene_tags``), and
* **YOLOv8** object detection to list visible subject classes (``objects``).

Both model paths are optional: when transformers / ultralytics are missing, the
model weights can't be fetched, or inference fails, a deterministic mock is
returned so the pipeline (and the Ollama prompt) always has visual context.
Frame sampling is capped so a CPU-only machine stays responsive.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from core.schema import VisionAnalysis

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
YOLO_MODEL_NAME = "yolov8n.pt"

# Upper bound on frames fed to the models (12 frames ≈ a few seconds of CLIP on CPU).
MAX_SAMPLE_FRAMES = 12

# Zero-shot tag vocabulary used for every video (keeps CLIP warm across runs).
CANDIDATE_TAGS = [
    "talking head",
    "outdoor scene",
    "indoor scene",
    "food",
    "city street",
    "nature",
    "text overlay",
    "crowd",
    "product close-up",
    "screen recording",
]

# Deterministic fallback (matches the project's mock-data convention).
_MOCK_TAGS = ["indoor scene", "talking head"]
_MOCK_OBJECTS = ["person"]


def transformers_available() -> bool:
    try:
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401

        return True
    except ImportError:
        return False


def _sample_frames(video_path: Path | str, duration_sec: float | None, sample_every: float, limit: int) -> list:
    """Decode evenly spaced BGR→RGB frames (capped at ``limit``)."""
    try:
        import cv2
    except ImportError:
        return []
    cap = cv2.VideoCapture(str(video_path))
    frames: list = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration = duration_sec or (total / fps if fps else 0.0)
        step = max(1, round(fps * max(sample_every, 0.5)))
        max_frames = min(limit, max(1, int(duration / max(sample_every, 0.5))))
        for i in range(max_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


class VisionAnalyzer:
    """Composes CLIP tags + YOLO objects into a :class:`VisionAnalysis`."""

    def __init__(
        self,
        *,
        clip_model: str = CLIP_MODEL_NAME,
        yolo_model: str = YOLO_MODEL_NAME,
        candidate_tags: list[str] | None = None,
        sample_every: float = 2.0,
    ) -> None:
        self.clip_model = clip_model
        self.yolo_model = yolo_model
        self.candidate_tags = candidate_tags or CANDIDATE_TAGS
        self.sample_every = sample_every
        self.last_error: str | None = None
        self.used_fallback: bool = False
        self._clip = None
        self._clip_processor = None
        self._yolo = None

    def analyze(
        self,
        video_path: Path | str,
        *,
        duration_sec: float | None = None,
        scene_boundaries: list[float] | None = None,
        quality: list | None = None,
        force_mock: bool = False,
    ) -> VisionAnalysis:
        """Return a combined :class:`VisionAnalysis` for ``video_path``.

        Pass ``force_mock=True`` to skip model loading entirely (tests / instant
        previews). ``scene_boundaries`` and ``quality`` (from SceneDetector /
        QualityAnalyzer) are merged into the same model.
        """
        self.last_error = None
        self.used_fallback = False
        video_title = Path(video_path).name
        duration = max(float(duration_sec or 0.0), 0.0)

        if force_mock or not (transformers_available() and ultralytics_available()):
            self.used_fallback = True
            self.last_error = "CLIP/YOLO unavailable — using mock vision context."
            return VisionAnalysis(
                video_title=video_title,
                duration_sec=duration,
                scene_boundaries=scene_boundaries or [],
                scene_tags=list(_MOCK_TAGS),
                objects=list(_MOCK_OBJECTS),
                quality=quality or [],
                source="mock",
            )

        frames = _sample_frames(video_path, duration, self.sample_every, MAX_SAMPLE_FRAMES)
        tags = self._clip_tags(frames)
        objects = self._yolo_objects(frames)
        return VisionAnalysis(
            video_title=video_title,
            duration_sec=duration,
            scene_boundaries=scene_boundaries or [],
            scene_tags=tags,
            objects=objects,
            quality=quality or [],
            source="real" if not self.used_fallback else "mock",
        )

    # -- CLIP ---------------------------------------------------------------

    def _clip_tags(self, frames: list) -> list[str]:
        if not frames:
            self.used_fallback = True
            return list(_MOCK_TAGS)
        try:
            if self._clip is None:
                from transformers import CLIPModel, CLIPProcessor

                self._clip_processor = CLIPProcessor.from_pretrained(self.clip_model)
                self._clip = CLIPModel.from_pretrained(self.clip_model)
                self._clip.eval()
            import torch

            inputs = self._clip_processor(
                text=self.candidate_tags,
                images=frames,
                return_tensors="pt",
                padding=True,
            )
            with torch.no_grad():
                logits = self._clip(**inputs).logits_per_image  # (n_frames, n_tags)
            best = logits.argmax(dim=-1)
            counts = Counter(self.candidate_tags[int(i)] for i in best)
            return [tag for tag, _ in counts.most_common(3)]
        except Exception as exc:  # noqa: BLE001 — model/tool failures degrade gracefully
            self.used_fallback = True
            self.last_error = f"CLIP inference failed ({exc}) — mock tags used."
            return list(_MOCK_TAGS)

    # -- YOLO ---------------------------------------------------------------

    def _yolo_objects(self, frames: list) -> list[str]:
        if not frames:
            return list(_MOCK_OBJECTS)
        try:
            if self._yolo is None:
                from ultralytics import YOLO

                self._yolo = YOLO(self.yolo_model)
            names: set[str] = set()
            for frame in frames:
                results = self._yolo(frame, verbose=False)
                for result in results:
                    if getattr(result, "boxes", None) is None:
                        continue
                    for box in result.boxes:
                        cls = int(box.cls)
                        names.add(result.names.get(cls, "object"))
            return sorted(names)[:5]
        except Exception as exc:  # noqa: BLE001 — model/tool failures degrade gracefully
            self.used_fallback = True
            self.last_error = f"YOLO inference failed ({exc}) — mock objects used."
            return list(_MOCK_OBJECTS)
