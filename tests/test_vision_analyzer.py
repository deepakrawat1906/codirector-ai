"""Unit tests for the Phase 5 CLIP + YOLOv8 vision analyzer.

Model loading is never triggered in these tests: the mock fallback is exercised
directly (``force_mock`` / unavailable imports), and the real inference paths
are scripted with fake ``transformers`` / ``torch`` / ``ultralytics`` modules
injected into ``sys.modules``. ``_sample_frames`` is stubbed so no video is
decoded.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from core.schema import QualityMetrics
from core.vision_analyzer import (
    CANDIDATE_TAGS,
    VisionAnalyzer,
    transformers_available,
    ultralytics_available,
)

# ---------------------------------------------------------------------------
# Availability probes
# ---------------------------------------------------------------------------


def _block_import(monkeypatch, name: str) -> None:
    """Make ``import <name>`` raise ImportError for the duration of the test."""
    import builtins

    real_import = builtins.__import__

    def fake_import(mod, globals=None, locals=None, fromlist=(), level=0):
        if mod == name:
            raise ImportError(f"No module named {name}")
        return real_import(mod, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_transformers_available_probe(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace())
    assert transformers_available() is True
    _block_import(monkeypatch, "transformers")
    assert transformers_available() is False


def test_ultralytics_available_probe(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace())
    assert ultralytics_available() is True
    _block_import(monkeypatch, "ultralytics")
    assert ultralytics_available() is False


# ---------------------------------------------------------------------------
# Mock fallback
# ---------------------------------------------------------------------------


def test_force_mock_returns_deterministic_vision():
    va = VisionAnalyzer()
    vision = va.analyze(Path("clip.mp4"), duration_sec=12.0, force_mock=True)
    assert vision.video_title == "clip.mp4"
    assert vision.duration_sec == 12.0
    assert vision.scene_tags == ["indoor scene", "talking head"]
    assert vision.objects == ["person"]
    assert vision.source == "mock"
    assert va.used_fallback is True
    assert "mock vision context" in va.last_error


def test_fallback_when_models_unavailable(monkeypatch):
    monkeypatch.setattr("core.vision_analyzer.transformers_available", lambda: False)
    monkeypatch.setattr("core.vision_analyzer.ultralytics_available", lambda: False)
    vision = VisionAnalyzer().analyze(Path("clip.mp4"), duration_sec=5.0)
    assert vision.source == "mock"
    assert vision.scene_tags == ["indoor scene", "talking head"]


def test_force_mock_merges_scene_and_quality_context():
    va = VisionAnalyzer()
    quality = [QualityMetrics(start=0.0, end=4.0, is_blurry=True)]
    vision = va.analyze(
        Path("clip.mp4"),
        scene_boundaries=[2.0, 6.0],
        quality=quality,
        force_mock=True,
    )
    assert vision.scene_boundaries == [2.0, 6.0]
    assert vision.quality == quality
    assert vision.source == "mock"


# ---------------------------------------------------------------------------
# Real path — scripted models
# ---------------------------------------------------------------------------


def _stub_sampling(monkeypatch, frames=("f0", "f1", "f2")):
    monkeypatch.setattr("core.vision_analyzer._sample_frames", lambda *a, **k: list(frames))
    monkeypatch.setattr("core.vision_analyzer.transformers_available", lambda: True)
    monkeypatch.setattr("core.vision_analyzer.ultralytics_available", lambda: True)


def test_clip_tags_aggregate_most_common_labels(monkeypatch):
    # Best tag index per frame: talking head, food, talking head -> top tags.
    _stub_sampling(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        _fake_transformers(logits_per_frame=[0, 3, 0]),
    )
    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        _fake_ultralytics(
            {"f0": ["person"], "f1": ["person", "laptop"], "f2": ["laptop"]}
        ),
    )
    vision = VisionAnalyzer().analyze(Path("clip.mp4"), duration_sec=6.0)
    assert vision.scene_tags[0] == "talking head"
    assert "food" in vision.scene_tags
    assert vision.objects == ["laptop", "person"]  # sorted, capped
    assert vision.source == "real"
    assert vision.duration_sec == 6.0


def test_clip_failure_uses_mock_tags(monkeypatch):
    _stub_sampling(monkeypatch)

    def _load_fail(*args, **kwargs):
        raise RuntimeError("cannot download weights")

    fake = SimpleNamespace(
        CLIPModel=SimpleNamespace(from_pretrained=_load_fail),
        CLIPProcessor=SimpleNamespace(from_pretrained=_load_fail),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "ultralytics", _fake_ultralytics({"f0": ["person"]}))
    va = VisionAnalyzer()
    vision = va.analyze(Path("clip.mp4"), duration_sec=6.0)
    assert vision.scene_tags == ["indoor scene", "talking head"]  # mock tags
    assert vision.source == "mock"
    assert "CLIP inference failed" in va.last_error


def test_yolo_failure_uses_mock_objects(monkeypatch):
    _stub_sampling(monkeypatch)

    def _yolo_fail(*args, **kwargs):
        raise RuntimeError("bad gpu")

    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers([0, 0, 0]))
    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=_yolo_fail),
    )
    va = VisionAnalyzer()
    vision = va.analyze(Path("clip.mp4"), duration_sec=6.0)
    assert vision.objects == ["person"]  # mock objects
    assert "YOLO inference failed" in va.last_error
    # Any model fallback marks the whole result mock so callers never trust it.
    assert vision.source == "mock"


def test_yolo_dedupes_and_caps_objects(monkeypatch):
    _stub_sampling(monkeypatch)
    monkeypatch.setitem(sys.modules, "transformers", _fake_transformers([0, 0, 0]))
    names_by_frame = {
        "f0": ["person", "car"],
        "f1": ["person", "car", "truck"],
        "f2": ["dog", "cat"],
    }
    monkeypatch.setitem(sys.modules, "ultralytics", _fake_ultralytics(names_by_frame))
    vision = VisionAnalyzer().analyze(Path("clip.mp4"), duration_sec=6.0)
    assert vision.objects[0] == "car"  # sorted alphabetically
    assert len(vision.objects) <= 5  # capped at 5


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Best:
    def __init__(self, indices) -> None:
        self._indices = list(indices)

    def __iter__(self):
        return iter(self._indices)

    def __getitem__(self, i):
        return self._indices[i]


class _FakeLogits:
    def __init__(self, best_indices) -> None:
        self._best = _Best(best_indices)

    def argmax(self, dim=-1):
        return self._best


def _fake_transformers(logits_per_frame):
    """Scripted transformers: best-tag index per frame -> ``logits_per_frame``."""

    class _FakeCLIP:
        def eval(self) -> None:
            pass

        def __call__(self, **kwargs):
            return SimpleNamespace(logits_per_image=_FakeLogits(list(logits_per_frame)))

    class _FakeCLIPModel:
        @staticmethod
        def from_pretrained(name):
            return _FakeCLIP()

    class _FakeCLIPProcessor:
        def __call__(self, **kwargs):
            return {}

        @staticmethod
        def from_pretrained(name):
            return _FakeCLIPProcessor()

    return SimpleNamespace(
        CLIPModel=_FakeCLIPModel,
        CLIPProcessor=_FakeCLIPProcessor,
    )


class _FakeBox:
    def __init__(self, cls) -> None:
        self.cls = cls  # numpy-array-like index, int() must work


def _fake_ultralytics(names_by_frame):
    """Scripted ultralytics: map each frame value -> visible object names.

    ``names_by_frame`` is a dict of frame value (as yielded by ``_sample_frames``)
    to a list of object class names visible in that frame.
    """
    catalog = [*CANDIDATE_TAGS, "person", "laptop", "car", "truck", "dog", "cat"]
    name_by_index = {i: name for i, name in enumerate(catalog)}
    index_by_name = {name: i for i, name in enumerate(catalog)}

    class _FakeYolo:
        def __init__(self, model_path) -> None:
            self.model_path = model_path

        def __call__(self, frame, verbose: bool = False):
            boxes = [_FakeBox(cls=index_by_name[name]) for name in names_by_frame.get(frame, [])]
            return [SimpleNamespace(boxes=boxes, names=dict(name_by_index))]

    return SimpleNamespace(YOLO=_FakeYolo)
