"""Unit + end-to-end tests for the Phase 4 FFmpeg render executor.

Unit tests (ASS generation, concat list, downbeat snap, error paths) never
invoke ffmpeg. The end-to-end tests generate a tiny testsrc2+sine clip with
ffmpeg and render it through the full pipeline; they skip when ffmpeg is
unavailable (e.g. a CI runner without it).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from core.executor import (
    RenderError,
    RenderExecutor,
    build_ass,
    ffmpeg_available,
    load_caption_styles,
    snap_segments_to_beats,
    write_concat_list,
)
from core.schema import Caption, CutSegment, EditPlan

# ---------------------------------------------------------------------------
# ASS caption generation
# ---------------------------------------------------------------------------


def test_build_ass_subtitles_basic():
    styles = load_caption_styles()
    caps = [
        Caption(start=0.2, end=3.5, text="The hook that changes everything", y_pos="center_lower", style_preset="shorts")
    ]
    ass = build_ass(caps, styles)
    assert "[Script Info]" in ass
    assert "PlayResX: 1920" in ass
    assert "[V4+ Styles]" in ass
    assert "Style: shorts," in ass
    assert "[Events]" in ass
    assert "Dialogue: 0,0:00:00.20,0:00:03.50,shorts,,0,0,0,," in ass
    # shorts preset has uppercase: true
    assert "THE HOOK THAT CHANGES EVERYTHING" in ass


def test_build_ass_escapes_override_metacharacters():
    styles = load_caption_styles()
    caps = [Caption(start=0.0, end=1.0, text="say {hello} \\ and\nnewline", y_pos="bottom_safe", style_preset="cinematic")]
    ass = build_ass(caps, styles)
    assert "say \\{hello\\}" in ass
    assert "newline" in ass


def test_build_ass_positions_match_alignment():
    styles = load_caption_styles()
    caps = [Caption(start=0.0, end=1.0, text="up", y_pos="upper_third", style_preset="bold")]
    ass = build_ass(caps, styles)
    # upper_third -> top-center -> \an8
    assert "{\\an8}UP" in ass


def test_build_ass_no_captions_still_valid():
    styles = load_caption_styles()
    ass = build_ass([], styles)
    assert "[Events]" in ass
    assert "Dialogue:" not in ass


# ---------------------------------------------------------------------------
# Concat file list (Windows path safety)
# ---------------------------------------------------------------------------


def test_write_concat_list_escapes_windows_paths(tmp_path):
    list_path = tmp_path / "concat.txt"
    paths = [Path(r"C:\temp dir\seg_000.mp4"), Path("seg_001.mp4")]
    write_concat_list(paths, list_path)
    text = list_path.read_text(encoding="utf-8")
    assert "file 'C:/temp dir/seg_000.mp4'" in text
    assert "file 'seg_001.mp4'" in text


# ---------------------------------------------------------------------------
# Downbeat snapping
# ---------------------------------------------------------------------------


def test_snap_segments_to_beats_moves_non_keep_starts():
    segments = [
        CutSegment(start=9.9, end=14.0, action="speed_up", speed_factor=1.8),
        CutSegment(start=14.0, end=20.0, action="keep"),
    ]
    out = snap_segments_to_beats(segments, beats=[10.0, 12.0])
    assert out[0].start == 10.0  # 9.9 within tolerance 0.15 of beat 10.0
    assert out[1].start == 14.0  # keep untouched


def test_snap_segments_to_beats_no_beats_is_noop():
    segments = [CutSegment(start=9.9, end=14.0, action="cut")]
    out = snap_segments_to_beats(segments, beats=[])
    assert out[0].start == 9.9


def test_snap_segments_to_beats_ignores_distant_beats():
    segments = [CutSegment(start=5.0, end=10.0, action="speed_up", speed_factor=1.8)]
    out = snap_segments_to_beats(segments, beats=[2.0, 9.9])
    # 5.0 is >0.15 from 2.0; 9.9 is not < seg.end check fails (9.9 < 10 ok, but 9.9-5.0 > tol)
    assert out[0].start == 5.0


# ---------------------------------------------------------------------------
# Error paths (no real ffmpeg needed)
# ---------------------------------------------------------------------------


def test_render_no_ffmpeg_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("core.executor.shutil.which", lambda _: None)
    plan = EditPlan(video_title="x", target_pacing="moderate", timeline=[], suggested_music_bpm=90, execution_mode="manual_approval")
    ex = RenderExecutor(work_dir=tmp_path / "work")
    with pytest.raises(RenderError, match="ffmpeg/ffprobe not found"):
        ex.render(plan, tmp_path / "src.mp4")


def test_render_missing_source_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("core.executor.shutil.which", lambda _: "ffmpeg")
    plan = EditPlan(
        video_title="x",
        target_pacing="moderate",
        timeline=[CutSegment(start=0.0, end=2.0, action="keep")],
        suggested_music_bpm=90,
        execution_mode="manual_approval",
    )
    ex = RenderExecutor(work_dir=tmp_path / "work")
    with pytest.raises(RenderError, match="Source video not found"):
        ex.render(plan, tmp_path / "missing.mp4")


def test_render_all_cut_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("core.executor.shutil.which", lambda _: "ffmpeg")
    (tmp_path / "src.mp4").write_bytes(b"")
    plan = EditPlan(
        video_title="x",
        target_pacing="moderate",
        timeline=[CutSegment(start=0.0, end=2.0, action="cut")],
        suggested_music_bpm=90,
        execution_mode="manual_approval",
    )
    ex = RenderExecutor(work_dir=tmp_path / "work")
    with pytest.raises(RenderError, match="nothing to render"):
        ex.render(plan, tmp_path / "src.mp4")


def test_render_empty_timeline_raises(monkeypatch, tmp_path):
    monkeypatch.setattr("core.executor.shutil.which", lambda _: "ffmpeg")
    (tmp_path / "src.mp4").write_bytes(b"")
    plan = EditPlan(video_title="x", target_pacing="moderate", timeline=[], suggested_music_bpm=90, execution_mode="manual_approval")
    ex = RenderExecutor(work_dir=tmp_path / "work")
    with pytest.raises(RenderError, match="no timeline segments"):
        ex.render(plan, tmp_path / "src.mp4")


# ---------------------------------------------------------------------------
# End-to-end render (real ffmpeg)
# ---------------------------------------------------------------------------


def _make_clip(tmp_path: Path, seconds: int = 6) -> Path:
    clip = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"testsrc2=duration={seconds}:size=320x240:rate=24",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(clip),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return clip


def _plan(*segments: dict) -> EditPlan:
    return EditPlan(
        video_title="src.mp4",
        target_pacing="moderate",
        timeline=[CutSegment(**s) for s in segments],
        suggested_music_bpm=90,
        execution_mode="manual_approval",
    )


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_end_to_end_speed_and_zoom(tmp_path):
    clip = _make_clip(tmp_path)
    plan = _plan(
        {"start": 0.0, "end": 2.0, "action": "keep"},
        {"start": 2.0, "end": 4.0, "action": "speed_up", "speed_factor": 1.8},
        {"start": 4.0, "end": 6.0, "action": "zoom_in", "speed_factor": 0.75},
    )
    ex = RenderExecutor(work_dir=tmp_path / "work")
    report = ex.render(plan, clip, output_path=tmp_path / "out.mp4", progress=lambda f, m: None)

    out = Path(report["output_path"])
    assert out.exists() and out.stat().st_size > 1000
    expected = 2.0 + 2.0 / 1.8 + 2.0 / 0.75  # 5.78s: keep + sped-up + slow-zoomed
    assert report["output_duration_sec"] is not None
    assert abs(report["output_duration_sec"] - expected) < 0.8
    assert report["segments_rendered"] == 3
    assert report["cut_segments_skipped"] == 0
    assert report["beats_snapped"] is False


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_excludes_cut_segments(tmp_path):
    clip = _make_clip(tmp_path)
    plan = _plan(
        {"start": 0.0, "end": 2.0, "action": "keep"},
        {"start": 2.0, "end": 4.0, "action": "cut"},
        {"start": 4.0, "end": 6.0, "action": "keep"},
    )
    ex = RenderExecutor(work_dir=tmp_path / "work")
    report = ex.render(plan, clip, output_path=tmp_path / "out.mp4")

    assert report["cut_segments_skipped"] == 1
    assert report["segments_rendered"] == 2
    # only the two keep spans remain -> ~4s, not 6s
    assert report["output_duration_sec"] is not None
    assert abs(report["output_duration_sec"] - 4.0) < 0.6


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_resolves_relative_source_with_spaces(tmp_path):
    """Regression: a relative source path with spaces in its name must render.

    The UI hands ``render()`` a relative ``temp/<upload name>`` path, and ffmpeg
    runs with ``cwd=work_dir``; the executor has to resolve the source to an
    absolute path (and pass it as a single argv element) or ffmpeg reports
    "No such file or directory".
    """
    clip = _make_clip(tmp_path, seconds=2)
    spaced = tmp_path / "my clip with spaces.mp4"
    clip.replace(spaced)
    rel_source = os.path.relpath(spaced)  # relative to the repo root cwd
    assert " " in rel_source

    plan = _plan({"start": 0.0, "end": 2.0, "action": "keep"})
    ex = RenderExecutor(work_dir=tmp_path / "work")
    report = ex.render(plan, rel_source, output_path=tmp_path / "out.mp4")

    out = Path(report["output_path"])
    assert out.exists() and out.stat().st_size > 1000


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_burns_captions(tmp_path):
    clip = _make_clip(tmp_path)
    plan = _plan(
        {"start": 0.0, "end": 2.0, "action": "keep"},
        {"start": 2.0, "end": 4.0, "action": "keep"},
        {"start": 4.0, "end": 6.0, "action": "keep"},
    )
    caps = [
        Caption(start=0.2, end=2.0, text="Hello world", y_pos="bottom_safe", style_preset="cinematic"),
        Caption(start=3.0, end=5.0, text="Subscribe", y_pos="upper_third", style_preset="bold"),
    ]
    ex = RenderExecutor(work_dir=tmp_path / "work")
    report = ex.render(plan, clip, output_path=tmp_path / "out.mp4", captions=caps)

    out = Path(report["output_path"])
    assert report["captions_burned"] is True
    assert out.exists() and out.stat().st_size > 1000
    # caption pass re-encodes but keeps total duration
    assert report["output_duration_sec"] is not None
    assert abs(report["output_duration_sec"] - 6.0) < 0.6


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_clamps_segments_to_source_duration(tmp_path):
    # Mock analysis always spans 120s but the clip is 6s — segments past EOF
    # must be dropped and the last one clamped so nothing renders off-clip.
    clip = _make_clip(tmp_path, seconds=6)
    plan = _plan(
        {"start": 0.0, "end": 4.0, "action": "keep"},
        {"start": 4.0, "end": 8.0, "action": "keep"},  # extends past 6s EOF
        {"start": 10.0, "end": 20.0, "action": "keep"},  # fully past EOF
    )
    ex = RenderExecutor(work_dir=tmp_path / "work")
    report = ex.render(plan, clip, output_path=tmp_path / "out.mp4")

    assert report["segments_rendered"] == 2  # 10-20s dropped entirely
    assert report["source_duration_sec"] == pytest.approx(6.0, abs=0.3)
    assert report["output_duration_sec"] is not None
    assert abs(report["output_duration_sec"] - 6.0) < 0.6


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_snaps_boundaries_to_beats(tmp_path):
    clip = _make_clip(tmp_path)
    plan = _plan(
        {"start": 0.0, "end": 3.0, "action": "keep"},
        {"start": 3.1, "end": 6.0, "action": "speed_up", "speed_factor": 1.8},
    )
    ex = RenderExecutor(work_dir=tmp_path / "work")
    report = ex.render(plan, clip, output_path=tmp_path / "out.mp4", beats=[3.0])

    assert report["beats_snapped"] is True
    out = Path(report["output_path"])
    assert out.exists()
