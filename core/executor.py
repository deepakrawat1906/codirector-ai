"""FFmpeg render executor (Phase 4).

Turns an approved :class:`~core.schema.EditPlan` into a rendered video:

* **Segment slicing** — each non-``cut`` segment is re-encoded with identical
  settings (libx264 + AAC) so every piece is concatenation-compatible. ``keep``
  is copied at source speed, ``speed_up`` uses ``setpts`` + ``atempo``, and
  ``zoom_in`` renders as a subtle static zoom at reduced speed (a cheap,
  robust stand-in for ``zoompan``).
* **Downbeat snapping** — cut/speed boundaries are re-aligned onto a beat grid
  (Phase 3 already snaps; this hardens it at render time).
* **Caption burn-in** — ``Caption`` list + ``config/caption_styles.yaml`` are
  rendered to an ``.ass`` subtitle file and burned via the ``subtitles``
  filter (requires a libass-enabled ffmpeg).
* **Concatenation** — segments are joined through the ``concat`` demuxer file
  list with Windows-safe paths, then the captions pass re-encodes the final
  file when captions are present.

Everything runs as ``subprocess``; a ``progress`` callback lets the Streamlit
UI drive ``st.progress``. Failures raise :class:`RenderError` with the
offending ffmpeg stderr tail.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import yaml

from core.schema import Caption, CutSegment, EditPlan

ProgressCB = Callable[[float, str], None]

_CONCAT_CODECS = [
    "-c:v", "libx264",
    "-preset", "veryfast",
    "-crf", "23",
    "-pix_fmt", "yuv420p",
    "-c:a", "aac",
    "-b:a", "128k",
    "-ar", "44100",
    "-ac", "2",
]

_ZOOM = 1.08  # zoom_in scale factor


class RenderError(Exception):
    """An ffmpeg invocation or render-pipeline failure with a user-facing message."""


def ffmpeg_available() -> bool:
    """Return True when ``ffmpeg`` (and ``ffprobe``) are on PATH."""
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


# ---------------------------------------------------------------------------
# Downbeat snapping (render-time hardening)
# ---------------------------------------------------------------------------


def snap_segments_to_beats(
    segments: list[CutSegment],
    beats: list[float],
    tolerance: float = 0.15,
) -> list[CutSegment]:
    """Move non-``keep`` segment starts onto the nearest beat within tolerance.

    The beat grid comes from Librosa (Phase 2); Phase 3 already snaps edit
    boundaries, so this re-aligns the *render* cuts so no clip begins between
    beats.
    """
    if not beats:
        return segments
    snapped: list[CutSegment] = []
    for seg in segments:
        if seg.action != "keep":
            for beat in beats:
                if (
                    abs(beat - seg.start) <= tolerance
                    and (not snapped or beat >= snapped[-1].end - 1e-6)
                    and beat < seg.end
                ):
                    seg = seg.model_copy(update={"start": round(beat, 3)})
                    break
        snapped.append(seg)
    return snapped


# ---------------------------------------------------------------------------
# ASS caption generation (config/caption_styles.yaml -> .ass)
# ---------------------------------------------------------------------------


def load_caption_styles() -> dict:
    """Load the caption style presets from ``config/caption_styles.yaml``."""
    path = Path(__file__).resolve().parent.parent / "config" / "caption_styles.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return (yaml.safe_load(fh) or {}).get("styles", {})


def _hex_to_ass(hex_color: str) -> str:
    """'#RRGGBB' -> '&H00BBGGRR' — ASS stores colors as opaque ABGR."""
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}"
    return "&H00FFFFFF"


def _shadow_to_ass(colors: dict) -> str:
    """'rgba(r,g,b,a)' -> '&HAABBGGRR' with alpha flipped (00=opaque, FF=clear)."""
    m = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*([\d.]+))?\s*\)", colors.get("shadow", ""))
    if not m:
        return "&H80000000"
    r, g, b = (int(m.group(i)) for i in (1, 2, 3))
    alpha = int((1 - float(m.group(4) if m.group(4) else "1.0")) * 255)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _ass_timestamp(seconds: float) -> str:
    """Float seconds -> ASS 'H:MM:SS.cc'."""
    seconds = max(float(seconds), 0.0)
    cs = round(seconds * 100)
    h, rem = divmod(cs, 360_000)
    m, rem = divmod(rem, 6_000)
    s, centi = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{centi:02d}"


def _ass_escape(text: str) -> str:
    """Escape ASS override-tag metacharacters and normalize newlines."""
    return (
        text.replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r", "")
        .replace("\n", "\\N")
    )


def _ass_align(x_pos: str | None, y_pos: str | None) -> int:
    """Map (x, y) safe-zone labels to an ASS alignment code (1–9 keypad)."""
    x = x_pos or "center"
    row = {
        "top": 7,
        "upper_third": 7,
        "center": 4,
        "center_lower": 4,
        "bottom_safe": 1,
        "bottom": 1,
    }.get(y_pos or "bottom_safe", 1)
    col = {"left": 0, "center": 1, "right": 2}.get(x, 1)
    return row + col


def _margins(y_pos: str, zone: dict, width: int, height: int) -> tuple[int, int, int]:
    """Safe-zone fractions -> (MarginL, MarginR, MarginV) in pixels."""
    side = int(zone.get("side_margin", 0.05) * width)
    top = int(zone.get("top_margin", 0.12) * height)
    bottom = int(zone.get("bottom_margin", 0.10) * height)
    if y_pos in ("top", "upper_third"):
        return side, side, top
    if y_pos in ("center", "center_lower"):
        return side, side, bottom
    return side, side, bottom


def build_ass(
    captions: list[Caption],
    styles: dict,
    *,
    width: int = 1920,
    height: int = 1080,
) -> str:
    """Render a styled ``.ass`` subtitle file for a caption list."""
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
                "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
                "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
        ]
    )
    style_lines: list[str] = []
    seen: set[str] = set()
    for cap in captions:
        name = cap.style_preset
        if name in seen:
            continue
        seen.add(name)
        style = styles.get(name, next(iter(styles.values())))
        font = style.get("font", {})
        colors = style.get("colors", {})
        pos = style.get("auto_positioning", {})
        y_pos = pos.get("y", "bottom_safe")
        align = _ass_align(pos.get("x", "center"), y_pos)
        ml, mr, mv = _margins(y_pos, pos.get("safe_zones", {}), width, height)
        style_lines.append(
            "Style: {},{},{},{},{},{},{},-1,0,0,0,100,100,0,0,1,{},{},{},{},{},{},1".format(
                name,
                font.get("family", "sans-serif"),
                font.get("size_px", 72),
                _hex_to_ass(colors.get("primary", "#FFFFFF")),
                "&H000000FF",
                _hex_to_ass(colors.get("outline", "#000000")),
                _shadow_to_ass(colors),
                3,
                2,
                align,
                ml,
                mr,
                mv,
            )
        )

    events = ["", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for cap in captions:
        style = styles.get(cap.style_preset, {})
        text = cap.text
        if style.get("effects", {}).get("uppercase"):
            text = text.upper()
        align = _ass_align(cap.x_pos, cap.y_pos)
        events.append(
            f"Dialogue: 0,{_ass_timestamp(cap.start)},{_ass_timestamp(cap.end)},"
            f"{cap.style_preset},,0,0,0,,{{\\an{align}}}{_ass_escape(text)}"
        )

    return "\n".join([header, *style_lines, *events, ""])


# ---------------------------------------------------------------------------
# Concat file list
# ---------------------------------------------------------------------------


def _concat_entry(path: Path) -> str:
    """Windows-safe ``file '…'`` line: forward slashes, no drive-letter issues."""
    return f"file '{str(path).replace(chr(92), '/')}'"


def write_concat_list(segment_paths: list[Path], list_path: Path) -> Path:
    """Write a ``concat`` demuxer file list for the given segment files."""
    Path(list_path).write_text("\n".join(_concat_entry(p) for p in segment_paths) + "\n", encoding="utf-8")
    return list_path


# ---------------------------------------------------------------------------
# Render executor
# ---------------------------------------------------------------------------


def _atempo_chain(speed: float) -> str:
    """Chain ``atempo`` filters — each stage only supports 0.5–2.0."""
    speed = float(speed)
    if 0.5 <= speed <= 2.0:
        return f"atempo={speed:.4f}"
    parts: list[str] = []
    remaining = speed
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


class RenderExecutor:
    """Slices, transforms, captions and concatenates an :class:`EditPlan`."""

    def __init__(self, output_dir: Path | str = "outputs", work_dir: Path | str | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.work_dir = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="codirector_render_"))
        self.work_dir.mkdir(parents=True, exist_ok=True)

    # -- public API ---------------------------------------------------------

    def render(
        self,
        plan: EditPlan,
        source_video: Path | str,
        *,
        output_path: Path | str | None = None,
        beats: list[float] | None = None,
        captions: list[Caption] | None = None,
        progress: ProgressCB | None = None,
    ) -> dict:
        """Render ``plan`` against ``source_video`` and return a report dict.

        Raises:
            RenderError: ffmpeg missing, source missing, empty/wholly-cut plan,
                or any ffmpeg step returning non-zero.
        """
        if not ffmpeg_available():
            raise RenderError("ffmpeg/ffprobe not found on PATH — install FFmpeg to render.")
        # Resolve to absolute paths up front: ffmpeg runs with cwd=work_dir, so a
        # relative source (e.g. the UI's temp/upload) would resolve against the
        # render temp dir and fail. Absolute paths are also immune to spaces in
        # the filename when passed as a single argv element.
        src = Path(source_video).resolve()
        if not src.exists():
            raise RenderError(f"Source video not found: {src}")
        if not plan.timeline:
            raise RenderError("EditPlan has no timeline segments to render.")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = (Path(output_path) if output_path else self.output_dir / f"{src.stem}_cut.mp4").resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        source_duration = self._probe_duration(src)
        segments = [s for s in plan.timeline if s.action != "cut"]
        cut_count = len(plan.timeline) - len(segments)
        if source_duration:
            # The plan may exceed the real clip (e.g. mock analysis always spans
            # 120s) — clamp to the source so no segment renders past EOF.
            segments = [s for s in segments if s.start < source_duration - 1e-6]
            segments = [s.model_copy(update={"end": min(s.end, source_duration)}) for s in segments]
            segments = [s for s in segments if s.end > s.start + 1e-6]
        if not segments:
            raise RenderError("Every timeline segment is 'cut' or beyond the source — nothing to render.")
        if beats:
            segments = snap_segments_to_beats(segments, beats)

        self._clean_work()
        seg_paths: list[Path] = []
        total = len(segments)
        for i, seg in enumerate(segments):
            self._notify(progress, 0.05 + 0.75 * (i / total), f"Rendering segment {i + 1}/{total} ({seg.action})")
            seg_path = Path(f"seg_{i:03d}.mp4")  # relative to work_dir
            self._render_segment(seg, src, seg_path)
            seg_paths.append(seg_path)

        # Work-dir files are absolute for the Python side; ffmpeg gets cwd=work_dir
        # so relative paths also resolve there. The subtitles filter arg must stay
        # relative to avoid drive-letter ':' parsing in the filter graph.
        list_path = self.work_dir / "concat.txt"
        write_concat_list(seg_paths, list_path)
        concat_path = self.work_dir / "concat.mp4"
        self._notify(progress, 0.85, "Concatenating segments…")
        self._concat(list_path, concat_path)

        final = output_path
        if captions:
            self._notify(progress, 0.92, "Burning captions…")
            ass_rel = Path("captions.ass")
            (self.work_dir / ass_rel).write_text(build_ass(captions, load_caption_styles()), encoding="utf-8")
            self._burn_subtitles(concat_path, ass_rel, final)
        else:
            shutil.move(str(concat_path), str(final))

        duration = self._probe_duration(final)
        self._notify(progress, 1.0, "Done")
        return {
            "output_path": str(final),
            "output_duration_sec": duration,
            "source_duration_sec": source_duration,
            "segments_in_plan": len(plan.timeline),
            "segments_rendered": len(segments),
            "cut_segments_skipped": cut_count,
            "beats_snapped": beats is not None,
            "captions_burned": bool(captions),
        }

    # -- ffmpeg steps -------------------------------------------------------

    def _render_segment(self, seg: CutSegment, src: Path, out: Path) -> None:
        args = ["ffmpeg", "-y", "-ss", f"{seg.start:.3f}", "-i", str(src), "-t", f"{seg.duration:.3f}"]
        vf, af = self._segment_filters(seg)
        if vf:
            args += ["-vf", vf]
        if af:
            args += ["-af", af]
        args += [*_CONCAT_CODECS, "-avoid_negative_ts", "make_zero", str(out)]
        self._run(args)

    @staticmethod
    def _segment_filters(seg: CutSegment) -> tuple[str, str]:
        """Video/audio filter args for a segment's action."""
        speed = seg.speed_factor or 1.0
        if seg.action == "speed_up":
            return f"setpts=PTS/{speed}", _atempo_chain(speed)
        if seg.action == "zoom_in":
            vf = (
                f"setpts=PTS/{speed},"
                f"scale=ceil(iw*{_ZOOM}/2)*2:ceil(ih*{_ZOOM}/2)*2,"
                f"crop=trunc(iw/{_ZOOM}/2)*2:trunc(ih/{_ZOOM}/2)*2"
            )
            return vf, _atempo_chain(speed)
        return "", ""

    def _concat(self, list_path: Path, out: Path) -> None:
        self._run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_path), "-fflags", "+genpts", "-c", "copy", "-movflags", "+faststart", str(out)]
        )

    def _burn_subtitles(self, src: Path, ass_path: Path, out: Path) -> None:
        # ass_path is relative to work_dir (cwd), so no drive-letter escaping.
        self._run(
            ["ffmpeg", "-y", "-i", str(src), "-vf", f"subtitles={ass_path}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(out)]
        )

    # -- helpers ------------------------------------------------------------

    def _run(self, args: list[str]) -> subprocess.CompletedProcess:
        proc = subprocess.run(args, cwd=self.work_dir, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or "").strip().splitlines()[-12:])
            raise RenderError(f"ffmpeg exited {proc.returncode}: {tail}")
        return proc

    def _probe_duration(self, path: Path) -> float | None:
        try:
            proc = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return float(proc.stdout.strip()) if proc.returncode == 0 else None
        except (subprocess.SubprocessError, ValueError):
            return None

    def _clean_work(self) -> None:
        for old in self.work_dir.glob("seg_*.mp4"):
            old.unlink()

    @staticmethod
    def _notify(progress: ProgressCB | None, fraction: float, message: str) -> None:
        if progress:
            progress(min(max(fraction, 0.0), 1.0), message)
