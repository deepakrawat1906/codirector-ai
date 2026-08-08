"""Audio analysis & beat-sync engine (Phase 2).

Real pipeline:
  * ``transcribe_audio``   — OpenAI Whisper, timestamped transcript segments.
  * ``analyze_audio_energy`` — Librosa RMS energy: silence isolation (>1.5s)
    and top-20% high-energy windows.
  * ``extract_bpm_and_beats`` — Librosa beat tracking: tempo, beats, and
    4/4 downbeats to snap cut points onto musical measures.

Whisper and Librosa are optional runtime dependencies: if either is missing,
FFmpeg isn't installed, or a media file can't be decoded, the analyzer degrades
to a deterministic mock ``AudioAnalysis`` so the UI always has something to
show (PROJECT_SPEC.md directive 3).
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np

from core.schema import AudioAnalysis, EnergyWindow, SilenceRegion, TranscriptSegment

# Optional heavy imports — resolved lazily so the app imports without them.
_WHISPER_MODELS: dict = {}


def is_librosa_available() -> bool:
    try:
        import librosa  # noqa: F401

        return True
    except ImportError:
        return False


def is_whisper_available() -> bool:
    try:
        import whisper  # noqa: F401

        return True
    except ImportError:
        return False


def ffmpeg_available() -> bool:
    """True when an FFmpeg binary is on PATH (required to decode video files)."""
    return shutil.which("ffmpeg") is not None


def _librosa():
    if not is_librosa_available():
        raise RuntimeError("librosa is not installed. `pip install librosa`.")
    import librosa

    return librosa


def _whisper():
    if not is_whisper_available():
        raise RuntimeError("openai-whisper is not installed. `pip install openai-whisper`.")
    import whisper

    return whisper


# ---------------------------------------------------------------------------
# Mock fallback
# ---------------------------------------------------------------------------

_MOCK_NARRATION = [
    "So today we are testing something completely new, and honestly I had no idea what to expect.",
    "The setup itself took way longer than I planned, which is kind of the theme of this video.",
    "And then everything went sideways in the best possible way — I still can't quite believe it.",
    "Here is the moment you have all been waiting for, the part that ties the whole story together.",
    "Thanks so much for watching all the way to the end — if you enjoyed this, subscribe for part two.",
]


def generate_mock_audio_analysis(video_title: str, duration_sec: float = 0.0) -> AudioAnalysis:
    """Deterministic offline analysis used when Whisper/Librosa/FFmpeg are unavailable.

    Produces a plausible transcript, silence gaps, high-energy windows and a
    96 BPM beat grid scaled to ``duration_sec``.
    """
    duration = max(float(duration_sec), 30.0) if duration_sec else 120.0

    # Transcript: spread the canned narration across the timeline.
    n_lines = len(_MOCK_NARRATION)
    seg_dur = duration / n_lines
    transcript = []
    for i, text in enumerate(_MOCK_NARRATION):
        start = i * seg_dur
        end = (i + 1) * seg_dur
        transcript.append(
            TranscriptSegment(start=round(start, 2), end=round(end, 2), text=text, confidence=0.9)
        )

    # Silence gaps between narration lines (last 15% of each segment).
    silence_regions = []
    for i in range(1, n_lines):
        start = i * seg_dur - seg_dur * 0.15
        end = i * seg_dur + seg_dur * 0.10
        if end - start >= 1.5:
            silence_regions.append(SilenceRegion(start=round(start, 2), end=round(end, 2)))

    # High-energy windows: middle third of odd narration lines.
    high_energy_windows = []
    for i in range(0, n_lines, 2):
        start = i * seg_dur + seg_dur * 0.35
        end = i * seg_dur + seg_dur * 0.6
        high_energy_windows.append(
            EnergyWindow(start=round(start, 2), end=round(end, 2), peak_rms=0.82, label="high_energy")
        )

    # 96 BPM beat grid with a 4/4 downbeat every fourth beat.
    bpm = 96.0
    beat_interval = 60.0 / bpm
    beats = [round(i * beat_interval, 3) for i in range(int(duration / beat_interval) + 1)]
    downbeats = beats[::4]

    return AudioAnalysis(
        video_title=video_title,
        duration_sec=round(duration, 2),
        transcript=transcript,
        silence_regions=silence_regions,
        high_energy_windows=high_energy_windows,
        bpm=bpm,
        beats=beats,
        downbeats=downbeats,
        source="mock",
    )


# ---------------------------------------------------------------------------
# Energy + BPM (Librosa)
# ---------------------------------------------------------------------------

def _merge_frame_runs(binary: np.ndarray, sr: float, hop_length: int) -> list[tuple[float, float]]:
    """Convert a boolean per-frame mask into contiguous (start, end) time runs."""
    if not np.any(binary):
        return []
    padded = np.concatenate(([0], binary.astype(int), [0]))
    changes = np.flatnonzero(np.diff(padded))
    intervals = []
    for start_idx, end_idx in zip(changes[0::2], changes[1::2]):
        start = float(start_idx * hop_length / sr)
        end = float((end_idx - 1) * hop_length / sr)
        if end > start:
            intervals.append((round(start, 3), round(end, 3)))
    return intervals


def analyze_audio_energy(audio_path: Path, min_silence_sec: float = 1.5) -> tuple[list[SilenceRegion], list[EnergyWindow]]:
    """Compute silence regions (>= ``min_silence_sec``) and top-20% energy windows.

    Returns ``(silence_regions, high_energy_windows)`` as validated Pydantic models.
    """
    librosa = _librosa()
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    rms = librosa.feature.rms(y=y)[0]
    hop_length = 512
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    # --- Silence: RMS below -40 dB ---
    silence_mask = rms < 0.01
    silence_regions = [
        SilenceRegion(start=s, end=e)
        for s, e in _merge_frame_runs(silence_mask, sr, hop_length)
        if e - s >= min_silence_sec
    ]

    # --- High energy: frames in the top 20% of RMS ---
    threshold = float(np.percentile(rms, 80))
    energy_mask = rms >= threshold
    # Dilate by a few frames so brief RMS dips inside a loud plateau don't
    # fragment the mask into sub-window slivers.
    energy_mask = np.convolve(energy_mask.astype(int), np.ones(7, dtype=int), mode="same") > 0
    high_energy_windows = []
    for s, e in _merge_frame_runs(energy_mask, sr, hop_length):
        if e - s < 0.15:
            continue  # drop sub-150ms blips
        peak = float(np.max(rms[(times >= s) & (times <= e)])) if np.any((times >= s) & (times <= e)) else 0.0
        peak_norm = round(min(max(peak, 0.0), 1.0), 3)
        high_energy_windows.append(EnergyWindow(start=s, end=e, peak_rms=peak_norm, label="high_energy"))

    return silence_regions, high_energy_windows


def extract_bpm_and_beats(audio_path: Path) -> tuple[float, list[float], list[float]]:
    """Detect tempo and beat grid; derive 4/4 downbeats for cut snapping.

    Returns ``(bpm, beats_sec, downbeats_sec)``.
    """
    librosa = _librosa()
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.asarray(tempo).item() if hasattr(tempo, "item") else tempo)
    beats = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr)]
    downbeats = beats[::4]  # 4/4 assumption for Phase 2; real meter detection later
    return tempo, beats, downbeats


# ---------------------------------------------------------------------------
# Transcription (Whisper)
# ---------------------------------------------------------------------------

def transcribe_audio(audio_path: Path, model_size: str = "base", language: str | None = None) -> list[TranscriptSegment]:
    """Transcribe with OpenAI Whisper and return timestamped segments."""
    whisper = _whisper()

    model = _WHISPER_MODELS.get(model_size)
    if model is None:
        model = whisper.load_model(model_size)
        _WHISPER_MODELS[model_size] = model  # cached per process

    result = model.transcribe(str(audio_path), language=language, verbose=False)
    segments: list[TranscriptSegment] = []
    for seg in result.get("segments", []):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        avg_logprob = seg.get("avg_logprob")
        confidence = round(float(min(max(math.exp(avg_logprob), 0.0), 1.0)), 3) if avg_logprob is not None else 1.0
        segments.append(
            TranscriptSegment(
                start=round(float(seg["start"]), 2),
                end=round(float(seg["end"]), 2),
                text=text,
                confidence=confidence,
            )
        )
    return segments


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

class AudioAnalyzer:
    """Phase 2 analysis facade: real Whisper/Librosa path with mock fallback."""

    def __init__(self, whisper_model: str = "base", sample_rate: int = 22050) -> None:
        self.whisper_model = whisper_model
        self.sample_rate = sample_rate
        self.last_error: str | None = None

    def analyze(self, video_path: str | Path) -> AudioAnalysis:
        """Run the full analysis pipeline, degrading to mock on any failure."""
        self.last_error = None
        path = Path(video_path)
        title = path.name

        if not path.exists():
            self.last_error = f"File not found: {path}. Using mock analysis."
            return generate_mock_audio_analysis(title)

        try:
            duration = self._probe_duration(path)
            transcript = transcribe_audio(path, model_size=self.whisper_model) if is_whisper_available() else []
            silence_regions, energy_windows = analyze_audio_energy(path)
            bpm, beats, downbeats = extract_bpm_and_beats(path)
            return AudioAnalysis(
                video_title=title,
                duration_sec=round(duration, 2),
                transcript=transcript,
                silence_regions=silence_regions,
                high_energy_windows=energy_windows,
                bpm=round(bpm, 1),
                beats=beats,
                downbeats=downbeats,
                source="real",
            )
        except Exception as exc:  # noqa: BLE001 — any failure degrades to mock
            self.last_error = f"Audio analysis failed ({exc}). Using mock analysis."
            return generate_mock_audio_analysis(title, duration if "duration" in locals() else 0.0)

    def _probe_duration(self, path: Path) -> float:
        """Best-effort duration probe; returns 0.0 when the file can't be decoded."""
        if is_librosa_available():
            try:
                librosa = _librosa()
                y, sr = librosa.load(str(path), sr=self.sample_rate, mono=True)
                return float(len(y) / sr)
            except Exception:  # noqa: BLE001 — decode failure degrades to mock
                return 0.0
        return 0.0
