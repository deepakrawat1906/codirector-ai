"""Unit tests for the Phase 2 audio analyzer (Whisper + Librosa).

Synthetic WAV files are generated in-memory (stdlib `wave` + numpy) so the
Librosa real paths run deterministically without any media fixtures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core import audio_analyzer as aa
from core.schema import TranscriptSegment

SR = 22050


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------


def _write_wav(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    import wave

    pcm = np.clip(samples, -1.0, 1.0)
    frames = (pcm * 32767).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(frames)


def _sine(seconds: float, sr: int = SR, freq: float = 440.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def _click_track(seconds: float, sr: int = SR, bpm: float = 120.0, click_ms: int = 30) -> np.ndarray:
    """A metronome click track at ``bpm`` — ideal for beat detection tests."""
    y = np.zeros(int(seconds * sr))
    interval = 60.0 / bpm
    click_len = int(sr * click_ms / 1000)
    for i in range(int(seconds / interval)):
        start = int(i * interval * sr)
        y[start : start + click_len] = 0.9
    return y


# ---------------------------------------------------------------------------
# Mock fallback
# ---------------------------------------------------------------------------


def test_mock_analysis_structure():
    analysis = aa.generate_mock_audio_analysis("clip.mp4", duration_sec=120.0)
    assert analysis.source == "mock"
    assert analysis.video_title == "clip.mp4"
    assert len(analysis.transcript) == 5
    assert all(isinstance(s, TranscriptSegment) for s in analysis.transcript)
    assert analysis.bpm == 96.0
    assert analysis.beats and analysis.downbeats
    assert len(analysis.downbeats) <= len(analysis.beats)


def test_mock_analysis_silence_regions_respect_min_duration():
    analysis = aa.generate_mock_audio_analysis("clip.mp4", duration_sec=120.0)
    assert all(r.duration >= 1.5 for r in analysis.silence_regions)


def test_mock_analysis_scales_to_duration():
    short = aa.generate_mock_audio_analysis("a.mp4", duration_sec=60.0)
    long = aa.generate_mock_audio_analysis("a.mp4", duration_sec=300.0)
    assert long.duration_sec > short.duration_sec
    assert len(long.beats) > len(short.beats)


def test_mock_analysis_zero_duration_defaults():
    analysis = aa.generate_mock_audio_analysis("a.mp4")
    assert analysis.duration_sec >= 30.0


# ---------------------------------------------------------------------------
# Real Librosa paths
# ---------------------------------------------------------------------------


def test_energy_detects_silence_gap(tmp_path):
    pytest.importorskip("librosa")
    wav = tmp_path / "tone_silence_tone.wav"
    tone = _sine(3.0)
    gap = np.zeros(int(2.0 * SR))
    _write_wav(wav, np.concatenate([tone, gap, tone]))

    silence, energy = aa.analyze_audio_energy(wav)
    assert any(r.duration >= 1.5 for r in silence)
    assert len(energy) >= 1


def test_bpm_detection_on_click_track(tmp_path):
    pytest.importorskip("librosa")
    wav = tmp_path / "clicks.wav"
    _write_wav(wav, _click_track(seconds=12.0, bpm=120.0))

    bpm, beats, downbeats = aa.extract_bpm_and_beats(wav)
    assert 100 <= bpm <= 140, f"expected ~120 BPM, got {bpm}"
    assert len(beats) >= 10
    assert len(downbeats) >= 2


def test_analyze_returns_real_analysis_on_synthetic_wav(tmp_path, monkeypatch):
    pytest.importorskip("librosa")
    monkeypatch.setattr(aa, "transcribe_audio", lambda *a, **k: [])
    wav = tmp_path / "real.wav"
    _write_wav(wav, _click_track(seconds=10.0, bpm=120.0))

    analyzer = aa.AudioAnalyzer()
    analysis = analyzer.analyze(wav)
    assert analysis.source == "real"
    assert analysis.duration_sec > 0
    assert analysis.bpm > 0
    assert analyzer.last_error is None


def test_analyze_falls_back_to_mock_on_librosa_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(aa, "transcribe_audio", lambda *a, **k: [])

    def boom(path):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(aa, "analyze_audio_energy", boom)
    monkeypatch.setattr(aa, "extract_bpm_and_beats", boom)
    wav = tmp_path / "broken.wav"
    _write_wav(wav, _sine(2.0))

    analyzer = aa.AudioAnalyzer()
    analysis = analyzer.analyze(wav)
    assert analysis.source == "mock"
    assert analyzer.last_error is not None


def test_analyze_missing_file_falls_back_to_mock(tmp_path):
    analyzer = aa.AudioAnalyzer()
    analysis = analyzer.analyze(tmp_path / "does_not_exist.mp4")
    assert analysis.source == "mock"
    assert analyzer.last_error is not None
    assert analysis.video_title == "does_not_exist.mp4"


def test_merge_frame_runs_empty():
    assert aa._merge_frame_runs(np.zeros(100, dtype=bool), SR, 512) == []


# ---------------------------------------------------------------------------
# Whisper transcription (optional — skipped when whisper/torch unavailable)
# ---------------------------------------------------------------------------


def test_transcribe_real_with_whisper(tmp_path):
    pytest.importorskip("whisper")
    wav = tmp_path / "tone.wav"
    _write_wav(wav, _sine(3.0))

    segments = aa.transcribe_audio(wav, model_size="tiny")
    assert isinstance(segments, list)
    for seg in segments:
        assert isinstance(seg, TranscriptSegment)
        assert seg.end > seg.start
