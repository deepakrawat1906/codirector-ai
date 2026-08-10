"""Unit tests for the Phase 6 YouTube chapter generation + guarded publish.

Chapter generation is exercised against a scripted fake Ollama client; publish
always takes the mock path (no credentials) so tests never hit the network.
"""

from __future__ import annotations

from pathlib import Path

import core.youtube_publisher as ytp
from core.schema import AudioAnalysis, TranscriptSegment
from core.youtube_publisher import (
    ChapterGenerator,
    YoutubePublisher,
    format_chapters,
    youtube_available,
)
from models.ollama_client import OllamaError


def _analysis(transcript: list[TranscriptSegment] | None = None, duration: float = 40.0) -> AudioAnalysis:
    return AudioAnalysis(video_title="clip.mp4", duration_sec=duration, transcript=transcript or [])


class _FakeClient:
    """Scripted stand-in for OllamaClient — chapter payloads only."""

    def __init__(self, responses: list | None = None, errors: list | None = None) -> None:
        self.responses = list(responses or [])
        self.errors = list(errors or [])
        self.host = "http://fake:11434"
        self.model = "mistral"
        self.calls: list[dict] = []

    def generate_json(self, system: str, prompt: str, *, model: str | None = None, temperature: float = 0.2, num_predict: int = 2048) -> dict:
        self.calls.append({"system": system, "prompt": prompt})
        if self.errors:
            raise self.errors.pop(0)
        if not self.responses:
            raise OllamaError("no scripted responses left")
        return self.responses.pop(0)


# ---------------------------------------------------------------------------
# ChapterGenerator
# ---------------------------------------------------------------------------


def test_chapters_use_llm_output():
    client = _FakeClient(responses=[{"chapters": [{"start": 0.0, "title": "Hook"}, {"start": 12.5, "title": "Main"}]}])
    generator = ChapterGenerator(client=client)
    chapters = generator.generate(_analysis(transcript=[TranscriptSegment(start=0.0, end=10.0, text="intro")]))
    assert chapters == [{"start": 0.0, "title": "Hook"}, {"start": 12.5, "title": "Main"}]
    assert generator.used_fallback is False
    assert "TRANSCRIPT:" in client.calls[0]["prompt"]


def test_chapters_normalize_and_sort_dirty_payload():
    client = _FakeClient(
        responses=[
            {
                "chapters": [
                    {"start": 20.0, "title": "Wrap"},
                    {"start": 0.0, "title": "Hook"},
                    {"start": 12.0, "title": ""},  # blank title dropped
                    {"start": -3.0, "title": "bad"},  # negative dropped
                    {"foo": "bar"},  # malformed dropped
                ]
            }
        ]
    )
    generator = ChapterGenerator(client=client)
    chapters = generator.generate(_analysis(transcript=[TranscriptSegment(start=0.0, end=10.0, text="intro")]))
    assert chapters == [{"start": 0.0, "title": "Hook"}, {"start": 20.0, "title": "Wrap"}]


def test_chapters_fallback_when_no_transcript():
    generator = ChapterGenerator(client=_FakeClient())
    chapters = generator.generate(_analysis())
    assert generator.used_fallback is True
    assert generator.last_error is not None
    assert chapters == [{"start": 0.0, "title": "Hook"}, {"start": 13.33, "title": "Main content"}, {"start": 26.67, "title": "Wrap-up"}]


def test_chapters_fallback_on_llm_error():
    generator = ChapterGenerator(client=_FakeClient(errors=[OllamaError("boom")]))
    chapters = generator.generate(_analysis(transcript=[TranscriptSegment(start=0.0, end=10.0, text="intro")]))
    assert generator.used_fallback is True
    assert len(chapters) == 3
    assert chapters[0]["start"] == 0.0


def test_chapters_empty_when_duration_zero():
    generator = ChapterGenerator(client=_FakeClient())
    assert generator.generate(_analysis(duration=0.0)) == []


# ---------------------------------------------------------------------------
# format_chapters / availability / publish
# ---------------------------------------------------------------------------


def test_format_chapters_renders_mm_ss():
    chapters = [{"start": 0, "title": "Hook"}, {"start": 65, "title": "Main content"}]
    assert format_chapters(chapters) == "0:00 Hook\n1:05 Main content"


def test_youtube_available_false_without_token_file(monkeypatch):
    monkeypatch.setenv("YOUTUBE_TOKEN_FILE", str(Path("/nonexistent/token.json")))
    assert youtube_available() is False


def test_publish_returns_mock_report_without_credentials(monkeypatch):
    monkeypatch.setattr(ytp, "youtube_available", lambda: False)
    report = YoutubePublisher().publish(
        "/tmp/clip.mp4",
        title="Clip",
        chapters=[{"start": 0, "title": "Hook"}],
        privacy_status="unlisted",
    )
    assert report["published"] is False
    assert report["status"] == "mock"
    assert report["title"] == "Clip"
    assert "description_preview" in report
    assert any("YOUTUBE_TOKEN_FILE" in note for note in report["notes"])
