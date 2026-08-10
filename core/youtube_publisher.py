"""YouTube chapter markers + guarded publish (Phase 6).

Two pieces live here:
  * :class:`ChapterGenerator` — asks Ollama to split a transcript into 3-6
    titled chapters with timestamps, with a deterministic mock fallback so it
    never crashes when Ollama is offline.
  * :class:`YoutubePublisher` — uploads a finished render to YouTube only when
    the Google API client is installed AND a token file is present; otherwise
    it returns a mock report with the exact steps to go live, so the feature
    degrades gracefully on a local, zero-API-cost box.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from core.schema import AudioAnalysis
from models.ollama_client import OllamaClient

CHAPTER_MODEL = os.environ.get("OLLAMA_CHAPTER_MODEL", "mistral")
YOUTUBE_TOKEN_ENV = "YOUTUBE_TOKEN_FILE"

_MOCK_CHAPTER_TITLES = ("Hook", "Main content", "Wrap-up")

CHAPTER_SYSTEM_PROMPT = """\
You are CoDirector AI's chapter editor. Given a transcript with timestamps, \
split it into 3-6 titled YouTube chapters.
Return ONLY a JSON object. No markdown, no code fences, no commentary.
The JSON must match this exact structure:
{
  "chapters": [
    {"start": <seconds float>, "title": "<short chapter title>"}
  ]
}
RULES:
- start is the second the chapter begins; the first chapter starts at 0.
- Titles are short (<= 4 words), scannable, non-clickbaity.
- Cover the whole video; keep chapters in chronological order.
- If the transcript is empty or too short for chapters, return {"chapters": []}.
"""


def youtube_available() -> bool:
    """True when the Google API client and a credentials file are present."""
    try:
        import googleapiclient  # noqa: F401
        from google.oauth2.credentials import Credentials  # noqa: F401
    except ImportError:
        return False
    token_path = os.environ.get(YOUTUBE_TOKEN_ENV, "")
    return bool(token_path) and Path(token_path).exists()


def format_chapters(chapters: list[dict]) -> str:
    """Render chapters as YouTube description markers (``0:00 Title``)."""
    lines = []
    for chapter in chapters:
        start = float(chapter.get("start", 0.0))
        title = str(chapter.get("title", ""))
        minutes, seconds = divmod(int(start), 60)
        lines.append(f"{minutes}:{seconds:02d} {title}")
    return "\n".join(lines)


class ChapterGenerator:
    """Splits a transcript into timestamped chapters via the local Ollama engine."""

    def __init__(self, client: OllamaClient | None = None, model: str = CHAPTER_MODEL) -> None:
        self.client = client or OllamaClient()
        self.model = model
        self.last_error: str | None = None
        self.used_fallback: bool = False

    def generate(self, analysis: AudioAnalysis) -> list[dict]:
        """Return ``[{"start": float, "title": str}]``; deterministic mock on any failure."""
        self.last_error = None
        self.used_fallback = False
        if not analysis.transcript:
            return self._fallback("no transcript — mock chapters used.", analysis.duration_sec)
        transcript_text = "\n".join(f"[{seg.start:.2f}s] {seg.text}" for seg in analysis.transcript)
        try:
            payload = self.client.generate_json(
                system=CHAPTER_SYSTEM_PROMPT,
                prompt=f"TRANSCRIPT:\n{transcript_text}\n\nVIDEO DURATION: {analysis.duration_sec:.1f}s",
                model=self.model,
            )
            chapters = _normalize_chapters(payload)
            if not chapters:
                raise ValueError("model returned no chapters")
            return chapters
        except Exception as exc:  # noqa: BLE001 — any failure degrades to mock
            return self._fallback(f"chapter generation failed ({exc}) — mock chapters used.", analysis.duration_sec)

    def _fallback(self, reason: str, duration_sec: float) -> list[dict]:
        self.used_fallback = True
        self.last_error = reason
        return _mock_chapters(duration_sec)


def _normalize_chapters(payload: Any) -> list[dict]:
    """Validate/normalize the model payload into a clean chapter list."""
    raw = payload.get("chapters") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        raise TypeError("payload missing chapters list")
    chapters: list[dict] = []
    for item in raw:
        if not isinstance(item, dict) or "start" not in item or "title" not in item:
            continue
        try:
            start = float(item["start"])
        except (TypeError, ValueError):
            continue
        title = str(item["title"]).strip()
        if start < 0 or not title:
            continue
        chapters.append({"start": round(start, 2), "title": title})
    chapters.sort(key=lambda chapter: chapter["start"])
    return chapters


def _mock_chapters(duration_sec: float) -> list[dict]:
    """Deterministic chapters spread evenly across the duration."""
    if duration_sec <= 0:
        return []
    step = duration_sec / len(_MOCK_CHAPTER_TITLES)
    return [
        {"start": round(i * step, 2), "title": title}
        for i, title in enumerate(_MOCK_CHAPTER_TITLES)
    ]


class YoutubePublisher:
    """Uploads a render to YouTube when credentials exist; mock report otherwise.

    The real path is exercised only when :func:`youtube_available` is true, so a
    local install without API credentials always gets a deterministic mock
    report instead of a crash.
    """

    def publish(
        self,
        video_path: str,
        *,
        title: str,
        description: str = "",
        chapters: list[dict] | None = None,
        privacy_status: str = "unlisted",
    ) -> dict:
        chapters = chapters or []
        if not youtube_available():
            return {
                "published": False,
                "status": "mock",
                "title": title,
                "chapters": chapters,
                "privacy_status": privacy_status,
                "notes": [
                    "Publishing skipped: YouTube API not configured.",
                    (
                        f"Set {YOUTUBE_TOKEN_ENV} to a saved token file and install "
                        "google-api-python-client + google-auth to enable real uploads."
                    ),
                ],
                "description_preview": format_chapters(chapters),
            }
        try:
            return self._upload_real(video_path, title=title, description=description, chapters=chapters, privacy_status=privacy_status)
        except Exception as exc:  # noqa: BLE001 — report, never raise, on upload failures
            return {"published": False, "status": "error", "error": str(exc), "title": title, "chapters": chapters}

    def _upload_real(
        self,
        video_path: str,
        *,
        title: str,
        description: str,
        chapters: list[dict],
        privacy_status: str,
    ) -> dict:
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload

        body = {
            "snippet": {
                "title": title,
                "description": f"{description}\n\n{format_chapters(chapters)}".strip(),
            },
            "status": {"privacyStatus": privacy_status, "selfDeclaredMadeForKids": False},
        }
        credentials = Credentials.from_authorized_user_file(os.environ[YOUTUBE_TOKEN_ENV])
        youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
        media = MediaFileUpload(video_path, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
        response = request.execute()
        return {
            "published": True,
            "status": "ok",
            "video_id": response.get("id"),
            "title": title,
            "privacy_status": privacy_status,
            "chapters": chapters,
            "url": f"https://www.youtube.com/watch?v={response.get('id')}",
        }
