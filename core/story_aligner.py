"""Story alignment engine — script-guided story-driven editing.

Maps a raw Whisper transcript + scene cuts onto the sections/beats of a user
script (or a free-text outline) so the editing engine can reason about **what
was supposed to be said** rather than just *what was said*:

* **Beat matching** — each script beat is scored against the transcript with a
  token-level keyword overlap (Dice coefficient over content words). Beats are
  matched greedily in script order, so a beat can never "jump" ahead of its
  predecessor (Rule A — sequential story beats are preserved).
* **Off-script detection** — transcript spans that belong to no beat are
  emitted as ``off_script`` matches (rambling / filler), which the editing
  engine then cuts unless audio energy / vision flag an emotional moment.
* **Missing beats** — a beat with no transcript overlap at or above the
  confidence floor is emitted as ``missing`` so the UI can show what never
  made it onto tape.

The aligner is pure Python — no models, no network — so the whole workflow is
testable offline. ``generate_mock_story_matches`` provides a deterministic,
always-plausible mapping for instant offline previews.
"""

from __future__ import annotations

import re

from core.schema import AudioAnalysis, Script, StoryBeatMatch, TranscriptSegment

# Content words we never score (articles, pronouns, auxiliaries, …). Small and
# deliberately conservative — real filler words are the *signal* we want to
# surface as off-script, not hide.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "did", "do",
        "does", "for", "from", "had", "has", "have", "he", "her", "his", "i", "i'm", "if",
        "in", "is", "it", "its", "it's", "me", "my", "no", "not", "of", "on", "or", "our",
        "she", "so", "that", "the", "their", "them", "then", "there", "they", "this", "to",
        "too", "up", "us", "was", "we", "were", "what", "when", "where", "who", "will",
        "with", "you", "your", "you're", "you've", "got", "get",
    }
)

_WORD_RE = re.compile(r"[a-z']{2,}")


# ---------------------------------------------------------------------------
# Beat derivation (script or outline -> [(beat_id, text), …])
# ---------------------------------------------------------------------------


def script_to_beats(script: Script | None) -> list[tuple[str, str]]:
    """Derive (beat_id, text) pairs from a structured :class:`Script`.

    ``beat_id`` is the section type (``hook``/``intro``/``body``/``climax``/``outro``),
    which is unique per script by construction.
    """
    if script is None:
        return []
    return [(sec.section_type, sec.spoken_text) for sec in script.sections if sec.spoken_text.strip()]


def outline_to_beats(outline: str | None) -> list[tuple[str, str]]:
    """Split a free-text story/vlog outline into (beat_N, text) pairs.

    Blank lines separate beats. A single unbroken paragraph is split on
    sentence boundaries so a one-line outline still yields usable beats.
    """
    if not outline or not outline.strip():
        return []
    chunks = [c.strip() for c in outline.splitlines() if c.strip()]
    if len(chunks) == 1:
        chunks = [c.strip() for c in re.split(r"(?<=[.!?])\s+", chunks[0]) if c.strip()]
    if not chunks:
        chunks = [outline.strip()]
    return [(f"beat_{i + 1}", text) for i, text in enumerate(chunks)]


# ---------------------------------------------------------------------------
# Scoring primitives
# ---------------------------------------------------------------------------


def _content_words(text: str) -> list[str]:
    """Lowercased content-word tokens (stopwords dropped, short tokens kept)."""
    return [w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS]


def _dice_overlap(a: list[str], b: list[str]) -> float:
    """Dice coefficient of two token lists — 1.0 identical, 0.0 disjoint.

    Uses the beat's word set on top so a short beat can still match a long
    transcript run, and the intersection is counted on the smaller set to keep
    confidence meaningful.
    """
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return round(2 * len(sa & sb) / (len(sa) + len(sb)), 3)


# ---------------------------------------------------------------------------
# Aligner
# ---------------------------------------------------------------------------


class StoryAligner:
    """Keyword/semantic alignment of transcript speech onto script beats."""

    def __init__(self, min_confidence: float = 0.08, window_cap: int = 8, scene_tolerance: float = 0.75) -> None:
        self.min_confidence = min_confidence
        self.window_cap = window_cap
        self.scene_tolerance = scene_tolerance

    # -- public API ---------------------------------------------------------

    def align_script(
        self,
        analysis: AudioAnalysis,
        scene_boundaries: list[float] | None = None,
        *,
        script: Script | None = None,
        outline: str | None = None,
    ) -> list[StoryBeatMatch]:
        """Align ``analysis.transcript`` onto a script or outline's beats."""
        beats = script_to_beats(script) if script is not None else outline_to_beats(outline)
        if not beats:
            return []
        return self.align(analysis.transcript, scene_boundaries or [], beats)

    def align(
        self,
        transcript: list[TranscriptSegment],
        scene_boundaries: list[float],
        beats: list[tuple[str, str]],
    ) -> list[StoryBeatMatch]:
        """Align transcript segments onto ``beats`` in script order.

        Returns a list of :class:`StoryBeatMatch` in script order followed by
        ``off_script`` spans (rambling) detected between the matched beats.
        """
        segments = [s for s in transcript if s.text and s.text.strip()]
        if not segments or not beats:
            return []
        score_rows = [
            [_dice_overlap(_content_words(beat_text), _content_words(seg.text)) for seg in segments]
            for _, beat_text in beats
        ]

        matches: list[StoryBeatMatch] = []
        covered = [False] * len(segments)
        cursor = 0
        for beat_id, _ in beats:
            window = self._best_window(score_rows.pop(0), cursor)
            if window is None or window[2] < self.min_confidence:
                matches.append(
                    StoryBeatMatch(
                        script_beat_id=beat_id,
                        video_start=0.0,
                        video_end=0.0,
                        match_confidence=window[2] if window else 0.0,
                        status="missing",
                    )
                )
                continue
            start_i, end_i, score = window
            start_t = self._snap_to_scene(segments[start_i].start, scene_boundaries)
            end_t = self._snap_to_scene(segments[end_i].end, scene_boundaries)
            for i in range(start_i, end_i + 1):
                covered[i] = True
            matches.append(
                StoryBeatMatch(
                    script_beat_id=beat_id,
                    video_start=round(start_t, 2),
                    video_end=round(end_t, 2),
                    match_confidence=score,
                    status="matched",
                    matched_text=" ".join(seg.text.strip() for seg in segments[start_i : end_i + 1]),
                )
            )
            cursor = end_i + 1

        matches.extend(self._off_script_spans(segments, covered))
        return matches

    # -- internals ----------------------------------------------------------

    def _best_window(self, scores: list[float], cursor: int) -> tuple[int, int, float] | None:
        """Best contiguous transcript window for one beat, starting ≥ ``cursor``.

        Maximizes the window's *average* score (so a long low-score run cannot
        out-score a short strong hit) and caps the window at ``window_cap``
        segments. Returns ``(start_idx, end_idx, avg_score)`` or None.
        """
        n = len(scores)
        if cursor >= n:
            return None
        prefix = [0.0]
        for s in scores:
            prefix.append(prefix[-1] + s)
        best: tuple[int, int, float] | None = None
        for i in range(cursor, n):
            for j in range(i, min(n, i + self.window_cap)):
                length = j - i + 1
                avg = (prefix[j + 1] - prefix[i]) / length
                if best is None or avg > best[2]:
                    best = (i, j, round(avg, 3))
        return best

    def _snap_to_scene(self, t: float, boundaries: list[float]) -> float:
        """Round ``t`` to the nearest scene cut within ``scene_tolerance`` s."""
        for cut in boundaries:
            if abs(cut - t) <= self.scene_tolerance:
                return cut
        return t

    def _off_script_spans(self, segments: list[TranscriptSegment], covered: list[bool]) -> list[StoryBeatMatch]:
        """Cluster consecutive uncovered transcript segments into off_script spans."""
        spans: list[StoryBeatMatch] = []
        i = 0
        n = len(segments)
        while i < n:
            if covered[i]:
                i += 1
                continue
            j = i
            while j < n and not covered[j]:
                j += 1
            run = segments[i:j]
            if sum(seg.end - seg.start for seg in run) >= 1.0:
                spans.append(
                    StoryBeatMatch(
                        script_beat_id=f"off_script_{len(spans) + 1}",
                        video_start=round(run[0].start, 2),
                        video_end=round(run[-1].end, 2),
                        match_confidence=0.0,
                        status="off_script",
                        matched_text=" ".join(seg.text.strip() for seg in run),
                    )
                )
            i = j
        return spans


# ---------------------------------------------------------------------------
# Mock fallback (deterministic offline preview)
# ---------------------------------------------------------------------------


def generate_mock_story_matches(analysis: AudioAnalysis, beats: list[tuple[str, str]]) -> list[StoryBeatMatch]:
    """Deterministic alignment for instant offline previews.

    All beats except the last are matched to sequential transcript chunks; the
    tail of the clip is always carved out as one ``off_script`` ramble (so the
    UI demo reliably shows all three statuses); the last beat is marked
    ``missing``. Deterministic given the same inputs, so UI tests and
    screenshots are stable.
    """
    n = len(beats)
    if n == 0:
        return []
    duration = analysis.duration_sec or 120.0
    segments = list(analysis.transcript)
    if not segments:
        step = duration / 8.0
        segments = [
            TranscriptSegment(start=round(i * step, 2), end=round((i + 1) * step, 2), text=f"Transcript line {i + 1}")
            for i in range(8)
        ]

    # Reserve the tail for the off-script ramble so it always has room even
    # when the transcript fills the whole clip.
    off_dur = max(1.0, min(6.0, duration * 0.15))
    cover_end = max(0.0, duration - off_dur)
    main_segs = [s for s in segments if s.start < cover_end - 1e-6]
    tail_segs = [s for s in segments if s.start >= cover_end - 1e-6]
    if not tail_segs and main_segs:
        tail_segs, main_segs = main_segs[-1:], main_segs[:-1]

    matched_beats = beats[:-1]
    k = len(matched_beats)
    n_segs = len(main_segs)
    matches: list[StoryBeatMatch] = []
    for g, (beat_id, beat_text) in enumerate(matched_beats):
        # Even split of the transcript across matched beats: floor-sliced so no
        # segment is dropped and no group is silently empty when k <= n_segs.
        chunk = main_segs[g * n_segs // k : (g + 1) * n_segs // k] if k else []
        if chunk:
            start_t, end_t = chunk[0].start, chunk[-1].end
            text = " ".join(seg.text.strip() for seg in chunk)
        else:
            start_t = round(duration * g / n, 2)
            end_t = round(duration * (g + 1) / n, 2)
            text = beat_text[:80]
        matches.append(
            StoryBeatMatch(
                script_beat_id=beat_id,
                video_start=round(start_t, 2),
                video_end=round(end_t, 2),
                match_confidence=round(min(0.95, 0.72 + 0.05 * g), 3),
                status="matched",
                matched_text=text,
            )
        )

    last_end = max((m.video_end for m in matches), default=0.0)
    if duration - last_end >= 1.0 and matches:
        matches.append(
            StoryBeatMatch(
                script_beat_id="off_script_1",
                video_start=round(last_end, 2),
                video_end=round(duration, 2),
                match_confidence=0.0,
                status="off_script",
                matched_text=" ".join(seg.text.strip() for seg in tail_segs) or "Rambling off-script section — not in the story outline.",
            )
        )

    last_id = beats[-1][0]
    matches.append(
        StoryBeatMatch(
            script_beat_id=last_id,
            video_start=0.0,
            video_end=0.0,
            match_confidence=0.0,
            status="missing",
            matched_text="",
        )
    )
    return matches
