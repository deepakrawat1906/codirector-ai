"""Ollama editing decision engine (Phase 3).

Turns a Phase 2 :class:`~core.schema.AudioAnalysis` + an editing profile into
a validated, contiguous :class:`~core.schema.EditPlan`:

* **LLM path** — contextual prompt (transcript, silence, high-energy windows,
  shot boundaries, profile rules) → Ollama ``format="json"`` → ``EditPlan``,
  retried once on validation failure.
* **Normalization** — whatever the LLM returns is sorted, gap-filled,
  overlap-resolved and clamped to ``[0, duration]`` so the manifest always
  covers the whole video (a hard rule in the system prompt).
* **Rule-based fallback** — when Ollama is offline or output fails validation,
  a deterministic plan is derived directly from the analysis (keep on
  speech/energy, cut/speed on profile silence, snap cuts to downbeats).

The script generator's shared ``OllamaClient`` is reused, so there is exactly
one HTTP layer across both engines.
"""

from __future__ import annotations

import os

from pydantic import ValidationError

from core.audio_analyzer import AudioAnalysis
from core.profiles import get_profile
from core.schema import (
    CutSegment,
    EditPlan,
    ExecutionMode,
    Script,
    StoryBeatMatch,
    VisionAnalysis,
)
from core.story_aligner import outline_to_beats, script_to_beats
from models.ollama_client import OllamaClient, OllamaError
from models.prompt_templates import (
    EDIT_DECISION_SYSTEM_PROMPT,
    build_edit_decision_prompt,
    render_story_section,
)

DEFAULT_EDIT_MODEL = os.environ.get("OLLAMA_EDIT_MODEL", "mistral")

# Actions that must never carry a speed factor other than 1.0.
_SPEED_NEUTRAL = ("keep", "cut")


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def _transcript_text(analysis: AudioAnalysis) -> str:
    """Render transcript segments as timestamped lines for the LLM."""
    return "\n".join(f"[{s.start:.2f}–{s.end:.2f}] {s.text}" for s in analysis.transcript)


def _regions(analysis: AudioAnalysis) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Extract (start, end) tuples for silence and high-energy windows."""
    silence = [(r.start, r.end) for r in analysis.silence_regions]
    energy = [(w.start, w.end) for w in analysis.high_energy_windows]
    return silence, energy


def _vision_prompt_args(vision: VisionAnalysis | None) -> dict:
    """Render Phase 5 vision context into kwargs for the edit-decision prompt."""
    if vision is None:
        return {}
    args: dict = {"scene_tags": vision.scene_tags, "detected_objects": vision.objects}
    flags = [f"{flag} at [{m.start:.2f}-{m.end:.2f}]s" for m in vision.quality for flag in m.flags]
    if flags:
        args["quality_flags"] = flags
    return args


def _synthesized_shot_boundaries(analysis: AudioAnalysis) -> list[float]:
    """Shot-boundary proxy when PySceneDetect (a later phase) is unavailable.

    Uses 0, duration, downbeats and silence edges as candidate cut points so
    the LLM prompt always receives a shot structure.
    """
    duration = analysis.duration_sec or 0.0
    bounds = {0.0, duration}
    for d in analysis.downbeats:
        bounds.add(round(d, 3))
    for region in analysis.silence_regions:
        bounds.add(round(region.start, 3))
        bounds.add(round(region.end, 3))
    return sorted(b for b in bounds if 0.0 <= b <= duration)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize_plan(plan: EditPlan, duration_sec: float) -> EditPlan:
    """Enforce schema invariants on an LLM-produced manifest.

    - Sorts segments by start time.
    - Clamps every segment to ``[0, duration]`` and drops empties.
    - Resolves overlaps (earlier segment wins).
    - Fills gaps with ``keep`` segments so the timeline is contiguous and
      covers the entire video.
    """
    duration = max(float(duration_sec), 0.0)
    timeline = sorted(plan.timeline, key=lambda s: (s.start, s.end))

    cleaned: list[CutSegment] = []
    cursor = 0.0
    for seg in timeline:
        start = max(seg.start, cursor)
        end = min(seg.end, duration)
        if end <= start + 1e-6:
            continue
        if start > cursor + 1e-6:
            cleaned.append(
                CutSegment(
                    start=round(cursor, 3),
                    end=round(start, 3),
                    action="keep",
                    reasoning="Bridge — gap filled to keep the timeline contiguous",
                    confidence_score=0.6,
                )
            )
        speed = seg.speed_factor if seg.action not in _SPEED_NEUTRAL else 1.0
        cleaned.append(
            seg.model_copy(
                update={
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "speed_factor": speed,
                }
            )
        )
        cursor = max(cursor, end)

    if duration > 0 and cursor < duration - 1e-6:
        cleaned.append(
            CutSegment(
                start=round(cursor, 3),
                end=round(duration, 3),
                action="keep",
                reasoning="Tail fill — timeline must cover the full video",
                confidence_score=0.6,
            )
        )

    return plan.model_copy(update={"timeline": cleaned})


# ---------------------------------------------------------------------------
# Rule-based fallback (deterministic, derived from the analysis)
# ---------------------------------------------------------------------------


def _overlaps_energy(start: float, end: float, analysis: AudioAnalysis) -> bool:
    """True when [start, end] overlaps any high-energy window (emotional signal)."""
    return any(w.start < end and w.end > start for w in analysis.high_energy_windows)


def build_plan_from_story(
    analysis: AudioAnalysis,
    story_matches: list[StoryBeatMatch],
    *,
    video_title: str = "",
    profile_key: str = "cinematic",
    execution_mode: ExecutionMode = "manual_approval",
    story: Script | None = None,
    story_outline: str | None = None,
) -> EditPlan:
    """Deterministic script-guided plan built from a story-beat alignment.

    Implements the three script-guided rules without an LLM:
      * Rule A — every ``matched`` beat is kept (compressed to the profile's
        max clip length when pacing demands it), never cut or reordered.
      * Rule B — ``off_script`` spans are cut unless they overlap a
        high-energy window (blooper / genuine reaction); then kept.
      * Rule C — profile pacing (max clip length, downbeat snapping) applies on
        top of the locked script structure.
    ``missing`` beats carry no video. The timeline stays contiguous over the
    whole source.
    """
    profile = get_profile(profile_key)
    pacing = profile.get("pacing", {})
    max_clip = pacing.get("max_clip_sec", 0.0)
    target_bpm = pacing.get("target_bpm", 90)
    pacing_mode = pacing.get("mode", "moderate")
    duration = analysis.duration_sec or 120.0

    events = [
        (m.video_start, m.video_end, m)
        for m in story_matches
        if m.status in ("matched", "off_script") and m.video_end > m.video_start
    ]
    events.sort(key=lambda e: (e[0], e[1]))

    timeline: list[CutSegment] = []
    cursor = 0.0
    for start, end, match in events:
        start, end = max(start, cursor), max(end, start)
        if end <= start or start >= duration:
            continue
        if start > cursor + 1e-6:
            timeline.append(
                CutSegment(
                    start=round(cursor, 3),
                    end=round(start, 3),
                    action="keep",
                    reasoning="Transition — content between story beats",
                    confidence_score=0.6,
                )
            )
        end = min(end, duration)
        if match.status == "matched":
            beat_dur = end - start
            if max_clip and beat_dur > max_clip:
                timeline.append(
                    CutSegment(
                        start=round(start, 3),
                        end=round(end, 3),
                        action="speed_up",
                        speed_factor=1.8,
                        reasoning="Core beat kept — compressed to profile pacing (Rule A)",
                        confidence_score=0.8,
                    )
                )
            else:
                timeline.append(
                    CutSegment(
                        start=round(start, 3),
                        end=round(end, 3),
                        action="keep",
                        reasoning="Core story beat — preserved sequentially (Rule A)",
                        confidence_score=0.85,
                    )
                )
        elif _overlaps_energy(start, end, analysis):
            timeline.append(
                CutSegment(
                    start=round(start, 3),
                    end=round(end, 3),
                    action="keep",
                    reasoning="Off-script but high-energy moment — kept (Rule B)",
                    confidence_score=0.7,
                )
            )
        else:
            timeline.append(
                CutSegment(
                    start=round(start, 3),
                    end=round(end, 3),
                    action="cut",
                    reasoning="Off-script rambling — cut (Rule B)",
                    confidence_score=0.85,
                )
            )
        cursor = end

    if cursor < duration:
        timeline.append(
            CutSegment(
                start=round(cursor, 3),
                end=round(duration, 3),
                action="keep",
                reasoning="Tail — remaining footage",
                confidence_score=0.6,
            )
        )

    if analysis.downbeats:
        timeline = _snap_to_downbeats(timeline, analysis.downbeats)

    return EditPlan(
        video_title=video_title or analysis.video_title,
        target_pacing=pacing_mode,
        timeline=timeline,
        suggested_music_bpm=target_bpm,
        execution_mode=execution_mode,
        user_script=story,
        story_outline=story_outline,
        story_matches=story_matches,
    )


def build_plan_from_analysis(
    analysis: AudioAnalysis,
    video_title: str = "",
    profile_key: str = "cinematic",
    execution_mode: ExecutionMode = "manual_approval",
    story_matches: list[StoryBeatMatch] | None = None,
    story: Script | None = None,
    story_outline: str | None = None,
) -> EditPlan:
    """Deterministic plan derived from the analysis, honoring profile rules.

    Speech/energy spans are kept; silence gaps meeting the profile threshold
    are cut (or jump-cut/speed-upped when the profile allows), and cut
    boundaries are snapped to detected downbeats. Always contiguous.

    When ``story_matches`` is supplied the plan is built from the script-beat
    alignment instead (:func:`build_plan_from_story`), applying the
    script-guided Rules A–C.
    """
    if story_matches:
        return build_plan_from_story(
            analysis,
            story_matches,
            video_title=video_title,
            profile_key=profile_key,
            execution_mode=execution_mode,
            story=story,
            story_outline=story_outline,
        )

    profile = get_profile(profile_key)
    pacing = profile.get("pacing", {})
    strategy = profile.get("cut_strategy", {})
    prefer_cuts_on_silence = strategy.get("prefer_cuts_on_silence", True)
    min_silence = strategy.get("min_silence_for_cut_sec", 0.4)
    jump_cuts = strategy.get("jump_cuts", False)
    target_bpm = pacing.get("target_bpm", 90)
    pacing_mode = pacing.get("mode", "moderate")

    duration = analysis.duration_sec or 120.0

    # Event list (speech = keep, silence = cut candidate), sorted by start.
    events: list[tuple[float, float, str]] = []
    for seg in analysis.transcript:
        events.append((seg.start, seg.end, "keep"))
    for region in analysis.silence_regions:
        events.append((region.start, region.end, "silence"))
    events.sort(key=lambda e: (e[0], e[1]))

    timeline: list[CutSegment] = []
    cursor = 0.0
    for start, end, kind in events:
        start, end = max(start, cursor), max(end, start)
        if end <= start or start >= duration:
            continue
        if start > cursor + 1e-6:
            timeline.append(
                CutSegment(
                    start=round(cursor, 3),
                    end=round(start, 3),
                    action="keep",
                    reasoning="Bridge content between events",
                    confidence_score=0.7,
                )
            )
        end = min(end, duration)
        if kind == "silence" and prefer_cuts_on_silence and (end - start) >= min_silence:
            if jump_cuts:
                timeline.append(
                    CutSegment(
                        start=round(start, 3),
                        end=round(end, 3),
                        action="speed_up",
                        speed_factor=1.8,
                        reasoning="Dead air — jump-cut per profile",
                        confidence_score=0.85,
                    )
                )
            else:
                timeline.append(
                    CutSegment(
                        start=round(start, 3),
                        end=round(end, 3),
                        action="cut",
                        reasoning="Silence — dead air",
                        confidence_score=0.85,
                    )
                )
        else:
            timeline.append(
                CutSegment(
                    start=round(start, 3),
                    end=round(end, 3),
                    action="keep",
                    reasoning="Speech/energy — keep",
                    confidence_score=0.8,
                )
            )
        cursor = end

    if cursor < duration:
        timeline.append(
            CutSegment(
                start=round(cursor, 3),
                end=round(duration, 3),
                action="keep",
                reasoning="Tail — remaining footage",
                confidence_score=0.6,
            )
        )

    if analysis.downbeats:
        timeline = _snap_to_downbeats(timeline, analysis.downbeats)

    return EditPlan(
        video_title=video_title or analysis.video_title,
        target_pacing=pacing_mode,
        timeline=timeline,
        suggested_music_bpm=target_bpm,
        execution_mode=execution_mode,
    )


def _snap_to_downbeats(timeline: list[CutSegment], downbeats: list[float], tolerance: float = 0.15) -> list[CutSegment]:
    """Move cut/speed_up starts onto nearby downbeats (≤ ``tolerance`` s)."""
    snapped: list[CutSegment] = []
    for seg in timeline:
        if seg.action in ("cut", "speed_up"):
            for downbeat in downbeats:
                if abs(downbeat - seg.start) <= tolerance and (not snapped or downbeat >= snapped[-1].end - 1e-6) and downbeat < seg.end:
                    seg = seg.model_copy(
                        update={
                            "start": round(downbeat, 3),
                            "reasoning": f"{seg.reasoning} (snapped to downbeat {downbeat:.2f}s)",
                        }
                    )
                    break
        snapped.append(seg)
    return snapped


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


class EditingEngine:
    """Phase 3 facade: LLM edit decisions with deterministic fallback."""

    def __init__(self, host: str | None = None, model: str | None = None) -> None:
        self._client = OllamaClient(host=host, model=model or DEFAULT_EDIT_MODEL)
        self.host = self._client.host
        self.model = self._client.model
        self.last_error: str | None = None
        self.used_fallback: bool = False

    def build_edit_plan(
        self,
        analysis: AudioAnalysis,
        video_title: str = "",
        profile_key: str = "cinematic",
        execution_mode: ExecutionMode = "manual_approval",
        shot_boundaries: list[float] | None = None,
        past_feedback: str = "",
        force_rule_based: bool = False,
        vision: VisionAnalysis | None = None,
        story: Script | None = None,
        story_outline: str | None = None,
        story_matches: list[StoryBeatMatch] | None = None,
    ) -> EditPlan:
        """Build a validated, contiguous :class:`EditPlan` for an analysis.

        Pass ``vision`` (a Phase 5 :class:`VisionAnalysis`) to feed scene tags,
        detected objects and quality flags into the LLM prompt, and to prefer
        its real scene boundaries over the synthesized downbeat proxy.

        Pass ``story`` (a structured :class:`Script`), ``story_outline`` and/or
        ``story_matches`` (a script-beat → video alignment) to enable
        script-guided editing: the beats + alignments are injected into the LLM
        prompt under STORY CONTEXT and the rule-based fallback honors Rules A–C.
        The story fields are attached to the returned plan.
        """
        self.last_error = None
        self.used_fallback = False
        title = video_title or analysis.video_title
        matches = story_matches or []

        def fallback() -> EditPlan:
            self.used_fallback = True
            return build_plan_from_analysis(
                analysis,
                video_title=title,
                profile_key=profile_key,
                execution_mode=execution_mode,
                story_matches=matches,
                story=story,
                story_outline=story_outline,
            )

        if force_rule_based:
            return fallback()

        if not self._client.is_available():
            self.last_error = f"Ollama offline at {self.host}. Using rule-based plan."
            return fallback()

        profile = get_profile(profile_key)
        profile_name = profile.get("display_name", profile_key or "Cinematic")
        silence, energy = _regions(analysis)
        shot_bounds = shot_boundaries
        if shot_bounds is None and vision is not None and vision.scene_boundaries:
            shot_bounds = vision.scene_boundaries
        beats = script_to_beats(story) if story is not None else outline_to_beats(story_outline)
        story_section = render_story_section(
            script_title=story.title if story else "",
            beats=beats,
            matches=matches or None,
        )
        prompt = build_edit_decision_prompt(
            video_title=title,
            profile_name=profile_name,
            profile_rules=profile,
            transcript=_transcript_text(analysis),
            silence_regions=silence,
            high_energy_windows=energy,
            shot_boundaries=shot_bounds or _synthesized_shot_boundaries(analysis),
            past_feedback=past_feedback,
            story_section=story_section,
            **_vision_prompt_args(vision),
        )

        duration = analysis.duration_sec or 120.0
        for attempt in range(2):
            try:
                data = self._client.generate_json(
                    system=EDIT_DECISION_SYSTEM_PROMPT,
                    prompt=prompt,
                    model=self.model,
                    num_predict=4096,  # manifests exceed the 2048-token default
                )
                plan = EditPlan.model_validate(data)
                plan = normalize_plan(plan, duration)
                if story or story_outline or matches:
                    plan = plan.model_copy(
                        update={
                            "user_script": story,
                            "story_outline": story_outline,
                            "story_matches": matches,
                        }
                    )
                return plan
            except (OllamaError, ValidationError) as exc:
                self.last_error = f"Edit generation attempt {attempt + 1} failed ({exc})."

        self.last_error = f"{self.last_error} Falling back to rule-based plan."
        return fallback()
