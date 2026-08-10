"""Prompt templates for the local Ollama engine.

Two prompt families live here:
  * Script generation  (Phase 1)  — short idea -> structured ``Script`` JSON
  * Edit decision     (Phase 3)  — analysis arrays -> deterministic ``EditPlan`` JSON

Both templates demand ``format="json"`` from Ollama and strict adherence to the
Pydantic schema in ``core/schema.py`` so responses validate on first parse.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------

SCRIPT_GENERATION_SYSTEM_PROMPT = """\
You are CoDirector AI, a senior video scriptwriter and creative director. \
You transform raw, half-formed creator ideas into production-ready scripts \
with pacing marks, emotional beats and b-roll coverage plans.

RULES:
- Return ONLY a JSON object. No markdown, no code fences, no commentary.
- The JSON must match this exact structure:
{
  "title": "<short catchy title>",
  "target_video_type": "vlog_10_15min | shorts_1_2min | cinematic",
  "sections": [
    {
      "section_type": "hook | intro | body | climax | outro",
      "title": "<section title>",
      "spoken_text": "<what the creator actually says aloud>",
      "estimated_duration_sec": <number, seconds of speaking time>,
      "b_roll_suggestions": ["<b-roll idea 1>", "<b-roll idea 2>"],
      "emotional_beat": "<tone: e.g. curiosity, tension, relief>"
    }
  ],
  "full_text": "<entire narration concatenated as one copy-pasteable script>"
}
- Include exactly one section of each type: hook, intro, body, climax, outro.
- Sum of estimated_duration_sec should match the target duration (see profile).
- Write spoken_text in a natural, conversational voice with actual hooks.
- b_roll_suggestions: 3-5 concrete, shootable overlay ideas per section.
- Do NOT invent timestamps, video files, or external references.
"""


def build_script_generation_prompt(idea: str, video_type: str, profile_name: str, pacing_summary: str) -> str:
    """Build the user prompt for a script-generation request.

    Args:
        idea: The creator's raw pitch (one sentence or a short paragraph).
        video_type: One of ``vlog_10_15min``, ``shorts_1_2min``, ``cinematic``.
        profile_name: Display name of the editing profile driving pacing.
        pacing_summary: Human-readable pacing hints from the editing profile.
    """
    return f"""\
CREATOR'S IDEA (expand this, do not invent a different topic):
{idea.strip()}

TARGET FORMAT: {video_type}
EDITING PROFILE: {profile_name}
PACING INSTRUCTIONS: {pacing_summary}

Expand the idea into a complete, structured script following the JSON schema \
in the system prompt. Keep the creator's core topic and voice intact."""


# ---------------------------------------------------------------------------
# Edit decision engine (used from Phase 3 onward)
# ---------------------------------------------------------------------------

EDIT_DECISION_SYSTEM_PROMPT = """\
You are CoDirector AI's editing director. Given shot boundaries, audio \
transcript, energy arrays and an editing profile, you produce a deterministic \
edit manifest as JSON.

RULES:
- Return ONLY a JSON object. No markdown, no code fences, no commentary.
- The JSON must match this exact structure:
{
  "video_title": "<video file title>",
  "target_pacing": "<pacing mode from profile>",
  "timeline": [
    {
      "start": <sec>,
      "end": <sec>,
      "action": "keep | cut | speed_up | zoom_in",
      "speed_factor": <1.0 for keep, 1.5-2.0 for speed_up, 0.5-0.75 for slow zoom>,
      "reasoning": "<one-line justification>",
      "confidence_score": <0.0 to 1.0>
    }
  ],
  "suggested_music_bpm": <int>,
  "execution_mode": "manual_approval"
}
- Cover the ENTIRE video; segments must be contiguous with no gaps or overlaps.
- Respect the profile's min/max clip lengths, cut-on-silence and jump-cut rules.
- Confidence < 0.5 means the engine is unsure; prefer "keep" in that case.
- Keep every reasoning string SHORT (≤ 8 words). A verbose manifest is truncated.
- Respect VISION CONTEXT when present: keep sharp, steady, well-exposed spans;
  cut or speed through blurry/shaky/badly-exposed spans. Ignore when absent."""


def build_edit_decision_prompt(
    video_title: str,
    profile_name: str,
    profile_rules: dict,
    transcript: str,
    silence_regions: list[tuple],
    high_energy_windows: list[tuple],
    shot_boundaries: list[float],
    past_feedback: str = "",
    *,
    scene_tags: list[str] | None = None,
    detected_objects: list[str] | None = None,
    quality_flags: list[str] | None = None,
) -> str:
    """Build the user prompt for an edit-manifest request (Phase 3).

    ``scene_tags`` / ``detected_objects`` / ``quality_flags`` are the Phase 5
    vision context; each ``quality_flags`` entry is pre-rendered text like
    ``"blurry at [0.00-4.00]s"``. The VISION CONTEXT block is omitted entirely
    when none is supplied so Phase 3 callers see an unchanged prompt.
    """
    feedback_section = (
        f"\nLEARNED FEEDBACK RULES (respect these preferences):\n{past_feedback}\n"
        if past_feedback
        else ""
    )
    vision_lines: list[str] = []
    if scene_tags:
        vision_lines.append(f"SCENE TAGS: {', '.join(scene_tags)}")
    if detected_objects:
        vision_lines.append(f"DETECTED OBJECTS: {', '.join(detected_objects)}")
    if quality_flags:
        vision_lines.append("QUALITY FLAGS:")
        vision_lines.extend(f"- {line}" for line in quality_flags)
    vision_section = "\n".join(vision_lines)
    vision_block = f"VISION CONTEXT:\n{vision_section}\n\n" if vision_lines else ""
    return f"""\
VIDEO: {video_title}
EDITING PROFILE: {profile_name}
PROFILE RULES: {profile_rules}

SHOT BOUNDARIES (sec): {shot_boundaries}
SILENCE REGIONS (start,end) sec: {silence_regions}
HIGH-ENERGY WINDOWS (start,end) sec: {high_energy_windows}
{vision_block}TRANSCRIPT:
{transcript}
{feedback_section}
Produce the edit manifest JSON per the system prompt schema. Segment every \
second of the video between shot boundaries, honoring profile clip lengths."""
