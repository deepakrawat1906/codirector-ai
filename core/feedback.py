"""Manual override feedback store (Phase 6).

Persists the user's accept/reject decisions on AI cut segments to
``data/feedback.json`` and summarizes them into compact prompt rules that are
injected into the Ollama edit engine (via ``past_feedback``). Only real signal
is tracked: segment-level action/speed overrides, plus explicit acceptances.
"""

from __future__ import annotations

import json
from pathlib import Path

from core.schema import CutAction, CutSegment, EditPlan, FeedbackEntry

DEFAULT_FEEDBACK_PATH = Path("data/feedback.json")

# Cap on rules fed to the prompt so the LLM context stays short (verbosity rule).
MAX_RULES = 12


class FeedbackStore:
    """Load/save/manage feedback entries behind a plain JSON file."""

    def __init__(self, path: Path | str | None = None) -> None:
        # Resolve at call time (not as a bound default) so tests can monkeypatch
        # DEFAULT_FEEDBACK_PATH to isolate file writes.
        self.path = Path(path) if path is not None else DEFAULT_FEEDBACK_PATH
        self.entries: list[FeedbackEntry] = []
        self.load()

    # -- persistence --------------------------------------------------------

    def load(self) -> None:
        """Read entries; a missing/corrupt file degrades to an empty store."""
        if not self.path.exists():
            self.entries = []
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = [FeedbackEntry(**entry) for entry in data]
        except (json.JSONDecodeError, ValueError, OSError):
            self.entries = []

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [entry.model_dump(mode="json") for entry in self.entries]
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # -- recording ----------------------------------------------------------

    def log_override(
        self,
        *,
        video_title: str,
        start: float,
        end: float,
        original_action: CutAction,
        new_action: CutAction,
        original_speed: float = 1.0,
        new_speed: float = 1.0,
        reasoning: str = "",
        profile: str = "",
    ) -> FeedbackEntry:
        """Record that the user changed one segment's action/speed."""
        entry = FeedbackEntry(
            type="override",
            video_title=video_title,
            start=start,
            end=end,
            original_action=original_action,
            new_action=new_action,
            original_speed=original_speed,
            new_speed=new_speed,
            reasoning=reasoning,
            profile=profile,
        )
        self.entries.append(entry)
        self.save()
        return entry

    def log_accept(self, video_title: str, segment: CutSegment, profile: str = "") -> FeedbackEntry:
        """Record that the user confirmed a segment unchanged."""
        entry = FeedbackEntry(
            type="accept",
            video_title=video_title,
            start=segment.start,
            end=segment.end,
            original_action=segment.action,
            new_action=segment.action,
            original_speed=segment.speed_factor,
            new_speed=segment.speed_factor,
            reasoning=segment.reasoning,
            profile=profile,
        )
        self.entries.append(entry)
        self.save()
        return entry

    def log_plan_overrides(self, original: EditPlan, edited: EditPlan, video_title: str, profile: str = "") -> int:
        """Log every segment whose action/speed changed; returns the count."""
        overrides = self.plan_overrides(original, edited, video_title, profile)
        self.entries.extend(overrides)
        if overrides:
            self.save()
        return len(overrides)

    @staticmethod
    def plan_overrides(original: EditPlan, edited: EditPlan, video_title: str, profile: str = "") -> list[FeedbackEntry]:
        """Diff two plans (start-anchored) into override feedback entries."""
        by_start = {seg.start: seg for seg in original.timeline}
        entries: list[FeedbackEntry] = []
        for seg in edited.timeline:
            orig = by_start.get(seg.start)
            if orig is None:
                continue
            if orig.action != seg.action or abs(orig.speed_factor - seg.speed_factor) > 1e-9:
                entries.append(
                    FeedbackEntry(
                        type="override",
                        video_title=video_title,
                        start=seg.start,
                        end=seg.end,
                        original_action=orig.action,
                        new_action=seg.action,
                        original_speed=orig.speed_factor,
                        new_speed=seg.speed_factor,
                        reasoning=orig.reasoning,
                        profile=profile,
                    )
                )
        return entries

    # -- querying / prompt rules ---------------------------------------------

    def count(self, feedback_type: str | None = None) -> int:
        if feedback_type is None:
            return len(self.entries)
        return sum(1 for entry in self.entries if entry.type == feedback_type)

    def clear(self) -> None:
        """Wipe all feedback entries (used by the UI's reset button)."""
        self.entries = []
        self.save()

    def feedback_rules(self, max_entries: int = MAX_RULES) -> str:
        """Render recent feedback as compact, prompt-ready preference rules.

        Aggregate transition preferences first (``Prefer keep over cut (3×)``),
        then the newest specific overrides, newest first.
        """
        transitions: dict[tuple[str, str], int] = {}
        for entry in self.entries:
            if entry.type == "override":
                key = (entry.original_action, entry.new_action)
                transitions[key] = transitions.get(key, 0) + 1
        lines = [
            f"Prefer {new} over {original} ({count}×)"
            for (original, new), count in sorted(transitions.items(), key=lambda kv: -kv[1])[:4]
        ]
        for entry in reversed(self.entries[-max_entries:]):
            span = f"[{entry.start:.1f}-{entry.end:.1f}]s"
            if entry.type == "override":
                detail = f" ({entry.reasoning})" if entry.reasoning else ""
                lines.append(f"User overrode {entry.original_action} → {entry.new_action} at {span}{detail}")
            else:
                lines.append(f"User confirmed {entry.original_action} at {span}")
        return "\n".join(lines)
