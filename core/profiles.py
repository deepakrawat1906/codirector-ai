"""Editing profile loading (shared by script generator, edit engine, UI).

Profiles live in ``config/editing_profiles.yaml``; every consumer (Phase 1
script generation, Phase 3 edit decisions, Phase 4 render) reads them through
this single module so the YAML is parsed once per file.
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
EDITING_PROFILES_PATH = CONFIG_DIR / "editing_profiles.yaml"


def load_editing_profiles() -> dict:
    """Load ``config/editing_profiles.yaml`` into a nested dict."""
    with EDITING_PROFILES_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("profiles", {})


def get_profile(profile_key: str) -> dict:
    """Return one profile dict, falling back to the ``default: true`` profile."""
    profiles = load_editing_profiles()
    if profile_key in profiles:
        return profiles[profile_key]
    for profile in profiles.values():
        if profile.get("default"):
            return profile
    return {}


def get_profile_names() -> list[str]:
    """Return available profile keys in YAML order."""
    return list(load_editing_profiles().keys())


def default_profile_key() -> str:
    """Return the key of the profile flagged ``default: true`` (or first)."""
    profiles = load_editing_profiles()
    for key, profile in profiles.items():
        if profile.get("default"):
            return key
    return next(iter(profiles)) if profiles else "cinematic"


def pacing_summary(profile: dict) -> str:
    """Human-readable pacing hints from a profile, used in LLM prompts."""
    pacing = profile.get("pacing", {})
    strategy = profile.get("cut_strategy", {})
    parts = [
        f"mode={pacing.get('mode', 'moderate')}",
        f"target duration {profile.get('description', '')}".strip(),
    ]
    if pacing.get("min_clip_sec"):
        parts.append(f"clip range {pacing['min_clip_sec']}–{pacing['max_clip_sec']}s")
    if strategy.get("jump_cuts"):
        parts.append("jump cuts allowed")
    return "; ".join(parts)
