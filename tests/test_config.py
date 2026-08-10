"""Config sanity tests: YAML files must parse and expose required keys."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"


@pytest.fixture(scope="module")
def editing_profiles():
    with (CONFIG / "editing_profiles.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def caption_styles():
    with (CONFIG / "caption_styles.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_editing_profiles_parse(editing_profiles):
    profiles = editing_profiles["profiles"]
    assert set(profiles) == {"cinematic", "fast_vlog", "instagram_shorts"}


def test_exactly_one_default_profile(editing_profiles):
    defaults = [p for p in editing_profiles["profiles"].values() if p.get("default")]
    assert len(defaults) == 1
    assert defaults[0]["display_name"] == "Cinematic"


def test_every_profile_has_core_keys(editing_profiles):
    required = {"display_name", "description", "pacing", "cut_strategy", "captions", "music"}
    for key, profile in editing_profiles["profiles"].items():
        assert required <= set(profile), f"profile '{key}' missing keys"


def test_caption_styles_parse(caption_styles):
    styles = caption_styles["styles"]
    assert "cinematic" in styles


def test_caption_styles_have_auto_positioning(caption_styles):
    for style in caption_styles["styles"].values():
        pos = style["auto_positioning"]
        assert "safe_zones" in pos
        assert "avoid_faces" in pos


def test_profile_caption_presets_exist_in_styles(editing_profiles, caption_styles):
    """Every style_preset referenced by a profile must exist in caption_styles.yaml."""
    styles = set(caption_styles["styles"].keys())
    for profile in editing_profiles["profiles"].values():
        preset = profile["captions"]["style_preset"]
        assert preset in styles, f"missing caption style preset: {preset}"
