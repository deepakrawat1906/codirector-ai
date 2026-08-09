"""CoDirector AI — Streamlit UI (Phase 1).

Six tabs:
  1. Script Generator   — idea -> Ollama -> structured script (mock fallback)
  2. Raw Video & Analysis — upload, execution-mode toggle, HTML5 player
  3. AI Cut Manifest & Timeline — interactive edit-plan table with overrides
  4. Captions & Style Preview  — caption list + auto-positioning rules
  5. Render & Export     — progress bar + output preview placeholder
  6. Batch & Feedback    — unattended render queue + learned preference rules

Run:  ``streamlit run app.py``   (or ``docker compose up``)
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from core.audio_analyzer import (
    AudioAnalyzer,
    ffmpeg_available,
    generate_mock_audio_analysis,
    is_librosa_available,
    is_whisper_available,
)
from core.caption_engine import CaptionEngine, face_model_available, mediapipe_available
from core.editing_engine import EditingEngine
from core.executor import RenderError, RenderExecutor
from core.feedback import FeedbackStore
from core.job_queue import JobProcessor, JobStore
from core.profiles import default_profile_key, get_profile_names
from core.quality_analyzer import QualityAnalyzer
from core.scene_detector import SceneDetector
from core.schema import (
    AudioAnalysis,
    Caption,
    CutSegment,
    EditPlan,
    ExecutionMode,
    Script,
    StoryBeatMatch,
    VisionAnalysis,
)
from core.script_generator import ScriptGenerator, generate_mock_script
from core.story_aligner import (
    StoryAligner,
    generate_mock_story_matches,
    outline_to_beats,
    script_to_beats,
)
from core.vision_analyzer import VisionAnalyzer
from core.youtube_publisher import (
    ChapterGenerator,
    YoutubePublisher,
    format_chapters,
    youtube_available,
)
from models.prompt_templates import SCRIPT_GENERATION_SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Page config & header
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CoDirector AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎬 CoDirector AI")
st.caption("**Your Personal Video Co-Pilot** — local-first script writing, smart cutting & captions.")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def _init_state() -> None:
    defaults = {
        "script": None,
        "last_idea": "",
        "edit_plan": None,
        "timeline_df": None,
        "timeline_key": None,
        "uploaded_video_name": None,
        "execution_mode": "manual_approval",
        "audio_analysis": None,
        "vision_analysis": None,
        "profile_key": "",
        "story_outline": "",
        "story_source": "script",
        "story_matches": [],
        "batch_results": [],
        "chapters": [],
        "publish_report": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


_init_state()

# Persist across reruns in the same process (Phase 6): feedback.json learning
# store plus the jobs.json batch queue and its draggable worker.
_feedback_store = FeedbackStore()
_job_store = JobStore()
_job_processor = JobProcessor(store=_job_store)

# ---------------------------------------------------------------------------
# Config / helpers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=30)
def _ollama_status() -> dict:
    """Cache Ollama availability so the UI doesn't hammer the HTTP endpoint."""
    generator = ScriptGenerator()
    return {"available": generator.is_available(), "models": generator.list_models(), "host": generator.host}


def _load_caption_styles() -> dict:
    path = Path(__file__).resolve().parent / "config" / "caption_styles.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return (yaml.safe_load(fh) or {}).get("styles", {})


def _mode_label(mode: ExecutionMode) -> str:
    return "Fully Automated" if mode == "fully_automated" else "Manual Approval"


# ---------------------------------------------------------------------------
# Story-guided editing helpers (script/outline -> beat alignment)
# ---------------------------------------------------------------------------


def _resolve_story() -> tuple[Script | None, str]:
    """Return the (script, outline) the user chose for this edit.

    ``script`` is the Tab 1 generated :class:`Script` when the user chose it as
    the story source; otherwise ``outline`` is the pasted custom story/vlog
    outline. Exactly one is meaningful at a time.
    """
    script = st.session_state.get("script")
    if st.session_state.get("story_source") == "script" and script is not None:
        return script, ""
    return None, st.session_state.get("story_outline", "")


def _story_beats(story: Script | None, outline: str) -> list[tuple[str, str]]:
    """Canonical (beat_id, text) pairs for a script or a pasted outline."""
    if story is not None:
        return script_to_beats(story)
    return outline_to_beats(outline)


def _build_story_matches(
    analysis: AudioAnalysis,
    vision: VisionAnalysis | None,
    story: Script | None,
    outline: str,
    force_mock: bool = False,
) -> list[StoryBeatMatch]:
    """Align script beats to the raw footage — real keyword matcher or mock.

    The keyword aligner is pure Python (no models), so the real path is fully
    offline; ``force_mock`` gives a deterministic all-statuses preview.
    """
    beats = _story_beats(story, outline)
    if not beats:
        return []
    if force_mock or not analysis.transcript:
        return generate_mock_story_matches(analysis, beats)
    boundaries = vision.scene_boundaries if vision is not None else []
    return StoryAligner().align(analysis.transcript, boundaries, beats)


def _analysis_for_title(video_title: str) -> AudioAnalysis:
    """Best available AudioAnalysis for a video title (session or mock)."""
    known = st.session_state.get("audio_analysis")
    if known is not None and known.video_title == video_title:
        return known
    return generate_mock_audio_analysis(video_title)


def _story_mapping_chart(plan: EditPlan) -> alt.Chart | None:
    """Two-panel timeline: script-beat alignment (top) + edit decisions (bottom).

    Categorical colors follow the dataviz method: story statuses and edit
    actions use fixed, distinct hues (never cycled), thin rounded bars, a
    single shared time axis, and a top legend.
    """
    base_theme = st.get_option("theme.base")
    base_theme = base_theme if base_theme in ("light", "dark") else "light"
    status_colors = {
        "matched": {"light": "#1baf7a", "dark": "#199e70"},
        "off_script": {"light": "#eb6834", "dark": "#d95926"},
        "missing": {"light": "#8a8884", "dark": "#a9a7a0"},
        "keep": {"light": "#2a78d6", "dark": "#3987e5"},
        "cut": {"light": "#c0392b", "dark": "#e14a3b"},
        "speed_up": {"light": "#b58500", "dark": "#d9a81f"},
        "zoom_in": {"light": "#7d5bbf", "dark": "#9b7fd4"},
    }
    color_of = {k: v[base_theme] for k, v in status_colors.items()}

    rows = [
        {"layer": "Story beat", "label": m.script_beat_id, "start": m.video_start, "end": m.video_end, "status": m.status}
        for m in plan.story_matches
        if m.video_end > m.video_start
    ]
    rows += [
        {"layer": "Edit", "label": seg.action, "start": seg.start, "end": seg.end, "status": seg.action}
        for seg in plan.timeline
    ]
    if not rows:
        return None
    df = pd.DataFrame(rows)

    domain = list(status_colors)
    return (
        alt.Chart(df)
        .mark_bar(height=14, cornerRadius=3)
        .encode(
            x=alt.X("start:Q", title="time (s)", axis=alt.Axis(grid=False)),
            x2="end:Q",
            y=alt.Y("label:N", title=None, axis=alt.Axis(labelLimit=90)),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=domain, range=[color_of[k] for k in domain]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("layer:N", title="Layer"),
                alt.Tooltip("label:N", title="Label"),
                alt.Tooltip("start:Q", title="start (s)", format=".2f"),
                alt.Tooltip("end:Q", title="end (s)", format=".2f"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
        .properties(height=120)
        .facet(facet=alt.Facet("layer:N", title=None), columns=1)
        .resolve_scale(y="independent")
    )


# ---------------------------------------------------------------------------
# Mock data (offline fallbacks)
# ---------------------------------------------------------------------------

SAMPLE_IDEA = "tried a famous street food stall, got food poisoning, funny 24 hours of recovery"


def _build_mock_captions() -> list[Caption]:
    return [
        Caption(start=0.2, end=3.5, text="The hook that changes everything", y_pos="center_lower", style_preset="shorts"),
        Caption(start=6.5, end=13.8, text="Setting the scene", y_pos="bottom_safe", style_preset="cinematic"),
        Caption(start=18.0, end=24.5, text="And then… it got worse", y_pos="upper_third", style_preset="bold"),
        Caption(start=28.0, end=35.0, text="Subscribe for part 2 👀", y_pos="center_lower", style_preset="shorts"),
    ]


def _build_mock_edit_plan(
    video_title: str = "sample_vlog.mp4",
    mode: ExecutionMode = "manual_approval",
    story: Script | None = None,
    story_outline: str | None = None,
    story_matches: list[StoryBeatMatch] | None = None,
) -> EditPlan:
    """Deterministic cut manifest so the Timeline tab renders without Ollama.

    Optionally attaches a script/outline and its beat alignment so the story
    mapping view renders in fully-offline demo flows.
    """
    segments = [
        CutSegment(start=0.0, end=4.2, action="keep", reasoning="Strong hook — face centered, high audio energy", confidence_score=0.92),
        CutSegment(start=4.2, end=6.5, action="cut", reasoning="2.3s of silence after the hook — dead air", confidence_score=0.88),
        CutSegment(start=6.5, end=14.0, action="keep", reasoning="Exposition, steady pacing, clean shot", confidence_score=0.81),
        CutSegment(start=14.0, end=18.0, action="speed_up", speed_factor=1.8, reasoning="Repetitive setup — compress to keep momentum", confidence_score=0.76),
        CutSegment(start=18.0, end=25.0, action="keep", reasoning="Main story beat, talking head, good light", confidence_score=0.85),
        CutSegment(start=25.0, end=28.0, action="zoom_in", speed_factor=0.75, reasoning="Climax moment — slow zoom for dramatic emphasis", confidence_score=0.79),
        CutSegment(start=28.0, end=36.0, action="keep", reasoning="Payoff + CTA, music swell, face framed right", confidence_score=0.90),
    ]
    return EditPlan(
        video_title=video_title,
        target_pacing="moderate",
        timeline=segments,
        suggested_music_bpm=90,
        execution_mode=mode,
        user_script=story,
        story_outline=story_outline,
        story_matches=story_matches or [],
    )


def _plan_to_dataframe(plan: EditPlan) -> pd.DataFrame:
    rows = []
    for i, seg in enumerate(plan.timeline):
        rows.append(
            {
                "#": i,
                "start (s)": seg.start,
                "end (s)": seg.end,
                "action": seg.action,
                "speed_factor": seg.speed_factor,
                "reasoning": seg.reasoning,
                "confidence": seg.confidence_score,
            }
        )
    return pd.DataFrame(rows)


def _dataframe_to_plan(df: pd.DataFrame, plan: EditPlan) -> EditPlan:
    timeline = [
        CutSegment(
            start=float(row["start (s)"]),
            end=float(row["end (s)"]),
            action=str(row["action"]),
            speed_factor=float(row.get("speed_factor", 1.0) or 1.0),
            reasoning=str(row.get("reasoning", "")),
            confidence_score=float(row.get("confidence", 1.0) or 1.0),
        )
        for _, row in df.iterrows()
    ]
    return plan.model_copy(update={"timeline": timeline})


def _log_feedback_overrides(prev: EditPlan, new: EditPlan) -> int:
    """Persist the user's latest timeline overrides to ``data/feedback.json``.

    Diffs the previous plan state against the freshly edited one so each manual
    accept/reject decision is recorded exactly once, with the profile attached.
    """
    store = FeedbackStore()
    count = store.log_plan_overrides(prev, new, video_title=new.video_title, profile=st.session_state.get("profile_key", ""))
    return count


def _audio_timeline_chart(analysis: AudioAnalysis) -> alt.Chart:
    """Layered timeline: silence + high-energy bands, beat ticks, downbeat rules.

    Design follows the dataviz method: categorical hue order fixed by series
    (never cycled), a single shared time axis, thin rounded bands with a gap
    between fills, ≥8px tick markers, and a dashed rule for measure boundaries
    (a reference, not a series). Light/dark steps are selected from the theme.
    """
    base_theme = st.get_option("theme.base")
    base_theme = base_theme if base_theme in ("light", "dark") else "light"
    series = {
        "High energy": {"light": "#2a78d6", "dark": "#3987e5"},  # categorical slot 1
        "Silence": {"light": "#eb6834", "dark": "#d95926"},  # categorical slot 2
        "Beat": {"light": "#1baf7a", "dark": "#199e70"},  # categorical slot 3
    }
    color_of = {k: v[base_theme] for k, v in series.items()}
    muted = "#52514e" if base_theme == "light" else "#c3c2b7"

    bands = pd.DataFrame(
        [
            {"start": r.start, "end": r.end, "kind": "Silence"}
            for r in analysis.silence_regions
        ]
        + [
            {"start": w.start, "end": w.end, "kind": "High energy"}
            for w in analysis.high_energy_windows
        ]
    )
    beats = pd.DataFrame(
        [{"time": b, "kind": "Beat"} for b in analysis.beats] if analysis.beats else None
    )
    downbeats = pd.DataFrame(
        [{"time": d} for d in analysis.downbeats] if analysis.downbeats else None
    )

    chart = alt.layer(
        alt.Chart(bands)
        .mark_bar(height=16, cornerRadius=3)
        .encode(
            x=alt.X("start:Q", title="time (s)", axis=alt.Axis(grid=False)),
            x2="end:Q",
            y=alt.Y(
                "kind:N",
                title=None,
                sort=["High energy", "Silence"],
                axis=alt.Axis(domain=False, ticks=False),
            ),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=["High energy", "Silence"],
                    range=[color_of["High energy"], color_of["Silence"]],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("kind:N", title="Region"),
                alt.Tooltip("start:Q", title="start (s)", format=".2f"),
                alt.Tooltip("end:Q", title="end (s)", format=".2f"),
            ],
        ),
        alt.Chart(beats)
        .mark_tick(color=color_of["Beat"], thickness=2, size=12)
        .encode(
            x="time:Q",
            y=alt.Y(
                "kind:N",
                title=None,
                sort=["Beat"],
                axis=alt.Axis(domain=False, ticks=False),
            ),
        ),
        alt.Chart(downbeats).mark_rule(color=muted, strokeDash=[4, 3], opacity=0.7).encode(x="time:Q"),
    ).resolve_scale(y="independent").properties(
        height=110,
        title=alt.TitleParams("Audio timeline — silence, high-energy windows & beat grid", anchor="start", dy=-6),
    )
    return chart


def render_audio_analysis_results(analysis: AudioAnalysis) -> None:
    """Render a completed AudioAnalysis in Tab 2 (metrics, transcript, energy)."""
    source = "🟢 real (Whisper + Librosa)" if analysis.source == "real" else "🟡 mock fallback"
    st.caption(f"Analysis source: {source} · duration **{analysis.duration_sec:.1f}s**")

    col_dur, col_bpm, col_beats, col_sil = st.columns(4)
    col_dur.metric("Duration", f"{analysis.duration_sec:.1f}s")
    col_bpm.metric("BPM", f"{analysis.bpm:.0f}")
    col_beats.metric("Beats detected", len(analysis.beats))
    col_sil.metric("Silence gaps", len(analysis.silence_regions))

    has_timeline = analysis.silence_regions or analysis.high_energy_windows or analysis.beats
    if has_timeline:
        st.markdown("#### 🎚️ Audio timeline")
        st.altair_chart(_audio_timeline_chart(analysis), use_container_width=True)
        st.caption("Dashed rules mark 4/4 measure downbeats — Phase 3 snaps cuts onto them.")

    with st.expander("📝 Transcript", expanded=True):
        if analysis.transcript:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "start (s)": s.start,
                            "end (s)": s.end,
                            "text": s.text,
                            "conf": s.confidence,
                        }
                        for s in analysis.transcript
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No speech detected (Whisper unavailable or silent clip).")

    col_sil_tab, col_energy_tab = st.columns(2)
    with col_sil_tab, st.expander("🔇 Silence regions (>1.5s)"):
        if analysis.silence_regions:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"start (s)": r.start, "end (s)": r.end, "duration (s)": r.duration}
                        for r in analysis.silence_regions
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.write("No silence regions detected.")

    with col_energy_tab, st.expander("⚡ High-energy windows (top 20%)"):
        if analysis.high_energy_windows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "start (s)": w.start,
                            "end (s)": w.end,
                            "peak_rms": w.peak_rms,
                        }
                        for w in analysis.high_energy_windows
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.write("No high-energy windows detected.")

    st.caption("Beat/downbeat grids feed the Phase 3 edit engine for beat-synced cut snapping.")


def render_vision_analysis_results(vision: VisionAnalysis) -> None:
    """Render a completed VisionAnalysis in Tab 2 (scenes, tags, objects, quality)."""
    source = "🟢 real (PySceneDetect + OpenCV + CLIP + YOLOv8)" if vision.source == "real" else "🟡 mock fallback"
    st.caption(f"Vision source: {source} · duration **{vision.duration_sec:.1f}s**")

    col_scenes, col_tags, col_objects, col_bad = st.columns(4)
    col_scenes.metric("Scene cuts", len(vision.scene_boundaries))
    col_tags.metric("Scene tags", ", ".join(vision.scene_tags) or "—")
    col_objects.metric("Objects", ", ".join(vision.objects) or "—")
    bad = [m for m in vision.quality if m.flags]
    col_bad.metric("Problem spans", len(bad))

    if vision.scene_boundaries:
        st.markdown("#### 🎬 Scene boundaries")
        st.dataframe(
            pd.DataFrame(
                {
                    "#": range(1, len(vision.scene_boundaries) + 1),
                    "cut at (s)": vision.scene_boundaries,
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    with st.expander("🔍 Quality flags (blur / shake / exposure)", expanded=bool(bad)):
        if vision.quality:
            rows = []
            for m in vision.quality:
                rows.append(
                    {
                        "start (s)": m.start,
                        "end (s)": m.end,
                        "blur": m.blur_score,
                        "shake": m.shake_score,
                        "exposure": m.exposure_score,
                        "flags": ", ".join(m.flags) or "ok",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("`blur` = Laplacian variance (higher = sharper) · `shake` = mean frame motion · `exposure` = 0–1 (0.5 ideal).")
        else:
            st.info("No quality metrics computed.")

    st.caption("Scene cuts, tags and quality flags are injected into the AI cut-plan prompt (Phase 5).")


# ---------------------------------------------------------------------------
# Tab 1 — Script Generator
# ---------------------------------------------------------------------------


def render_script_tab() -> None:
    st.subheader("🖊️ Script Generator")
    st.caption("Type a rough idea and CoDirector AI expands it into a full script with hooks, chapters and b-roll.")

    status = _ollama_status()
    if status["available"]:
        st.success(f"✅ Ollama online at `{status['host']}` — models: {', '.join(status['models']) or 'none pulled yet'}")
    else:
        st.warning(f"⚡ Ollama offline at `{status['host']}` — falling back to **mock script data**.")

    col_idea, col_opts = st.columns([3, 1])
    with col_idea:
        idea = st.text_area(
            "Your idea",
            value=st.session_state.get("last_idea") or "",
            placeholder="e.g. " + SAMPLE_IDEA,
            height=110,
        )
    with col_opts:
        video_type = st.radio(
            "Target format",
            options=["vlog_10_15min", "shorts_1_2min", "cinematic"],
            index=0,
            format_func={
                "vlog_10_15min": "Vlog (10–15 min)",
                "shorts_1_2min": "Short / Reel (1–2 min)",
                "cinematic": "Cinematic",
            }.get,
        )
        profile_key = st.selectbox("Editing profile", options=get_profile_names(), index=get_profile_names().index(default_profile_key()) if default_profile_key() in get_profile_names() else 0)
        force_mock = st.checkbox("Force mock data (no Ollama)", value=not status["available"])

    btn_gen, btn_sample = st.columns(2)
    with btn_gen:
        generate = st.button("✨ Generate Script", type="primary", use_container_width=True)
    with btn_sample:
        st.button("Load sample idea", use_container_width=True, on_click=lambda: st.session_state.update(last_idea=SAMPLE_IDEA))

    if generate:
        if not idea.strip():
            st.error("Please enter an idea first.")
            return
        st.session_state["last_idea"] = idea.strip()
        with st.spinner("Generating script… (or building mock)"):
            generator = ScriptGenerator()
            if force_mock:
                script = generate_mock_script(idea.strip(), video_type, profile_key)
            else:
                script = generator.generate_script(idea.strip(), video_type, profile_key)
            if getattr(generator, "last_error", None):
                st.info(generator.last_error)
        st.session_state["script"] = script
        st.session_state["timeline_df"] = None  # invalidate timeline cache

    script: Script | None = st.session_state.get("script")
    if script is None:
        st.info("👈 Enter an idea and hit **Generate Script** to see the breakdown.")
        return

    st.divider()
    st.markdown(f"### 🎞️ {script.title}")
    meta = {
        "Format": script.target_video_type,
        "Sections": len(script.sections),
        "Total duration (est.)": f"{sum(s.estimated_duration_sec for s in script.sections):.0f} sec",
    }
    for k, v in meta.items():
        st.markdown(f"**{k}:** {v}")

    st.markdown("#### Chapter breakdown")
    for idx, section in enumerate(script.sections, start=1):
        with st.expander(
            f"**{idx}. {section.section_type.upper()}** — {section.title}  "
            f"`{section.estimated_duration_sec:.0f}s` · 🎭 {section.emotional_beat}",
            expanded=idx == 1,
        ):
            st.write(section.spoken_text)
            if section.b_roll_suggestions:
                st.markdown("**B-Roll ideas:**")
                st.markdown(
                    "".join(f"&nbsp;&nbsp;🎥 {b}<br>" for b in section.b_roll_suggestions),
                    unsafe_allow_html=True,
                )

    st.divider()
    col_full, col_dl = st.columns([3, 1])
    with col_full, st.expander("📜 Full narration (copy-paste)"):
        st.text_area("full_text", script.full_text, height=220, label_visibility="collapsed")
    with col_dl:
        st.download_button(
            "⬇️ Download script.json",
            data=script.model_dump_json(indent=2),
            file_name="script.json",
            mime="application/json",
            use_container_width=True,
        )

    with st.expander("🤖 System prompt used (Phase 1 template)"):
        st.code(SCRIPT_GENERATION_SYSTEM_PROMPT, language="markdown")


# ---------------------------------------------------------------------------
# Tab 2 — Raw Video & Analysis
# ---------------------------------------------------------------------------


def render_analysis_tab() -> None:
    st.subheader("📹 Raw Video & Analysis")
    st.caption("Upload footage, choose an execution mode, and preview it in a raw HTML5 player.")

    uploaded = st.file_uploader(
        "Drop a video file",
        type=["mp4", "mov", "avi", "mkv", "m4v", "webm"],
        help="Analysis pipeline (Whisper, Librosa, PySceneDetect, CLIP, YOLOv8) lands in Phases 2–5.",
    )

    mode_label = st.radio(
        "Execution mode",
        options=["Manual Approval", "Fully Automated"],
        index=0,
        horizontal=True,
        help="Manual: approve cuts in the Timeline tab before render. Automated: queue for batch render.",
    )
    execution_mode: ExecutionMode = "fully_automated" if mode_label == "Fully Automated" else "manual_approval"
    st.session_state["execution_mode"] = execution_mode

    if uploaded is not None:
        st.session_state["uploaded_video_name"] = uploaded.name
        video_path = Path("temp") / uploaded.name
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.write_bytes(uploaded.getbuffer())

        st.video(str(video_path))
        st.caption(f"Saved to `{video_path}` — stage it through the Phase 2–5 analysis engines.")

        # Phase 2 capability banner
        missing = [
            name
            for name, ok in [
                ("librosa", is_librosa_available()),
                ("openai-whisper", is_whisper_available()),
                ("ffmpeg", ffmpeg_available()),
            ]
            if not ok
        ]
        if missing:
            st.warning(
                f"Missing analysis deps: {', '.join(missing)}. "
                "Audio analysis will fall back to **mock data** until they're installed."
            )

        col_run, col_vision, col_plan, col_edit = st.columns(4)
        with col_run:
            run_analysis = st.button(
                "🔍 Run Audio Analysis",
                type="primary",
                use_container_width=True,
                help="Whisper transcription + Librosa BPM/energy/beat-grid.",
            )
        with col_vision:
            run_vision = st.button(
                "👁️ Run Vision Analysis",
                use_container_width=True,
                help="PySceneDetect cuts + OpenCV quality + CLIP tags + YOLOv8 objects.",
            )
        with col_plan:
            if st.button("⚡ Load mock cut manifest", use_container_width=True):
                story, outline = _resolve_story()
                mock_analysis = generate_mock_audio_analysis(uploaded.name)
                matches = _build_story_matches(mock_analysis, None, story, outline, force_mock=True)
                st.session_state["edit_plan"] = _build_mock_edit_plan(
                    video_title=uploaded.name,
                    mode=execution_mode,
                    story=story,
                    story_outline=outline or None,
                    story_matches=matches,
                )
                st.session_state["story_matches"] = matches
                st.session_state["timeline_df"] = None
                st.success("Mock EditPlan loaded — open the **AI Cut Manifest** tab.")
        with col_edit:
            gen_cut_plan = st.button(
                "🤖 Generate AI Cut Plan",
                type="primary",
                use_container_width=True,
                help="Ollama edit-decision engine — rule-based fallback when offline.",
            )

        st.divider()
        st.markdown("#### 🎭 Story for this edit")
        st.caption("Script-guided editing aligns your script (Tab 1) or a custom outline to the footage — core beats are kept sequentially, off-script rambling is cut unless it's a high-energy moment.")
        tab1_script = st.session_state.get("script")
        if tab1_script is not None:
            st.radio(
                "Story source",
                options=["script", "outline"],
                index=0 if st.session_state.get("story_source") == "script" else 1,
                key="story_source",
                horizontal=True,
                format_func={"script": "📜 Script from Tab 1", "outline": "📝 Custom outline"}.get,
            )
        else:
            st.session_state["story_source"] = "outline"
            st.info("No script generated in Tab 1 — you can still paste a custom story/vlog outline below.")
        if st.session_state.get("story_source") == "outline":
            st.session_state["story_outline"] = st.text_area(
                "Story / vlog outline (one beat per line)",
                value=st.session_state.get("story_outline") or "",
                placeholder=(
                    "Hook — the street food stall that looked too good to be true\n"
                    "Setup — waiting in line, ordering, first bite\n"
                    "Climax — the moment it all went wrong\n"
                    "Outro — the recovery + subscribe"
                ),
                height=130,
            )
            outline_ready = bool((st.session_state.get("story_outline") or "").strip())
        else:
            st.session_state["story_outline"] = ""
            outline_ready = False
            st.caption(f"Using the Tab 1 script: **{tab1_script.title}** — {len(tab1_script.sections)} story beats.")
        force_mock_story = st.checkbox(
            "Force mock story mapping (instant, deterministic)",
            value=False,
            help="Skip keyword alignment and use a fixed beat->clip mapping that shows all three statuses.",
        )
        if st.session_state.get("story_source") == "outline" and not outline_ready:
            st.caption("⚠️ Paste an outline above — without one the plan has no script guidance (falls back to plain analysis editing).")
        st.divider()

        profile_key = st.selectbox(
            "Editing profile (steers AI cut decisions)",
            options=get_profile_names(),
            index=get_profile_names().index(default_profile_key()) if default_profile_key() in get_profile_names() else 0,
            help="Profile rules: silence thresholds, pacing mode, jump cuts, target BPM.",
        )

        force_rule_based = st.checkbox(
            "Force rule-based plan (no Ollama)",
            value=False,
            help="Deterministic plan from the analysis — skip the LLM for instant previews.",
        )

        force_mock_audio = st.checkbox(
            "Force mock analysis (instant, no Whisper/Librosa)",
            value=False,
            help="Skip model inference and use deterministic mock audio data.",
        )

        force_mock_vision = st.checkbox(
            "Force mock vision (instant, no CLIP/YOLO)",
            value=False,
            help="Skip CLIP/YOLO model inference and use deterministic mock scene context.",
        )

        if run_analysis:
            if force_mock_audio:
                st.session_state["audio_analysis"] = generate_mock_audio_analysis(uploaded.name)
            else:
                with st.spinner("Analyzing audio — Whisper transcription + Librosa BPM/beat grid…"):
                    analyzer = AudioAnalyzer()
                    analysis = analyzer.analyze(video_path)
                st.session_state["audio_analysis"] = analysis
                if analyzer.last_error:
                    st.info(analyzer.last_error)

        if run_vision:
            with st.spinner("Analyzing vision — scene cuts + OpenCV quality + CLIP tags + YOLOv8 (or mock)…"):
                known = st.session_state.get("audio_analysis")
                duration = known.duration_sec if known is not None and known.video_title == uploaded.name else None
                va = VisionAnalyzer()
                if force_mock_vision:
                    # Skip every real stage — instant, deterministic preview.
                    vision = va.analyze(video_path, duration_sec=duration, force_mock=True)
                else:
                    detector = SceneDetector()
                    boundaries = detector.detect(video_path, duration_sec=duration)
                    qa = QualityAnalyzer()
                    quality = qa.analyze(video_path)
                    vision = va.analyze(
                        video_path,
                        duration_sec=duration,
                        scene_boundaries=boundaries,
                        quality=quality,
                    )
                    errors = [e for e in (detector.last_error, qa.last_error, va.last_error) if e]
                    if errors:
                        st.info(" | ".join(errors))
            st.session_state["vision_analysis"] = vision
            st.success(
                f"Vision context ready — {len(vision.scene_boundaries)} scene cuts, "
                f"{len(vision.scene_tags)} tags, {len(vision.objects)} objects."
            )

        if gen_cut_plan:
            st.session_state["profile_key"] = profile_key
            analysis_for_plan = st.session_state.get("audio_analysis")
            if analysis_for_plan is None or analysis_for_plan.video_title != uploaded.name:
                analysis_for_plan = generate_mock_audio_analysis(uploaded.name)
            known_vision = st.session_state.get("vision_analysis")
            vision_for_plan = known_vision if known_vision is not None and known_vision.video_title == uploaded.name else None
            story, outline = _resolve_story()
            matches = _build_story_matches(analysis_for_plan, vision_for_plan, story, outline, force_mock=force_mock_story)
            engine = EditingEngine()
            with st.spinner("Building AI cut plan — Ollama edit-decision engine…"):
                plan = engine.build_edit_plan(
                    analysis_for_plan,
                    video_title=uploaded.name,
                    profile_key=profile_key,
                    execution_mode=execution_mode,
                    force_rule_based=force_rule_based,
                    vision=vision_for_plan,
                    past_feedback=_feedback_store.feedback_rules(),
                    story=story,
                    story_outline=outline or None,
                    story_matches=matches,
                )
            if engine.last_error:
                st.info(engine.last_error)
            st.session_state["edit_plan"] = plan
            st.session_state["story_matches"] = matches
            st.session_state["timeline_df"] = None
            source = "rule-based" if engine.used_fallback else "LLM"
            guided = f" · **{len(matches)} story beats aligned**" if matches else ""
            st.success(
                f"Cut plan ready — {len(plan.timeline)} segments from a **{source}** decision{guided}. "
                "Open the **AI Cut Manifest** tab to review & override."
            )

        analysis = st.session_state.get("audio_analysis")
        if analysis is not None and analysis.video_title == uploaded.name:
            render_audio_analysis_results(analysis)
        vision = st.session_state.get("vision_analysis")
        if vision is not None and vision.video_title == uploaded.name:
            render_vision_analysis_results(vision)
    else:
        st.info("No video uploaded yet. Upload a clip to preview it and stage the analysis pipeline.")
        if st.button("Load sample mock manifest without video", use_container_width=True):
            story, outline = _resolve_story()
            mock_analysis = generate_mock_audio_analysis("sample_vlog.mp4")
            matches = _build_story_matches(mock_analysis, None, story, outline, force_mock=True)
            st.session_state["edit_plan"] = _build_mock_edit_plan(
                mode=execution_mode, story=story, story_outline=outline or None, story_matches=matches
            )
            st.session_state["story_matches"] = matches
            st.session_state["timeline_df"] = None
            st.success("Mock EditPlan loaded — open the **AI Cut Manifest** tab.")


# ---------------------------------------------------------------------------
# Tab 3 — AI Cut Manifest & Timeline
# ---------------------------------------------------------------------------


def render_story_mapping(plan: EditPlan) -> None:
    """Visualize how raw clips align to script beats next to the cut decisions."""
    st.markdown("#### 🗺️ Story mapping — script beats → raw video")
    matched = sum(1 for m in plan.story_matches if m.status == "matched")
    off = sum(1 for m in plan.story_matches if m.status == "off_script")
    missing = sum(1 for m in plan.story_matches if m.status == "missing")
    st.caption(
        f"{len(plan.story_matches)} story beat(s) · "
        f"**{matched} matched** · **{off} off-script** · **{missing} missing** — "
        "matched beats are preserved sequentially (Rule A), off-script spans are "
        "cut unless high-energy (Rule B), profile pacing applies on top (Rule C)."
    )

    chart = _story_mapping_chart(plan)
    if chart is not None:
        st.altair_chart(chart, use_container_width=True)

    if plan.story_matches:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "beat": m.script_beat_id,
                        "status": m.status,
                        "video_start (s)": m.video_start,
                        "video_end (s)": m.video_end,
                        "confidence": m.match_confidence,
                        "matched transcript": m.matched_text[:120],
                    }
                    for m in plan.story_matches
                ]
            ),
            hide_index=True,
            use_container_width=True,
            column_config={
                "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, width="small"),
            },
        )
    else:
        st.caption("No story beats aligned yet.")


def render_manifest_tab() -> None:
    st.subheader("✂️ AI Cut Manifest & Timeline")
    st.caption("Review the deterministic edit plan. Override any segment's action or speed; changes persist in-session.")

    plan: EditPlan | None = st.session_state.get("edit_plan")
    if plan is None:
        plan = _build_mock_edit_plan(mode=st.session_state["execution_mode"])
        st.session_state["edit_plan"] = plan

    plan_key = id(plan)
    if st.session_state.get("timeline_df") is None or st.session_state.get("timeline_key") != plan_key:
        st.session_state["timeline_df"] = _plan_to_dataframe(plan)
        st.session_state["timeline_key"] = plan_key

    col_meta, col_mode, col_bpm = st.columns(3)
    col_meta.metric("Video", plan.video_title)
    col_mode.metric("Execution mode", _mode_label(plan.execution_mode))
    col_bpm.metric("Suggested music BPM", plan.suggested_music_bpm)

    total_in = sum(seg.duration for seg in plan.timeline)
    kept = sum(seg.duration for seg in plan.timeline if seg.action == "keep")
    st.caption(
        f"Input **{total_in:.1f}s** → kept **{kept:.1f}s** ("
        f"{total_in - kept:.1f}s removed/compressed) · {len(plan.timeline)} segments"
    )

    if plan.story_matches:
        render_story_mapping(plan)
    else:
        story, outline = _resolve_story()
        if story is not None or (outline or "").strip():
            st.markdown("#### 🗺️ Story mapping — script beats → raw video")
            st.caption("No beats aligned yet for this plan. Align the script/outline to the clip to enable script-guided rules.")
            if st.button("🗺️ Auto-align story beats to this clip", use_container_width=False):
                analysis = _analysis_for_title(plan.video_title)
                known_vision = st.session_state.get("vision_analysis")
                vision = known_vision if known_vision is not None and known_vision.video_title == plan.video_title else None
                matches = _build_story_matches(analysis, vision, story, outline, force_mock=not bool(analysis.transcript))
                if matches:
                    st.session_state["edit_plan"] = plan.model_copy(update={"story_matches": matches})
                    st.session_state["story_matches"] = matches
                    st.rerun()
                else:
                    st.warning("No story beats found — paste an outline or generate a script in Tab 1.")

    df = st.session_state["timeline_df"]
    edited = st.data_editor(
        df,
        key="timeline_editor",
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        column_config={
            "#": st.column_config.NumberColumn("#", disabled=True, width="small"),
            "start (s)": st.column_config.NumberColumn("start (s)", disabled=True, width="small"),
            "end (s)": st.column_config.NumberColumn("end (s)", disabled=True, width="small"),
            "action": st.column_config.SelectboxColumn(
                "action",
                options=["keep", "cut", "speed_up", "zoom_in"],
                width="small",
                help="Override: Keep | Cut | Speed Up | Zoom In",
            ),
            "speed_factor": st.column_config.NumberColumn(
                "speed",
                min_value=0.25,
                max_value=4.0,
                step=0.25,
                help="1.0 normal · >1 faster · <1 slow-mo",
            ),
            "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, width="small"),
            "reasoning": st.column_config.TextColumn("reasoning", help="Why the engine chose this"),
        },
    )

    if edited is not None:
        st.session_state["timeline_df"] = edited
        updated = _dataframe_to_plan(edited, plan)
        if updated != plan:
            _log_feedback_overrides(plan, updated)
            st.session_state["edit_plan"] = updated
            st.toast("Timeline updated ✓", icon="✂️")

    col1, col2, col3, col4, col5 = st.columns(5)
    bulk = {
        col1: ("All Keep", "keep"),
        col2: ("All Cut", "cut"),
        col3: ("All Speed Up", "speed_up"),
        col4: ("All Zoom In", "zoom_in"),
        col5: ("Reset Mock", None),
    }
    for col, (label, action) in bulk.items():
        with col:
            if st.button(label, use_container_width=True):
                if action is None:
                    st.session_state["edit_plan"] = _build_mock_edit_plan(
                        video_title=plan.video_title, mode=plan.execution_mode
                    )
                else:
                    current = st.session_state["edit_plan"]
                    updated_bulk = current.model_copy(
                        update={
                            "timeline": [
                                seg.model_copy(update={"action": action, "speed_factor": 1.8 if action == "speed_up" else 0.75 if action == "zoom_in" else seg.speed_factor})
                                for seg in current.timeline
                            ]
                        }
                    )
                    _log_feedback_overrides(current, updated_bulk)
                    st.session_state["edit_plan"] = updated_bulk
                st.session_state["timeline_df"] = None
                st.rerun()

    st.divider()
    st.download_button(
        "⬇️ Export edit_plan.json",
        data=st.session_state["edit_plan"].model_dump_json(indent=2),
        file_name="edit_plan.json",
        mime="application/json",
        key="dl_plan",
    )

    with st.expander("ℹ️ About this manifest"):
        st.markdown(
            "The `EditPlan` is produced deterministically by the **Ollama edit-decision "
            "engine** (Phase 3) from transcripts, energy arrays and shot boundaries — "
            "or from mock fallback data while offline. Manual overrides here are logged "
            "to `data/feedback.json` in Phase 6 to train future decisions."
        )


# ---------------------------------------------------------------------------
# Tab 4 — Captions & Style Preview
# ---------------------------------------------------------------------------


def render_captions_tab() -> None:
    st.subheader("💬 Captions & Style Preview")
    st.caption("Timed captions with face-aware auto-positioning (MediaPipe) and configurable safe zones.")

    styles = _load_caption_styles()
    captions = _build_mock_captions()

    col_gen, col_mock = st.columns(2)
    with col_gen:
        run_engine = st.button("⚙️ Run Caption Engine", type="primary", use_container_width=True)
    with col_mock:
        if st.button("♻️ Regenerate mock captions", use_container_width=True):
            st.session_state["captions"] = _build_mock_captions()
    force_mock_captions = st.checkbox(
        "Force rule-based positioning (skip MediaPipe face detection)",
        value=False,
        key="caption_force_mock",
    )
    if run_engine:
        video_name = st.session_state.get("uploaded_video_name")
        analysis = st.session_state.get("audio_analysis")
        if analysis is None or (video_name and analysis.video_title != video_name):
            analysis = generate_mock_audio_analysis(video_name or "clip.mp4")
        video_path = Path("temp") / video_name if video_name else None
        engine = CaptionEngine()
        with st.spinner("Positioning captions — sampling frames for faces…"):
            generated = engine.generate(
                analysis,
                video_path=video_path,
                style_preset=st.session_state.get("selected_style") or "cinematic",
                force_mock=force_mock_captions,
            )
        st.session_state["captions"] = generated
        if engine.used_fallback and engine.last_error:
            st.info(engine.last_error)
        st.success(f"{len(generated)} captions ready — {engine.repositioned} repositioned off faces.")
    captions = st.session_state.get("captions") or captions

    if mediapipe_available() and face_model_available():
        st.caption("✅ MediaPipe face detection ready — captions avoid faces automatically.")
    elif mediapipe_available():
        st.caption("MediaPipe installed — the face model downloads on demand at first use.")
    else:
        st.caption("MediaPipe not installed — caption positioning falls back to rule-based safe zones.")

    col_list, col_style = st.columns([2, 1], gap="large")

    with col_list:
        st.markdown("#### Caption list")
        caption_data = [
            {
                "start (s)": c.start,
                "end (s)": c.end,
                "text": c.text,
                "x": c.x_pos,
                "y": c.y_pos,
                "style": c.style_preset,
            }
            for c in captions
        ]
        st.dataframe(pd.DataFrame(caption_data), hide_index=True, use_container_width=True)

        st.markdown("#### Auto-positioning rules")
        for style_key, style in styles.items():
            pos = style.get("auto_positioning", {})
            with st.expander(f"**{style_key}** — {pos.get('x','center')}/{pos.get('y','bottom_safe')}"):
                st.json(
                    {
                        "safe_zones": pos.get("safe_zones", {}),
                        "avoid_faces": pos.get("avoid_faces", True),
                        "face_buffer_px": pos.get("face_buffer_px", 40),
                        "effects": style.get("effects", {}),
                        "colors": style.get("colors", {}),
                    }
                )

    with col_style:
        st.markdown("#### Live preview")
        selected_style = st.selectbox("Style preset", options=list(styles.keys()), index=0, key="selected_style")
        preview_text = st.text_input("Caption text", value=captions[0].text if captions else "Hello world!")
        style = styles.get(selected_style, next(iter(styles)))
        colors = style.get("colors", {})
        effects = style.get("effects", {})
        primary = colors.get("primary", "#FFFFFF")
        outline = colors.get("outline", "#000000")
        shadow = colors.get("shadow", "rgba(0,0,0,0.75)")
        size = style.get("font", {}).get("size_px", 72)
        weight = style.get("font", {}).get("weight", 600)
        animation = effects.get("animation", "fade")

        animation_css = {
            "fade": "@keyframes capfade {from{opacity:0} to{opacity:1}}",
            "pop": "@keyframes cappop {0%{transform:scale(.85);opacity:0} 100%{transform:scale(1);opacity:1}}",
            "slide": "@keyframes capsld {from{transform:translateY(20px);opacity:0} to{transform:translateY(0);opacity:1}}",
        }.get(animation, "")

        preview_html = f"""
        <style>{animation_css}</style>
        <div style="position:relative;width:100%;aspect-ratio:16/9;border-radius:12px;
                    background:linear-gradient(135deg,#1a1a2e 0%,#16213e 45%,#0f3460 100%);
                    display:flex;align-items:center;justify-content:center;overflow:hidden;">
          <div style="position:absolute;inset:0;background:radial-gradient(circle at 30% 20%,
                       rgba(255,255,255,0.08), transparent 60%);"></div>
          <div style="text-align:center;padding:0 6%;animation:{animation} 0.5s ease both;">
            <span style="font-family:{style.get('font',{}).get('family','sans-serif')},sans-serif;
                         font-size:{size}px;font-weight:{weight};color:{primary};
                         -webkit-text-stroke:1px {outline};text-shadow:2px 2px 0 {outline},
                         0 4px 12px {shadow};">
              {preview_text}
            </span>
          </div>
          <div style="position:absolute;bottom:8px;right:12px;color:rgba(255,255,255,0.45);
                      font-size:12px;font-family:monospace;">style: {selected_style} · {animation}</div>
        </div>
        """
        st.markdown(preview_html, unsafe_allow_html=True)
        st.caption("Preview approximates the letterbox safe-zone; real positioning is computed per-frame by MediaPipe.")

        st.markdown("#### Style details")
        st.json(style)


# ---------------------------------------------------------------------------
# Tab 5 — Render & Export
# ---------------------------------------------------------------------------


def render_publish_section(video_name: str | None) -> None:
    """LLM chapter markers + guarded YouTube publish for the last render (Phase 6)."""
    rendered = Path("outputs") / f"{Path(video_name).stem}_cut.mp4" if video_name else None
    if rendered is None or not rendered.exists():
        st.info("Render a video above to enable chapter generation & publishing.")
        return

    with st.expander("Generate chapters & publish to YouTube", expanded=False):
        if st.button("⚙️ Generate chapter markers", use_container_width=False):
            analysis = st.session_state.get("audio_analysis")
            if analysis is None or (video_name and analysis.video_title != video_name):
                analysis = generate_mock_audio_analysis(video_name or "clip")
            generator = ChapterGenerator()
            chapters = generator.generate(analysis)
            st.session_state["chapters"] = chapters
            st.session_state["publish_report"] = None
            if generator.used_fallback and generator.last_error:
                st.info(generator.last_error)
            st.success(f"{len(chapters)} chapter markers ready.")
        chapters = st.session_state.get("chapters") or []
        if chapters:
            st.code(format_chapters(chapters), language="text")
        else:
            st.caption("No chapters yet — generate markers to embed timestamps in the description.")

        title = st.text_input("Video title", value=Path(rendered).stem.replace("_cut", ""), key="publish_title")
        description = st.text_area("Description", value="Automatically cut with CoDirector AI.", key="publish_desc")
        privacy = st.selectbox("Privacy", options=["unlisted", "private", "public"], index=0, key="publish_privacy")
        if youtube_available():
            st.caption("YouTube API configured — a real upload will be attempted.")
        else:
            st.caption("YouTube API not configured — publish returns a mock report with setup steps.")
        if st.button("📤 Publish to YouTube", type="primary", disabled=not chapters):
            report = YoutubePublisher().publish(
                str(rendered),
                title=title,
                description=description,
                chapters=chapters,
                privacy_status=privacy,
            )
            st.session_state["publish_report"] = report
        report = st.session_state.get("publish_report")
        if report:
            if report.get("published"):
                st.success(f"✅ Published → {report['url']} ({report.get('privacy_status')})")
            else:
                st.info("Publishing unavailable (no YouTube credentials) — mock publish report:")
            st.json(report)


def render_render_tab() -> None:
    st.subheader("🎞️ Render & Export")
    st.caption("FFmpeg executor (Phase 4) turns the approved EditPlan into a rendered video — sliced, speed-ramped, beat-snapped, captioned and concatenated.")

    plan: EditPlan | None = st.session_state.get("edit_plan")
    video_name = st.session_state.get("uploaded_video_name")
    source = Path("temp") / video_name if video_name else None

    col_in, col_out, col_mode = st.columns(3)
    col_in.metric("Input", video_name or "—")
    col_out.metric("Suggested BPM", plan.suggested_music_bpm if plan else "—")
    col_mode.metric("Execution mode", _mode_label(plan.execution_mode) if plan else "—")

    if not ffmpeg_available():
        st.warning("FFmpeg not found on PATH — install it (with libass) to render.")

    st.markdown("#### Render progress")
    progress = st.progress(0.0, text="Idle — press **Render Video**")
    status_text = st.empty()

    can_render = plan is not None and source is not None and source.exists()
    if not can_render:
        st.info("Upload a video in **Tab 2** and generate an AI cut plan to enable rendering.")

    if st.button("▶️ Render Video", type="primary", disabled=not can_render):
        beats = None
        analysis = st.session_state.get("audio_analysis")
        if analysis is not None and video_name and analysis.video_title == video_name:
            beats = analysis.beats
        captions = st.session_state.get("captions")
        output = Path("outputs") / f"{Path(video_name).stem}_cut.mp4"

        def _on_progress(fraction: float, message: str) -> None:
            progress.progress(min(fraction, 1.0), text=message)
            status_text.caption(message)

        try:
            executor = RenderExecutor()
            with st.spinner("Rendering…"):
                report = executor.render(plan, source, output_path=output, beats=beats, captions=captions, progress=_on_progress)
        except RenderError as exc:
            st.error(f"Render failed: {exc}")
            return

        st.session_state["render_report"] = report
        progress.progress(1.0, text="Done")
        duration = report.get("output_duration_sec")
        duration_txt = f"{duration:.1f}s" if duration is not None else "?"
        st.success(
            f"✅ Render complete — {duration_txt} output from {report['segments_rendered']} "
            f"segments ({report['cut_segments_skipped']} cut, "
            f"{'beats snapped' if report['beats_snapped'] else 'no beat grid'})."
        )
        st.download_button(
            "⬇️ Download rendered video",
            data=output.read_bytes(),
            file_name=output.name,
            mime="video/mp4",
            use_container_width=False,
        )
        with st.expander("📦 Render report"):
            st.json(report)

    st.markdown("#### 🚀 Chapters & YouTube publish")
    render_publish_section(video_name)

    st.markdown("#### Output preview")
    with st.container(border=True):
        rendered = Path("outputs") / f"{Path(video_name).stem}_cut.mp4" if video_name else None
        if rendered is not None and rendered.exists():
            st.video(str(rendered))
            st.caption("Rendered from the approved EditPlan — the preview above is the actual output file.")
        else:
            st.markdown("🎬 *Rendered clip will appear here after you press **Render Video**.*")

    if st.button("Clear session state", use_container_width=False):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ---------------------------------------------------------------------------
# Tab 6 — Batch & Feedback
# ---------------------------------------------------------------------------


def render_batch_tab() -> None:
    st.subheader("📦 Batch & Feedback")
    st.caption(
        "Unattended batch renders from a drop folder, plus the learned preference "
        "rules your manual overrides taught the AI."
    )

    st.markdown("#### 🗂️ Render queue")
    uploaded_files = st.file_uploader(
        "Drop videos to queue for batch render",
        type=["mp4", "mov", "avi", "mkv", "m4v", "webm"],
        accept_multiple_files=True,
        key="batch_uploader",
        help="Each file is saved to temp/ and enqueued in data/jobs.json.",
    )
    if uploaded_files:
        added = 0
        for file in uploaded_files:
            path = Path("temp") / file.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(file.getbuffer())
            if not any(job.video_path == str(path) for job in _job_store.jobs):
                _job_store.add(
                    str(path),
                    profile=default_profile_key(),
                    execution_mode=st.session_state["execution_mode"],
                )
                added += 1
        if added:
            st.success(f"Queued {added} job(s) for batch render.")

    jobs = _job_store.list()
    if jobs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "job_id": job.job_id,
                        "video": Path(job.video_path).name,
                        "profile": job.profile,
                        "mode": job.execution_mode,
                        "status": job.status,
                        "output": job.output_path or "",
                        "error": job.error or "",
                    }
                    for job in jobs
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            f"{len(_job_store.pending())} pending · "
            f"{sum(1 for job in jobs if job.status == 'completed')} completed · "
            f"{sum(1 for job in jobs if job.status == 'failed')} failed"
        )
    else:
        st.info("Queue is empty — drop videos above to enqueue jobs.")

    col_worker, col_step, col_clear = st.columns(3)
    with col_worker:
        worker_label = "⏹ Stop worker" if _job_processor.worker_running else "▶️ Start worker"
        if st.button(worker_label, use_container_width=True):
            if _job_processor.worker_running:
                _job_processor.stop_worker()
            else:
                _job_processor.start_worker()
    with col_step:
        if st.button("▶️ Process next job (sync)", use_container_width=True):
            result = _job_processor.process_one()
            if result is None:
                st.info("Queue is empty — nothing to process.")
            else:
                st.session_state["batch_results"] = [result, *st.session_state["batch_results"]][:10]
    with col_clear:
        if st.button("🗑️ Clear completed & failed", use_container_width=True):
            removed = 0
            for job in list(_job_store.jobs):
                if job.status in ("completed", "failed"):
                    _job_store.remove(job.job_id)
                    removed += 1
            if removed:
                st.toast(f"Removed {removed} finished job(s).", icon="🗑️")

    if st.session_state["batch_results"]:
        st.markdown("#### Recent results")
        for result in st.session_state["batch_results"]:
            st.json(result)

    st.divider()
    st.markdown("#### 🧠 Learned feedback")
    st.caption(
        f"{_feedback_store.count('override')} overrides · "
        f"{_feedback_store.count('accept')} accepts logged to `data/feedback.json`"
    )
    rules = _feedback_store.feedback_rules()
    st.code(rules or "(no feedback yet — override segments in the AI Cut Manifest tab)", language="text")
    if st.button("Clear feedback log", use_container_width=False):
        _feedback_store.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("🎬 CoDirector AI")
    st.caption("Local-first AI video co-pilot")
    st.divider()
    st.markdown("**Core modules**")
    st.markdown("- `core/schema.py` — Pydantic models")
    st.markdown("- `core/script_generator.py` — Ollama + mock fallback")
    st.markdown("- `core/audio_analyzer.py` — Whisper + Librosa")
    st.markdown("- `core/editing_engine.py` — Ollama cut decisions")
    st.markdown("- `core/executor.py` — FFmpeg render (slicing, captions, concat)")
    st.markdown("- `core/feedback.py` — learned preference rules")
    st.markdown("- `core/job_queue.py` — batch render queue")
    st.markdown("- `core/youtube_publisher.py` — chapters + guarded publish")
    st.markdown("- `models/prompt_templates.py` — LLM prompts")
    st.markdown("- `config/*.yaml` — profiles & caption styles")
    st.divider()
    st.markdown("**Script-guided editing** — story beats aligned to raw clips (Rules A/B/C)")
    st.markdown("**Next up:** better semantic alignment (embeddings) & beat-aware render")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_script, tab_analysis, tab_manifest, tab_captions, tab_render, tab_batch = st.tabs(
    ["🖊️ Script Generator", "📹 Raw Video & Analysis", "✂️ AI Cut Manifest & Timeline", "💬 Captions & Style Preview", "🎞️ Render & Export", "📦 Batch & Feedback"]
)

with tab_script:
    render_script_tab()
with tab_analysis:
    render_analysis_tab()
with tab_manifest:
    render_manifest_tab()
with tab_captions:
    render_captions_tab()
with tab_render:
    render_render_tab()
with tab_batch:
    render_batch_tab()
