"""BhashaMeet meeting viewer (demo UI, read-only).

    BHASHAMEET_DATA=/path/to/data uv run streamlit run frontend/app.py

Shows one meeting from the stored pipeline outputs: a synced audio player with a speaker
timeline, and a transcript (speaker, language, original, English) that follows playback.
Needs `server.enableStaticServing` (set in .streamlit/config.toml) for the audio files.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from bhashameet.data.split import load_split
from bhashameet.meeting_view import (
    LANG_NAMES,
    PIPELINES,
    TRANSLATORS,
    clip_metrics,
    ensure_mp3,
    load_manifest,
    load_meeting,
    player_payload,
    render_player,
)

st.set_page_config(page_title="BhashaMeet", page_icon="🗣️", layout="wide")
CONDITIONS = {"nf": "near-field meeting", "ff": "far-field", "itw": "in the wild"}


@st.cache_data
def manifest():
    m = load_manifest()
    dev = set(load_split(Path("data/manifests/diarbench_split.json"))["dev"])
    return m[m.sample_id.isin(dev)].sort_values("sample_id")


@st.cache_data
def meeting(sample_id: str, pipeline: str, translator: str):
    return load_meeting(sample_id, pipeline, translator, manifest())


def fmt_time(s: float) -> str:
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


# ---- sidebar: choose meeting and pipeline -------------------------------------------------
m = manifest()
with st.sidebar:
    st.title("BhashaMeet")
    st.caption("Speaker-aware multilingual meeting intelligence for Indian languages")
    lang = st.radio("Language", ["hi", "kn"], format_func=LANG_NAMES.get, horizontal=True)
    choices = m[m.lang == lang]
    sample_id = st.selectbox(
        "Meeting (dev split)",
        choices.sample_id,
        format_func=lambda s: (
            f"{s} · {CONDITIONS[choices.set_index('sample_id').condition[s]]} · "
            f"{choices.set_index('sample_id').duration_s[s] / 60:.0f} min"
        ),
    )
    pipeline = st.radio("Transcript", list(PIPELINES))
    translator = TRANSLATORS[st.radio("Translation", list(TRANSLATORS))]

view = meeting(sample_id, pipeline, translator)
u = view.utterances

# ---- header and metrics -------------------------------------------------------------------
STATIC = Path(__file__).parent / "static"
st.markdown(
    """<style>
    .block-container {padding-top: 1.6rem; max-width: 1200px;}
    [data-testid="stMetric"] {background: var(--secondary-background-color); border-radius: 12px;
        padding: 10px 14px;}
    [data-testid="stMetricLabel"] p {font-size: 0.8rem; opacity: .75;}
    h2 {margin-bottom: .2rem !important;}
    </style>""",
    unsafe_allow_html=True,
)
st.subheader(f"{LANG_NAMES[view.meta['lang']]} meeting · {CONDITIONS[view.meta['condition']]}")
st.caption(
    f"{sample_id} · transcript: {pipeline.split(':')[0].lower()} · translation: "
    f"{[k for k, v in TRANSLATORS.items() if v == translator][0]}"
)
cols = st.columns(5)
cols[0].metric("Duration", fmt_time(view.meta["duration_s"]))
cols[1].metric(
    "Speakers",
    f"{view.turns.speaker.nunique()} / {view.meta['num_speakers']}",
    help="Detected by the pipeline / actual (gold)",
)
cols[2].metric("Turns", len(u))
scores = clip_metrics(sample_id)
cols[3].metric(
    "DER",
    f"{100 * scores['DER']:.1f}%" if "DER" in scores else "–",
    help="Diarization error rate of the system pipeline on this meeting (lower is better)",
)
cols[4].metric(
    "cpWER",
    f"{100 * scores['cpWER']:.1f}%" if "cpWER" in scores else "–",
    help="Speaker-attributed word error rate of the system pipeline (lower is better)",
)
if not u.english.str.len().any():
    st.info("No stored translation for this transcript/translator combination yet.")

# ---- synced player + transcript ---------------------------------------------------------------
with st.spinner("Preparing audio…"):
    ensure_mp3(view.audio, STATIC / "audio")
payload = player_payload(view, f"/app/static/audio/{view.audio.stem}.mp3")
theme = getattr(st.context.theme, "type", None) or "light"  # follow Streamlit, not the OS
html = render_player(payload, Path(__file__).with_name("player.html"), theme)
components.html(html, height=860)
st.caption(
    "Click a turn or the timeline to jump · Space play/pause · ←/→ ±5 s · "
    "scrolling pauses auto-follow. Highlighting is per turn (no word timestamps yet)."
)
