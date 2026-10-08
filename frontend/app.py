"""BhashaMeet meeting viewer (demo UI, read-only).

    BHASHAMEET_DATA=/path/to/data uv run streamlit run frontend/app.py

Shows one meeting from the stored pipeline outputs: audio, who spoke when, and a transcript
with speaker, language, original text and English translation.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import streamlit as st

from bhashameet.data.split import load_split
from bhashameet.meeting_view import (
    LANG_NAMES,
    PIPELINES,
    TRANSLATORS,
    clip_metrics,
    load_manifest,
    load_meeting,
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
    show_original = st.toggle("Show original text", value=True)

view = meeting(sample_id, pipeline, translator)
u = view.utterances

# ---- header and metrics -------------------------------------------------------------------
st.header(f"{sample_id} — {LANG_NAMES[view.meta['lang']]}, {CONDITIONS[view.meta['condition']]}")
cols = st.columns(5)
cols[0].metric("Duration", fmt_time(view.meta["duration_s"]))
cols[1].metric("Speakers (gold)", view.meta["num_speakers"])
cols[2].metric("Speakers found", view.turns.speaker.nunique())
scores = clip_metrics(sample_id)
cols[3].metric(
    "DER",
    f"{100 * scores['DER']:.1f}%" if "DER" in scores else "–",
    help="Diarization error rate of the system pipeline on this meeting",
)
cols[4].metric(
    "cpWER",
    f"{100 * scores['cpWER']:.1f}%" if "cpWER" in scores else "–",
    help="Speaker-attributed word error rate of the system pipeline",
)

st.audio(str(view.audio))

# ---- who spoke when ------------------------------------------------------------------------
st.subheader("Who spoke when")
timeline = (
    alt.Chart(view.turns)
    .mark_bar(height=14)
    .encode(
        x=alt.X("start:Q", title="time (s)"),
        x2="end:Q",
        y=alt.Y("speaker:N", title=None, sort=sorted(view.turns.speaker.unique())),
        color=alt.Color("speaker:N", legend=None),
        tooltip=[
            "speaker",
            alt.Tooltip("start:Q", format=".1f"),
            alt.Tooltip("end:Q", format=".1f"),
        ],
    )
    .properties(height=40 + 22 * view.turns.speaker.nunique())
)
st.altair_chart(timeline, width="stretch")

# ---- transcript ------------------------------------------------------------------------------
st.subheader("Transcript")
if not u.english.str.len().any():
    st.info("No stored translation for this pipeline/translator combination yet.")
speakers = sorted(u.speaker.unique(), key=lambda s: int(s[1:]))
picked = st.multiselect("Speakers", speakers, default=speakers)
query = st.text_input("Search (original or English)")
shown = u[u.speaker.isin(picked)]
if query:
    q = query.lower()
    shown = shown[
        shown.original.str.lower().str.contains(q, regex=False)
        | shown.english.str.lower().str.contains(q, regex=False)
    ]
st.caption(f"{len(shown)} of {len(u)} turns")
for r in shown.head(400).itertuples():
    with st.container(border=True):
        st.markdown(f"**{r.speaker}** · {LANG_NAMES.get(r.lang, r.lang)} · `{fmt_time(r.start)}`")
        if show_original:
            st.markdown(r.original)
        if r.english:
            st.markdown(f"**EN:** {r.english}")
if len(shown) > 400:
    st.caption("Showing the first 400 turns; narrow with speakers or search.")
