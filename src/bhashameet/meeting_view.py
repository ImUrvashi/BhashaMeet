"""Read-only view of one meeting across stored stages, for the demo web UI (bhashameet.web).

Joins transcript (speaker, time, language, original text) and translation by utt_id. Works on
gold transcripts (oracle) or a system pipeline run. Loads no models: only stored JSON is read.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bhashameet.config import Config, load_config
from bhashameet.data.diarbench import REFERENCE_ID, to_native
from bhashameet.schemas import DiarizationDoc, TranscriptDoc, TranslationDoc
from bhashameet.store import RunStore

PIPELINES = {  # label -> (diarization, asr); None = gold (oracle) stage
    "System: pyannote + IndicConformer": ("pyannote-community-1", "indic-conformer-600m-rnnt"),
    "Gold transcript (oracle)": (None, None),
}
TRANSLATORS = {
    "Indic-Translate, meeting context": "indic-translate-ctx8",
    "Indic-Translate, per utterance": "indic-translate",
    "IndicTrans2-1B": "indictrans2-1b",
}
LANG_NAMES = {"hi": "Hindi", "kn": "Kannada", "hi-en": "Hindi-English", "kn-en": "Kannada-English"}


@dataclass
class MeetingView:
    sample_id: str
    meta: dict
    utterances: pd.DataFrame  # speaker, start, end, lang, original, english, utt_id
    turns: pd.DataFrame  # speaker, start, end (diarization, for the timeline)
    audio: Path
    speaker_names: dict[str, str]  # stored speaker id -> display label S1, S2, ...
    pipeline: str = ""


def _config(pipeline: str, translator: str | None) -> Config:
    diar, asr = PIPELINES[pipeline]
    overrides = [f"models.translation={translator}"] if translator else []
    if asr:
        overrides = [f"models.diarization={diar}", f"models.asr={asr}", *overrides]
    return load_config(overrides=overrides)


def _speaker_names(speakers: pd.Series) -> dict[str, str]:
    """Relabel raw speaker ids as S1, S2, ... by first appearance."""
    names: dict[str, str] = {}
    for s in speakers:
        names.setdefault(s, f"S{len(names) + 1}")
    return names


def load_manifest(path: Path = Path("data/manifests/diarbench.jsonl")) -> pd.DataFrame:
    with path.open(encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f])


def load_meeting(sample_id: str, pipeline: str, translator: str, manifest: pd.DataFrame):
    cfg = _config(pipeline, translator)
    row = manifest.set_index("sample_id").loc[sample_id].to_dict()
    gold = RunStore(cfg.paths.data_root / "references", REFERENCE_ID)
    if PIPELINES[pipeline][1]:
        transcript = RunStore(cfg.paths.runs_dir, cfg.upstream("translation").hash())
        diar = RunStore(cfg.paths.runs_dir, cfg.upstream("asr", "translation").hash())
        text_of = lambda u: u.text  # noqa: E731
    else:
        transcript, diar = gold, gold
        text_of = lambda u: to_native(u.text)  # noqa: E731
    utts = transcript.read(sample_id, TranscriptDoc).utterances
    df = pd.DataFrame(
        [
            {
                "utt_id": u.utt_id,
                "speaker": u.speaker,
                "start": u.start,
                "end": u.end,
                "lang": u.lang,
                "original": text_of(u).strip(),
            }
            for u in utts
        ]
    )
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    if store.exists(sample_id, TranslationDoc.stage):
        en = {t.utt_id: t.text for t in store.read(sample_id, TranslationDoc).translations}
    else:
        en = {}
    df["english"] = df.utt_id.map(en).fillna("")
    df = df[df.original != ""].sort_values(["start", "end"]).reset_index(drop=True)
    turns = pd.DataFrame(
        [
            {"speaker": t.speaker, "start": t.start, "end": t.end}
            for t in diar.read(sample_id, DiarizationDoc).turns
        ]
    )
    # Same rule as the LLM prompt (first appearance among transcript turns), so speaker labels
    # written inside extracted items ("S2 will ...") match the labels shown in the UI.
    names = _speaker_names(pd.concat([df.speaker, turns.sort_values("start").speaker]))
    df["speaker"] = df.speaker.map(names)
    turns["speaker"] = turns.speaker.map(names)
    audio = cfg.paths.data_root / row["audio"]
    return MeetingView(sample_id, row, df, turns, audio, names, pipeline)


def clip_metrics(sample_id: str, results: Path = Path("results")) -> dict:
    """Per-clip scores already computed by the score-* commands (system pipeline)."""
    out = {}
    for f in results.glob("diarization/pyannote-community-1_*_dev.json"):
        for c in json.loads(f.read_text())["clips"]:
            if c["sample_id"] == sample_id:
                tot = c["collar0_total"]
                out["DER"] = (c["collar0_miss"] + c["collar0_fa"] + c["collar0_conf"]) / tot
    for f in results.glob("speaker_asr/pyannote-community-1+*_dev.json"):
        for c in json.loads(f.read_text())["clips"]:
            if c["sample_id"] == sample_id and c["ref_format"] == "min":
                out["cpWER"] = c["cp_errors"] / c["ref_words"]
    return out


def ensure_mp3(wav: Path, out_dir: Path) -> Path:
    """Cached 64 kbps mono MP3 of a meeting (about 14 MB for 30 min vs 57 MB WAV)."""
    out = out_dir / f"{wav.stem}.mp3"
    if not out.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.mp3")
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav),
            "-ac",
            "1",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(tmp),
        ]
        subprocess.run(cmd, check=True)
        tmp.replace(out)
    return out


def player_payload(view: MeetingView, audio_url: str) -> dict:
    """Everything the synced player needs, as plain JSON."""
    u, t = view.utterances, view.turns
    speakers = sorted(set(t.speaker) | set(u.speaker), key=lambda s: int(s[1:]))
    talk = (t.end - t.start).groupby(t.speaker).sum()
    total = talk.sum() or 1.0
    return {
        "audio": audio_url,
        "duration": float(view.meta["duration_s"]),
        "speakers": speakers,
        "talk": {s: round(100 * talk.get(s, 0.0) / total) for s in speakers},
        "turns": [
            {"s": r.speaker, "a": round(r.start, 2), "b": round(r.end, 2)} for r in t.itertuples()
        ],
        "utts": [
            {
                "i": i,
                "s": r.speaker,
                "a": round(r.start, 2),
                "b": round(max(r.end, r.start + 0.3), 2),  # highlight window (>= 0.3 s, visible)
                "e": round(r.end, 2),  # true end, for display
                "id": r.utt_id,
                "lang": r.lang,
                "orig": r.original,
                "en": r.english,
            }
            for i, r in enumerate(u.itertuples())
        ],
    }


LATIN = re.compile(r"[a-z]")


def language_mix(sample_id: str, data_root: Path) -> dict:
    """English share from the human transcript (the ASR writes English in Indic script).

    english_words: share of words that are English (glossed words, after normalization)
    turns_with_english: share of turns containing at least one English word
    """
    from bhashameet.data.diarbench import to_normalized
    from bhashameet.evaluation.normalize import normalize

    gold = RunStore(data_root / "references", REFERENCE_ID)
    words = english = turns = mixed = 0
    for u in gold.read(sample_id, TranscriptDoc).utterances:
        toks = normalize(to_normalized(u.text), u.lang).split()
        n_en = sum(bool(LATIN.search(t)) for t in toks)
        words, english = words + len(toks), english + n_en
        turns, mixed = turns + bool(toks), mixed + (n_en > 0)
    return {
        "english_words": round(english / max(words, 1), 3),
        "turns_with_english": round(mixed / max(turns, 1), 3),
        "source": "human transcript",
    }


INTEL_TRANSLATOR = "indic-translate-ctx8"
# LLM variants to show, best first (the first one with stored output for a meeting is used).
INTEL_LLMS = ("qwen3.8-27b-v2", "qwen3.8-27b")
# The guard has its own prompt (guard.v1), so it is stored under the base model whatever intel
# variant is shown; the same loaded weights serve both.
GUARD_LLM = "qwen3.8-27b"


def _llm_store(view: MeetingView, llm: str) -> RunStore:
    diar, asr = PIPELINES[view.pipeline]
    overrides = [f"models.translation={INTEL_TRANSLATOR}", f"models.llm={llm}"]
    if asr:
        overrides += [f"models.diarization={diar}", f"models.asr={asr}"]
    cfg = load_config(overrides=overrides)
    return RunStore(cfg.paths.runs_dir, cfg.hash())


def load_intel(view: MeetingView) -> dict | None:
    """Stored meeting intelligence for this meeting's transcript source, with display speakers.

    Extraction was run on the meeting-context translation, whatever translator the UI shows.
    """
    from bhashameet.schemas import MeetingIntelDoc

    for llm in INTEL_LLMS:
        store = _llm_store(view, llm)
        if store.exists(view.sample_id, MeetingIntelDoc.stage):
            break
    else:
        return None
    doc = store.read(view.sample_id, MeetingIntelDoc)
    name = view.speaker_names.get

    def spk(s):
        return name(s, s) if s else None

    return {
        "model": llm,
        "summary": doc.summary,
        "decisions": [
            {
                "text": d.text,
                "ids": d.utt_ids,
                "for": [spk(s) for s in d.supporting_speakers],
                "against": [spk(s) for s in d.opposing_speakers],
            }
            for d in doc.decisions
        ],
        "actions": [
            {
                "owner": spk(a.owner),
                "text": a.action,
                "deadline": a.deadline,
                "strength": str(a.strength),
                "ids": a.utt_ids,
            }
            for a in doc.action_items
        ],
        "questions": [
            {"speaker": spk(q.speaker), "text": q.text, "ids": q.utt_ids} for q in doc.questions
        ],
        "disagreements": [
            {
                "topic": d.topic,
                "stances": {spk(s): v for s, v in d.stances.items()},
                "consensus": d.consensus,
                "ids": d.utt_ids,
            }
            for d in doc.disagreements
        ],
    }


def load_warnings(view: MeetingView) -> list[dict] | None:
    """Misinterpretation Guard warnings for this meeting (None if the guard has not run)."""
    from bhashameet.schemas import GuardDoc

    store = _llm_store(view, GUARD_LLM)
    if not store.exists(view.sample_id, GuardDoc.stage):
        return None
    doc = store.read(view.sample_id, GuardDoc)
    return [{"id": w.utt_id, "kind": w.kind, "message": w.message} for w in doc.warnings]


def _ts(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


SECTIONS = ("decisions", "actions", "questions", "disagreements")


def build_minutes(view: MeetingView, intel: dict | None, warnings: list[dict] | None) -> str:
    """Meeting minutes as Markdown: summary, decisions, action items, questions, disagreements,
    and translation warnings, each with the timestamps of the turns it comes from."""
    start = dict(zip(view.utterances.utt_id, view.utterances.start, strict=True))

    def at(ids: list[str]) -> str:
        times = [_ts(start[i]) for i in ids if i in start]
        return f" _(at {', '.join(times[:4])})_" if times else ""

    meta = view.meta
    lang = LANG_NAMES.get(meta["lang"], meta["lang"])
    source = "human transcript" if not PIPELINES[view.pipeline][1] else "automatic transcript"
    out = [
        f"# Meeting minutes — {view.sample_id}",
        "",
        f"- **Language:** {lang} · **Duration:** {_ts(meta['duration_s'])} · "
        f"**Speakers:** {view.turns.speaker.nunique()} · **Turns:** {len(view.utterances)}",
        f"- **Source:** {source}; extracted automatically"
        + (f" by {intel['model']}" if intel else "")
        + ". Not human-verified: check the cited timestamps.",
        "",
    ]
    if not intel:
        return "\n".join(
            out + ["_Meeting intelligence has not been extracted for this meeting._", ""]
        )

    def first(item: dict) -> float:
        return min((start[i] for i in item["ids"] if i in start), default=float("inf"))

    intel = {k: sorted(v, key=first) if k in SECTIONS else v for k, v in intel.items()}

    def section(title: str, lines: list[str], empty: str) -> None:
        out.extend([f"## {title}", ""] + (lines or [f"_{empty}_"]) + [""])

    section("Summary", [f"- {s}" for s in intel.get("summary", [])], "No summary available.")
    section(
        "Decisions",
        [
            f"- {d['text']}"
            + (f" (for: {', '.join(d['for'])})" if d["for"] else "")
            + (f" (against: {', '.join(d['against'])})" if d["against"] else "")
            + at(d["ids"])
            for d in intel["decisions"]
        ],
        "No decisions.",
    )
    section(
        "Action items",
        [
            f"- [ ] **{a['owner'] or 'Owner unclear'}:** {a['text']}"
            + (f" — due {a['deadline']}" if a["deadline"] else "")
            + f" · _{a['strength']}_"
            + at(a["ids"])
            for a in intel["actions"]
        ],
        "No action items.",
    )
    section(
        "Open questions",
        [f"- **{q['speaker']}:** {q['text']}{at(q['ids'])}" for q in intel["questions"]],
        "No questions.",
    )
    section(
        "Disagreements",
        [
            f"- {d['topic']} — "
            + ", ".join(f"{s}: {v}" for s, v in d["stances"].items())
            + ("; consensus reached" if d["consensus"] else "; no consensus")
            + at(d["ids"])
            for d in intel["disagreements"]
        ],
        "No disagreements.",
    )
    if warnings:
        warnings = sorted(warnings, key=lambda w: start.get(w["id"], float("inf")))
        section(
            "Translation warnings",
            [f"- **{w['kind']}**: {w['message']}{at([w['id']])}" for w in warnings],
            "",
        )
    return "\n".join(out)
