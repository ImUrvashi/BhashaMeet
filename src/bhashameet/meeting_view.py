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
    names = _speaker_names(pd.concat([turns.sort_values("start").speaker, df.speaker]))
    df["speaker"] = df.speaker.map(names)
    turns["speaker"] = turns.speaker.map(names)
    return MeetingView(sample_id, row, df, turns, cfg.paths.data_root / row["audio"])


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
