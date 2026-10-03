"""Indic DiarBench (Sarvam AI + AI4Bharat, CC BY 4.0) -> BhashaMeet gold references.

Each clip becomes:
  <data_root>/datasets/indic-diarbench/audio/<sample_id>.wav     (written as-is, 16 kHz mono)
  <data_root>/references/<REFERENCE_ID>/<sample_id>/diarization.json  (gold speaker turns)
  <data_root>/references/<REFERENCE_ID>/<sample_id>/asr.json          (gold utterances)
plus one manifest row (metadata only, no audio).

Transcripts keep the raw annotation. English words and numbers are written in native
script followed by a Roman/digit gloss, e.g. "एग्ज़ैक्टली(exactly)", "दो-हजार(2000)",
and events are tagged as "[Laughter]" or "<noise>". `to_native` and `to_normalized`
derive the benchmark's two reference formats from the raw text.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from bhashameet.schemas import DiarizationDoc, SpeakerTurn, TranscriptDoc, Utterance
from bhashameet.store import RunStore

REPO_ID = "sarvamai/indic-diarbench"
REVISION = "92877bad8aab6e598167d91c6ee02aa8ca6ede09"  # pinned for reproducibility
REFERENCE_ID = f"diarbench-{REVISION[:7]}"
LANGUAGES = {
    "hi": "Hindi",
    "kn": "Kannada",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ml": "Malayalam",
    "or": "Odia",
}
CONDITIONS = {"Near field": "nf", "Far field": "ff", "In the wild": "itw"}

_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>")
_GLOSSED = re.compile(r"(\S+?)\s*\(([^()]+)\)")  # native(gloss) or native (gloss): 56% have a space
_GLOSS = re.compile(r"\(([^()]+)\)")
_LATIN = re.compile(r"[A-Za-z]")
_SPACES = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def strip_tags(text: str) -> str:
    """Remove event tags like [Laughter] and <noise>."""
    return _clean(_TAG.sub(" ", text))


def to_native(text: str) -> str:
    """All-Indic-script reference: drop the (gloss) after each word."""
    return _clean(_GLOSS.sub("", strip_tags(text)))


def to_normalized(text: str) -> str:
    """Normalized reference: replace glossed words by their Roman/digit gloss."""
    return _clean(_GLOSSED.sub(r"\2", strip_tags(text)))


def utterance_lang(text: str, lang: str) -> str:
    """'<lang>-en' if any gloss contains Latin letters (code-mixed), else '<lang>'."""
    glosses = _GLOSS.findall(text)
    return f"{lang}-en" if any(_LATIN.search(g) for g in glosses) else lang


def download(lang: str, data_root: Path) -> Path:
    name = LANGUAGES[lang]
    return Path(
        hf_hub_download(
            REPO_ID,
            f"{name}/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=REVISION,
            local_dir=data_root / "datasets" / "indic-diarbench",
        )
    )


def convert_row(row: dict, lang: str) -> tuple[DiarizationDoc, TranscriptDoc, int]:
    """Gold docs for one clip, plus the number of dropped (end < start) segments."""
    segments = sorted(row["annotated_transcript"], key=lambda s: (s["start_time"], s["end_time"]))
    valid = [s for s in segments if s["end_time"] >= s["start_time"]]
    sid = row["sample_id"]
    utterances = [
        Utterance(
            utt_id=f"{sid}_{i:04d}",
            speaker=s["speaker_id"],
            start=s["start_time"],
            end=s["end_time"],
            lang=utterance_lang(s["transcript"], lang),
            text=s["transcript"],
        )
        for i, s in enumerate(valid)
    ]
    turns = [
        SpeakerTurn(speaker=u.speaker, start=u.start, end=u.end)
        for u in utterances
        if u.end > u.start
    ]
    diar = DiarizationDoc(meeting_id=sid, config_hash=REFERENCE_ID, turns=turns)
    asr = TranscriptDoc(meeting_id=sid, config_hash=REFERENCE_ID, utterances=utterances)
    return diar, asr, len(segments) - len(valid)


def _overlap_ratio(turns: list[SpeakerTurn]) -> float:
    """Fraction of speech time where two or more speakers talk at once."""
    events = sorted([(t.start, 1) for t in turns] + [(t.end, -1) for t in turns])
    speech = overlap = 0.0
    active, prev = 0, 0.0
    for time, delta in events:
        if active >= 1:
            speech += time - prev
        if active >= 2:
            overlap += time - prev
        active += delta
        prev = time
    return overlap / speech if speech else 0.0


def prepare(lang: str, data_root: Path) -> list[dict]:
    """Download one language, write audio + gold references, return manifest rows."""
    parquet = download(lang, data_root)
    audio_dir = data_root / "datasets" / "indic-diarbench" / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    store = RunStore(data_root / "references", REFERENCE_ID)
    rows = []
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            diar, asr, dropped = convert_row(row, lang)
            wav = audio_dir / f"{row['sample_id']}.wav"
            if not wav.exists():
                wav.write_bytes(row["audio"]["bytes"])
            store.write(diar)
            store.write(asr)
            n_mixed = sum(u.lang.endswith("-en") for u in asr.utterances)
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "recording_id": row["recording_id"],
                    "lang": lang,
                    "condition": CONDITIONS[row["dataset_type"]],
                    "duration_s": round(row["duration_seconds"], 3),
                    "num_speakers": row["num_speakers"],
                    "num_segments": len(asr.utterances),
                    "dropped_segments": dropped,
                    "codemixed_utt_frac": round(n_mixed / max(len(asr.utterances), 1), 3),
                    "overlap_ratio": round(_overlap_ratio(diar.turns), 3),
                    "audio": f"datasets/indic-diarbench/audio/{row['sample_id']}.wav",
                    "reference": f"references/{REFERENCE_ID}/{row['sample_id']}",
                }
            )
    return rows


def write_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in sorted(rows, key=lambda r: r["sample_id"]):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_references(
    data_root: Path, rows: list[dict]
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Gold references for scoring: (utt_id -> {format: text}, utt_id -> metadata)."""
    store = RunStore(data_root / "references", REFERENCE_ID)
    refs, meta = {}, {}
    for row in rows:
        doc = store.read(row["sample_id"], TranscriptDoc)
        for u in doc.utterances:
            refs[u.utt_id] = {"native": to_native(u.text), "normalized": to_normalized(u.text)}
            meta[u.utt_id] = {
                "lang": u.lang,  # per utterance: "hi" or "hi-en" (code-mix group)
                "clip_lang": row["lang"],
                "condition": row["condition"],
                "sample_id": row["sample_id"],
                "recording_id": row["recording_id"],
            }
    return refs, meta
