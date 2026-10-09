"""End to end on a new recording: `bhashameet run meeting.wav --lang hi`.

    audio -> 16 kHz mono WAV -> diarization (pyannote) -> ASR on speaker turns (IndicConformer)
          -> English, meeting context (Indic-Translate ctx8) -> meeting intelligence + guard (LLM)
          -> <out>/<id>.json (bilingual, speaker-attributed) and <out>/<id>-minutes.md

Every stage writes to the same RunStore and config hashes as the dev-set system pipeline, so a
finished upload opens in the web UI like any other meeting, and a re-run skips finished stages.
Models are loaded one at a time and freed before the next (the LLM needs 2 x 48 GB GPUs).
"""

from __future__ import annotations

import gc
import json
import re
import subprocess
import time
from pathlib import Path

import soundfile as sf

from bhashameet.config import Config, load_config
from bhashameet.meeting_view import GUARD_LLM
from bhashameet.store import RunStore

DIARIZER, ASR, TRANSLATOR = (
    "pyannote-community-1",
    "indic-conformer-600m-rnnt",
    "indic-translate-ctx8",
)
UPLOADS = "uploads"  # under data_root: audio/<id>.wav and manifest.jsonl


def upload_id(audio: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", audio.stem.lower()).strip("_")[:40] or "meeting"
    return f"upload_{slug}"


def uploads_manifest(data_root: Path) -> Path:
    return data_root / UPLOADS / "manifest.jsonl"


def read_uploads(data_root: Path) -> list[dict]:
    path = uploads_manifest(data_root)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def register(audio: Path, lang: str, data_root: Path, sample_id: str | None = None) -> dict:
    """Convert to 16 kHz mono WAV under data_root/uploads and add (or replace) its manifest row."""
    sid = sample_id or upload_id(audio)
    rel = Path(UPLOADS) / "audio" / f"{sid}.wav"
    wav = data_root / rel
    wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = wav.with_suffix(".tmp.wav")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio), "-ac", "1", "-ar", "16000"]
    subprocess.run([*cmd, "-c:a", "pcm_s16le", str(tmp)], check=True)
    tmp.replace(wav)
    row = {
        "sample_id": sid,
        "recording_id": sid,
        "lang": lang,
        "condition": "upload",
        "duration_s": round(sf.info(wav).duration, 2),
        "num_speakers": None,  # unknown; the diarizer estimates it
        "audio": str(rel),
        "source": audio.name,
    }
    rows = [r for r in read_uploads(data_root) if r["sample_id"] != sid] + [row]
    path = uploads_manifest(data_root)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
    return row


def pipeline_config(llm: str, config: Path | None = None, extra: list[str] | None = None) -> Config:
    """Full system config; its upstream() hashes match the dev runs and the web UI."""
    overrides = [
        f"models.diarization={DIARIZER}",
        f"models.asr={ASR}",
        f"models.translation={TRANSLATOR}",
        f"models.llm={llm}",
        *(extra or []),
    ]
    return load_config(config, overrides) if config else load_config(overrides=overrides)


def _free() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_meeting(
    audio: Path,
    lang: str,
    llm: str,
    out_dir: Path | None = None,
    device: str = "cuda:0",
    sample_id: str | None = None,
    config: Path | None = None,
    extra: list[str] | None = None,
    force: bool = False,
    log=print,
) -> dict:
    """Run every stage on one recording and write the bilingual transcript and minutes."""
    from bhashameet.asr.models import load_asr
    from bhashameet.asr.runner import diarized_spans, transcribe_spans
    from bhashameet.diarization.pyannote_diar import PyannoteDiarizer, diarize_clips
    from bhashameet.meeting_intelligence.guard_llm import guard_meetings
    from bhashameet.meeting_intelligence.llm import LocalLLM
    from bhashameet.meeting_intelligence.runner import extract_meetings
    from bhashameet.schemas import TranscriptDoc, TranslationDoc
    from bhashameet.translation.models import load_translator
    from bhashameet.translation.runner import translate_clips

    cfg = pipeline_config(llm, config, extra)
    root, runs = cfg.paths.data_root, cfg.paths.runs_dir
    t_all = time.perf_counter()
    row = register(audio, lang, root, sample_id)
    sid, rows = row["sample_id"], [row]
    log(f"[run] {sid}: {row['duration_s'] / 60:.1f} min of {lang} audio")
    diar = RunStore(runs, cfg.upstream("asr", "translation", "llm").hash())
    asr_store = RunStore(runs, cfg.upstream("translation", "llm").hash())
    mt_store = RunStore(runs, cfg.upstream("llm").hash())
    llm_store = RunStore(runs, cfg.hash())
    guard_store = RunStore(runs, pipeline_config(GUARD_LLM, config, extra).hash())
    timing: dict[str, float] = {}

    def stage(name: str, fn) -> None:
        t0 = time.perf_counter()
        log(f"[run] {name} ...")
        fn()
        _free()
        timing[name] = round(time.perf_counter() - t0, 1)
        log(f"[run] {name} done in {timing[name]:.0f} s")

    stage(
        "diarization",
        lambda: diarize_clips(PyannoteDiarizer(DIARIZER, device), rows, root, diar, force=force),
    )
    stage(
        "asr",
        lambda: transcribe_spans(
            load_asr(ASR, device),
            rows,
            root,
            asr_store,
            lambda s: diarized_spans(diar, s),
            force=force,
        ),
    )

    def utterances_for(s):
        return asr_store.read(s, TranscriptDoc).utterances

    def english_for(s):
        return {t.utt_id: t.text for t in mt_store.read(s, TranslationDoc).translations}

    stage(
        "translation",
        lambda: translate_clips(
            load_translator(TRANSLATOR, device),
            rows,
            utterances_for,
            lambda u: u.text,
            mt_store,
            force=force,
        ),
    )

    def llm_stages() -> None:
        model = LocalLLM(llm)
        extract_meetings(model, rows, utterances_for, english_for, llm_store, force=force)
        guard_meetings(model, rows, utterances_for, english_for, guard_store, force=force)

    stage("intelligence + guard", llm_stages)
    timing["total"] = round(time.perf_counter() - t_all, 1)
    return export(sid, out_dir or root / UPLOADS / "out", timing, log)


def export(sid: str, out_dir: Path, timing: dict | None = None, log=print) -> dict:
    """Write <id>.json (transcript + intel + warnings) and <id>-minutes.md from stored runs."""
    import pandas as pd

    from bhashameet.meeting_view import (
        PIPELINES,
        build_minutes,
        load_intel,
        load_meeting,
        load_warnings,
    )

    cfg = load_config()
    manifest = pd.DataFrame(read_uploads(cfg.paths.data_root))
    view = load_meeting(sid, next(iter(PIPELINES)), TRANSLATOR, manifest)
    intel, warnings = load_intel(view), load_warnings(view)
    u = view.utterances
    doc = {
        "id": sid,
        "meta": next(r for r in read_uploads(cfg.paths.data_root) if r["sample_id"] == sid),
        "pipeline": {"diarization": DIARIZER, "asr": ASR, "translation": TRANSLATOR},
        "timing_s": timing or {},
        "utterances": [
            {
                "id": r.utt_id,
                "speaker": r.speaker,
                "start": round(r.start, 2),
                "end": round(r.end, 2),
                "original": r.original,
                "english": r.english,
            }
            for r in u.itertuples()
        ],
        "intel": intel,
        "warnings": warnings,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    j, md = out_dir / f"{sid}.json", out_dir / f"{sid}-minutes.md"
    j.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    md.write_text(build_minutes(view, intel, warnings), encoding="utf-8")
    log(f"[run] {len(u)} turns, {view.turns.speaker.nunique()} speakers -> {j}")
    log(f"[run] minutes -> {md}")
    return {"id": sid, "json": str(j), "minutes": str(md), "timing_s": timing or {}}
