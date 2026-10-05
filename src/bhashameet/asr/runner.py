"""Run ASR on gold (oracle) segments and store TranscriptDocs with the gold utt_ids."""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf

from bhashameet.asr.models import SAMPLE_RATE, ASRModel
from bhashameet.data.diarbench import REFERENCE_ID
from bhashameet.schemas import TranscriptDoc, Utterance
from bhashameet.store import RunStore


def transcribe_oracle_segments(
    asr: ASRModel,
    rows: list[dict],
    data_root: Path,
    store: RunStore,
    force: bool = False,
) -> dict:
    """Transcribe every gold segment of each clip. Returns timing for RTF."""
    gold = RunStore(data_root / "references", REFERENCE_ID)
    audio_s = proc_s = 0.0
    done = skipped = 0
    for row in rows:
        sid = row["sample_id"]
        if store.exists(sid, TranscriptDoc.stage) and not force:
            skipped += 1
            continue
        wav, sr = sf.read(data_root / row["audio"], dtype="float32")
        assert sr == SAMPLE_RATE and wav.ndim == 1, (sid, sr, wav.shape)
        ref = gold.read(sid, TranscriptDoc)
        segments = [wav[int(u.start * sr) : int(u.end * sr)] for u in ref.utterances]
        nonempty = [i for i, s in enumerate(segments) if len(s) > 0]
        t0 = time.perf_counter()
        texts = asr.transcribe([segments[i] for i in nonempty], row["lang"]) if nonempty else []
        proc_s += time.perf_counter() - t0
        audio_s += sum(len(s) for s in segments) / sr
        hyp_text = dict.fromkeys(range(len(segments)), "") | dict(zip(nonempty, texts, strict=True))
        doc = TranscriptDoc(
            meeting_id=sid,
            config_hash=store.config_hash,
            utterances=[
                Utterance(
                    utt_id=u.utt_id,
                    speaker=u.speaker,
                    start=u.start,
                    end=u.end,
                    lang=row["lang"],
                    text=hyp_text[i],
                )
                for i, u in enumerate(ref.utterances)
            ],
        )
        store.write(doc)
        done += 1
    rtf = proc_s / audio_s if audio_s else float("nan")
    return {
        "model": asr.name,
        "clips_done": done,
        "clips_cached": skipped,
        "audio_s": round(audio_s, 1),
        "proc_s": round(proc_s, 1),
        "rtf": round(rtf, 4),
    }


def load_hypotheses(store: RunStore, sample_ids: list[str]) -> dict[str, str]:
    hyps = {}
    for sid in sample_ids:
        for u in store.read(sid, TranscriptDoc).utterances:
            hyps[u.utt_id] = u.text
    return hyps
