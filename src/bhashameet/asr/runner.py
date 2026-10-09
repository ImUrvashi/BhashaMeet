"""Run ASR on oracle (gold) segments or on diarization turns and store TranscriptDocs."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import soundfile as sf

from bhashameet.asr.models import SAMPLE_RATE, ASRModel
from bhashameet.schemas import DiarizationDoc, TranscriptDoc, Utterance
from bhashameet.store import RunStore

Span = tuple[str, str, float, float]  # (utt_id, speaker, start, end)

MAX_CHUNK_S = 30.0  # longer diarization turns are split into equal chunks of at most this
# Oracle (gold) segments are transcribed whole unless longer than this; then they are split into
# equal chunks of at most MAX_INPUT_CHUNK_S and the texts joined. IndicConformer fails beyond
# ~2 min (test clip hindi_038 has a 909 s reference segment); the longest dev segment is 86.5 s,
# so dev results are unaffected.
MAX_INPUT_S, MAX_INPUT_CHUNK_S = 120.0, 60.0


def gold_spans(gold: RunStore, sample_id: str) -> list[Span]:
    """Oracle segmentation: gold utterances with gold speakers and utt_ids."""
    utterances = gold.read(sample_id, TranscriptDoc).utterances
    return [(u.utt_id, u.speaker, u.start, u.end) for u in utterances]


def diarized_spans(diar: RunStore, sample_id: str, max_chunk_s: float = MAX_CHUNK_S) -> list[Span]:
    """System segmentation: diarization turns, long turns split into equal chunks."""
    spans = []
    for t in diar.read(sample_id, DiarizationDoc).turns:
        n = max(1, math.ceil((t.end - t.start) / max_chunk_s))
        step = (t.end - t.start) / n
        for k in range(n):
            a = t.start + k * step
            spans.append((f"{sample_id}_sys{len(spans):05d}", t.speaker, a, a + step))
    return spans


def transcribe_spans(
    asr: ASRModel,
    rows: list[dict],
    data_root: Path,
    store: RunStore,
    spans_for: Callable[[str], list[Span]],
    force: bool = False,
) -> dict:
    """Transcribe every span of each clip into a TranscriptDoc. Returns timing for RTF."""
    audio_s = proc_s = 0.0
    done = skipped = 0
    for row in rows:
        sid = row["sample_id"]
        if store.exists(sid, TranscriptDoc.stage) and not force:
            skipped += 1
            continue
        wav, sr = sf.read(data_root / row["audio"], dtype="float32")
        assert sr == SAMPLE_RATE and wav.ndim == 1, (sid, sr, wav.shape)
        spans = spans_for(sid)
        segments = [wav[int(a * sr) : int(b * sr)] for _, _, a, b in spans]
        pieces, owner = [], []  # model inputs and the segment each belongs to
        for i, seg in enumerate(segments):
            if not len(seg):
                continue
            n = (
                max(1, math.ceil(len(seg) / sr / MAX_INPUT_CHUNK_S))
                if len(seg) > MAX_INPUT_S * sr
                else 1
            )
            step = math.ceil(len(seg) / n)
            pieces += [seg[k * step : (k + 1) * step] for k in range(n)]
            owner += [i] * n
        t0 = time.perf_counter()
        texts = asr.transcribe(pieces, row["lang"]) if pieces else []
        proc_s += time.perf_counter() - t0
        audio_s += sum(len(s) for s in segments) / sr
        hyp_text = dict.fromkeys(range(len(segments)), "")
        for i, text in zip(owner, texts, strict=True):
            hyp_text[i] = f"{hyp_text[i]} {text}".strip()
        utterances = [
            Utterance(utt_id=uid, speaker=spk, start=a, end=b, lang=row["lang"], text=hyp_text[i])
            for i, (uid, spk, a, b) in enumerate(spans)
        ]
        doc = TranscriptDoc(meeting_id=sid, config_hash=store.config_hash, utterances=utterances)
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
