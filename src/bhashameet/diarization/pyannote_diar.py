"""Speaker diarization with pyannote pipelines, stored as DiarizationDocs."""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf

from bhashameet.schemas import DiarizationDoc, SpeakerTurn
from bhashameet.store import RunStore

# name -> (HF repo, pinned revision, options)
DIAR_MODELS: dict[str, tuple[str, str, dict]] = {
    "pyannote-community-1": (
        "pyannote/speaker-diarization-community-1",
        "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
        {"oracle_num_speakers": False},
    ),
    "pyannote-community-1-oracle-k": (
        "pyannote/speaker-diarization-community-1",
        "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
        {"oracle_num_speakers": True},  # upper bound: gold speaker count is given
    ),
}


class PyannoteDiarizer:
    def __init__(self, name: str, device: str):
        import torch
        from pyannote.audio import Pipeline

        repo, self.revision, self.options = DIAR_MODELS[name]
        self.pipeline = Pipeline.from_pretrained(repo, revision=self.revision)
        self.pipeline.to(torch.device(device))
        self.name = name

    def __call__(self, wav, sr: int, num_speakers: int | None) -> list[SpeakerTurn]:
        import torch

        audio = {"waveform": torch.from_numpy(wav).unsqueeze(0), "sample_rate": sr}
        kwargs = {"num_speakers": num_speakers} if self.options["oracle_num_speakers"] else {}
        out = self.pipeline(audio, **kwargs)
        annotation = getattr(out, "speaker_diarization", out)  # pyannote 4 wraps the output
        return [
            SpeakerTurn(speaker=str(label), start=seg.start, end=seg.end)
            for seg, _, label in annotation.itertracks(yield_label=True)
        ]


def diarize_clips(
    diarizer: PyannoteDiarizer,
    rows: list[dict],
    data_root: Path,
    store: RunStore,
    force: bool = False,
) -> dict:
    audio_s = proc_s = 0.0
    done = skipped = 0
    for row in rows:
        sid = row["sample_id"]
        if store.exists(sid, DiarizationDoc.stage) and not force:
            skipped += 1
            continue
        wav, sr = sf.read(data_root / row["audio"], dtype="float32")
        t0 = time.perf_counter()
        turns = diarizer(wav, sr, row["num_speakers"])
        proc_s += time.perf_counter() - t0
        audio_s += len(wav) / sr
        store.write(DiarizationDoc(meeting_id=sid, config_hash=store.config_hash, turns=turns))
        done += 1
    return {
        "model": diarizer.name,
        "revision": diarizer.revision,
        "clips_done": done,
        "clips_cached": skipped,
        "audio_s": round(audio_s, 1),
        "proc_s": round(proc_s, 1),
        "rtf": round(proc_s / audio_s, 4) if audio_s else None,
    }
