"""DER / JER for diarization, corpus-level with recording-bootstrap CIs (eval protocol L2).

pyannote's `collar` is the *total* forgiveness width around each reference boundary, so the
common "+-0.25 s" convention is collar=0.5. Primary setting: collar 0, overlap scored.
The scored region is the whole clip [0, duration]. Each speaker's segments are merged into
speaker activity first (as in NIST md-eval), so a speaker talking is counted once.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

from bhashameet.evaluation.stats import bootstrap_ratio_ci
from bhashameet.schemas import SpeakerTurn

COLLARS = {"collar0": 0.0, "collar0.25": 0.5}  # name -> pyannote collar (total width)


def to_annotation(turns: list[SpeakerTurn], uri: str) -> Annotation:
    """Speaker activity: overlapping/touching segments of the SAME speaker are merged.

    Without merging, pyannote.metrics counts a speaker's self-overlapping segments twice in the
    reference total (DiarBench has such segments in 9/36 dev clips; up to 17.6 s on one).
    """
    ann = Annotation(uri=uri)
    for i, t in enumerate(turns):
        if t.end > t.start:
            ann[Segment(t.start, t.end), i] = t.speaker
    return ann.support()


def score_clip(ref: list[SpeakerTurn], hyp: list[SpeakerTurn], duration: float, uri: str) -> dict:
    """DER components (seconds) for each collar setting, plus JER, for one clip."""
    r, h = to_annotation(ref, uri), to_annotation(hyp, uri)
    uem = Timeline([Segment(0.0, duration)], uri=uri)
    out: dict[str, float] = {"n_ref_speakers": len(r.labels()), "n_hyp_speakers": len(h.labels())}
    for name, collar in COLLARS.items():
        c = DiarizationErrorRate(collar=collar, skip_overlap=False)(r, h, uem=uem, detailed=True)
        out[f"{name}_miss"] = c["missed detection"]
        out[f"{name}_fa"] = c["false alarm"]
        out[f"{name}_conf"] = c["confusion"]
        out[f"{name}_total"] = c["total"]
    out["jer"] = JaccardErrorRate()(r, h, uem=uem)
    return out


def aggregate_der(
    scores: pd.DataFrame, by: Iterable[str] = (), n_boot: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Corpus-level DER (and its parts) per group; CI by resampling recordings."""
    by = list(by)
    groups = scores.groupby(by) if by else [((), scores)]
    rows = []
    for key, g in groups:
        rec = g.groupby("recording_id").sum(numeric_only=True)
        row = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        for name in COLLARS:
            err = rec[[f"{name}_miss", f"{name}_fa", f"{name}_conf"]].sum(axis=1).to_numpy()
            tot = rec[f"{name}_total"].to_numpy()
            row[f"der_{name}"] = err.sum() / tot.sum()
            lo, hi = bootstrap_ratio_ci(err, tot, n_boot, seed)
            row[f"der_{name}_lo"], row[f"der_{name}_hi"] = lo, hi
            for part in ("miss", "fa", "conf"):
                row[f"{part}_{name}"] = rec[f"{name}_{part}"].sum() / tot.sum()
        row["jer_mean"] = float(g.jer.mean())
        row["spk_count_exact"] = float((g.n_ref_speakers == g.n_hyp_speakers).mean())
        row["clips"], row["recordings"] = len(g), len(rec)
        rows.append(row)
    return pd.DataFrame(rows)
