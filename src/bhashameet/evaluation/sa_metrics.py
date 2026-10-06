"""Speaker-attributed WER (eval protocol §3, L2) via meeteval.

- cpWER: concatenated minimum-permutation WER; words must land on the right speaker.
- ORC-WER: each hypothesis segment may go to any reference speaker (speaker-agnostic).
  We use meeteval's greedy ORC-WER (exact ORC does not finish on 30-min clips). Greedy can
  only overestimate ORC-WER, so speaker_cost = cpWER - ORC-WER is a conservative estimate
  of the error caused purely by speaker attribution.
- tcpWER (collar 5 s): cpWER where words must also be roughly in the right place in time.

Text is normalized with `normalize()`. DiarBench has two reference formats; per clip we keep
the format with fewer cpWER errors ("min") and also report each format.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pandas as pd
from meeteval.io import SegLST
from meeteval.wer.api import cpwer, greedy_orcwer, tcpwer

from bhashameet.evaluation.normalize import normalize
from bhashameet.evaluation.stats import bootstrap_ratio_ci
from bhashameet.schemas import Utterance

TCP_COLLAR_S = 5.0
METRICS = ("cp", "orc", "tcp")


def to_seglst(utterances: list[Utterance], session: str, text: Callable[[Utterance], str]):
    rows = []
    for u in utterances:
        words = normalize(text(u), u.lang)
        if words:
            rows.append(
                {
                    "session_id": session,
                    "speaker": u.speaker,
                    "words": words,
                    "start_time": u.start,
                    "end_time": max(u.end, u.start + 0.01),
                }
            )
    return SegLST(rows)


def score_clip(ref: SegLST, hyp: SegLST, session: str) -> dict:
    """Errors and reference length for cpWER, ORC-WER and tcpWER on one clip."""
    results = {
        "cp": cpwer(ref, hyp)[session],
        "orc": greedy_orcwer(ref, hyp)[session],
        "tcp": tcpwer(ref, hyp, collar=TCP_COLLAR_S)[session],
    }
    out = {"ref_words": results["cp"].length}
    for name, r in results.items():
        out[f"{name}_errors"] = r.errors
    cp = results["cp"]
    out |= {"missed_speakers": cp.missed_speaker, "falarm_speakers": cp.falarm_speaker}
    return out


def score_clip_formats(
    ref_utts: list[Utterance],
    hyp_utts: list[Utterance],
    session: str,
    formats: dict[str, Callable[[Utterance], str]],
) -> list[dict]:
    """One row per reference format plus "min" (format with fewer cpWER errors)."""
    hyp = to_seglst(hyp_utts, session, lambda u: u.text)
    if not len(hyp):  # no hypothesis words at all: meeteval needs a non-empty hypothesis
        hyp = SegLST(
            [
                {
                    "session_id": session,
                    "speaker": "none",
                    "words": "",
                    "start_time": 0.0,
                    "end_time": 0.01,
                }
            ]
        )
    rows = {
        name: {"ref_format": name} | score_clip(to_seglst(ref_utts, session, f), hyp, session)
        for name, f in formats.items()
    }
    best = min(rows.values(), key=lambda r: (r["cp_errors"], -r["ref_words"]))
    return [*rows.values(), best | {"ref_format": "min"}]


def aggregate(
    scores: pd.DataFrame,
    by: Iterable[str] = (),
    ref_format: str = "min",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Corpus-level cpWER / ORC-WER / tcpWER per group, recording-bootstrap 95% CIs."""
    df = scores[scores.ref_format == ref_format]
    by = list(by)
    groups = df.groupby(by) if by else [((), df)]
    out = []
    for key, g in groups:
        rec = g.groupby("recording_id")[[f"{m}_errors" for m in METRICS] + ["ref_words"]].sum()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        tot = rec.ref_words.to_numpy()
        for m in METRICS:
            err = rec[f"{m}_errors"].to_numpy()
            row[f"{m}wer"] = err.sum() / tot.sum()
            row[f"{m}wer_lo"], row[f"{m}wer_hi"] = bootstrap_ratio_ci(err, tot, n_boot, seed)
        row["speaker_cost"] = row["cpwer"] - row["orcwer"]
        row |= {"clips": len(g), "recordings": len(rec), "ref_words": int(tot.sum())}
        out.append(row)
    return pd.DataFrame(out)
