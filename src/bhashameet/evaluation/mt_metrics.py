"""Reference-free translation diagnostics (eval protocol §3, L3; no English refs yet).

Per utterance:
- qe: CometKiwi quality estimate (filled in from comet_worker output)
- empty_out: non-empty source but empty translation
- untranslated: share of output letters still in an Indic script
- looping: repetition loop (zlib compression ratio > 2.4 on >= 50 chars, as for ASR)
- len_ratio: output words / source words
Group means come with recording-bootstrap 95% CIs.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable

import numpy as np
import pandas as pd

from bhashameet.evaluation.asr_metrics import compression_ratio
from bhashameet.evaluation.stats import bootstrap_ratio_ci

INDIC_SCRIPTS = ("DEVANAGARI", "KANNADA")


def indic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    indic = sum(unicodedata.name(c, "").startswith(INDIC_SCRIPTS) for c in letters)
    return indic / len(letters)


def diagnose(source: str, translation: str) -> dict:
    src_words, mt_words = len(source.split()), len(translation.split())
    return {
        "empty_out": bool(source.strip()) and not translation.strip(),
        "untranslated": indic_share(translation),
        "looping": len(translation) >= 50 and compression_ratio(translation) > 2.4,
        "len_ratio": mt_words / src_words if src_words else np.nan,
    }


MEAN_COLS = ("qe", "empty_out", "untranslated", "looping", "len_ratio")


def aggregate(
    scores: pd.DataFrame, by: Iterable[str] = (), n_boot: int = 1000, seed: int = 42
) -> pd.DataFrame:
    """Utterance-level means per group, CI by resampling recordings."""
    by = list(by)
    groups = scores.groupby(by) if by else [((), scores)]
    out = []
    for key, g in groups:
        row = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        for col in MEAN_COLS:
            if col not in g or g[col].isna().all():
                continue
            v = g[["recording_id", col]].dropna().astype({col: float})
            rec = v.groupby("recording_id")[col].agg(["sum", "count"])
            s, n = rec["sum"].to_numpy(), rec["count"].to_numpy()
            row[col] = s.sum() / n.sum()
            if col == "qe":
                row["qe_lo"], row["qe_hi"] = bootstrap_ratio_ci(s, n, n_boot, seed)
        row |= {"utterances": len(g), "recordings": g.recording_id.nunique()}
        out.append(row)
    return pd.DataFrame(out)
