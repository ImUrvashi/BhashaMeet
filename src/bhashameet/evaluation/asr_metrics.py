"""WER / CER with dual references and recording-level bootstrap CIs (eval protocol §2-§3).

- Text is normalized with `normalize()` before scoring (refs and hyps alike).
- Each utterance can have several reference formats (DiarBench: native / normalized).
  We keep per-format error counts plus `min`: the lower error count per utterance.
- Rates are corpus-level: sum(errors) / sum(reference length).
- CER counts Unicode code points with spaces removed, so joined/split compounds
  (common in Kannada) are not character errors.
- CIs: cluster bootstrap over recordings (clips of one recording are not independent).
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Mapping

import jiwer
import numpy as np
import pandas as pd

from bhashameet.evaluation.normalize import normalize

_METRICS = (("wer", "word_errors", "ref_words"), ("cer", "char_errors", "ref_chars"))
_COUNTS = [c for _, err, tot in _METRICS for c in (err, tot)]


def _edit_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) between token lists."""
    if not ref:
        return 0, 0, len(hyp)
    if not hyp:
        return 0, len(ref), 0
    out = jiwer.process_words(" ".join(ref), " ".join(hyp))
    return out.substitutions, out.deletions, out.insertions


def compression_ratio(text: str) -> float:
    """OpenAI Whisper's repetition check: raw bytes / zlib-compressed bytes."""
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def is_hallucination(ref_words: int, hyp_words: int, hyp_text: str) -> bool:
    """Runaway output (>= 2x reference + 10 words) or a repetition loop (compression > 2.4)."""
    runaway = hyp_words >= 2 * ref_words + 10
    looping = len(hyp_text) >= 50 and compression_ratio(hyp_text) > 2.4
    return runaway or looping


def score_pair(ref: str, hyp: str, lang: str) -> dict[str, int]:
    """Word and character error counts for one normalized ref/hyp pair."""
    ref_n, hyp_n = normalize(ref, lang), normalize(hyp, lang)
    rw, hw = ref_n.split(), hyp_n.split()
    s, d, i = _edit_counts(rw, hw)
    rc, hc = list(ref_n.replace(" ", "")), list(hyp_n.replace(" ", ""))
    cs, cd, ci = _edit_counts(rc, hc)
    return {
        "sub": s,
        "del": d,
        "ins": i,
        "word_errors": s + d + i,
        "ref_words": len(rw),
        "hyp_words": len(hw),
        "halluc": is_hallucination(len(rw), len(hw), hyp_n),
        "char_errors": cs + cd + ci,
        "ref_chars": len(rc),
    }


def score_utterances(
    refs: Mapping[str, Mapping[str, str]],
    hyps: Mapping[str, str],
    meta: Mapping[str, Mapping[str, str]],
) -> pd.DataFrame:
    """Score hypotheses against every reference format.

    refs: utt_id -> {format_name: reference text}
    hyps: utt_id -> hypothesis text (missing utt_id = empty hypothesis)
    meta: utt_id -> {"lang", "sample_id", "recording_id", "condition", ...}
    Returns one row per (utt_id, ref_format), including the derived format "min".
    """
    unknown = set(hyps) - set(refs)
    if unknown:
        raise KeyError(f"hypotheses for unknown utt_ids: {sorted(unknown)[:5]}")
    rows = []
    for utt_id, formats in refs.items():
        info = dict(meta[utt_id])
        hyp = hyps.get(utt_id, "")
        per_format = {name: score_pair(ref, hyp, info["lang"]) for name, ref in formats.items()}
        best_w = min(per_format.values(), key=lambda c: (c["word_errors"], -c["ref_words"]))
        best_c = min(per_format.values(), key=lambda c: (c["char_errors"], -c["ref_chars"]))
        best = {**best_w, "char_errors": best_c["char_errors"], "ref_chars": best_c["ref_chars"]}
        best["halluc"] = all(c["halluc"] for c in per_format.values())  # under every reference
        for name, counts in [*per_format.items(), ("min", best)]:
            rows.append({"utt_id": utt_id, "ref_format": name, **info, **counts})
    return pd.DataFrame(rows)


def _bootstrap_ci(
    errors: np.ndarray, totals: np.ndarray, n_boot: int, seed: int
) -> tuple[float, float]:
    """95% CI of sum(errors)/sum(totals), resampling recordings (array entries)."""
    n = len(errors)
    if n < 2:
        rate = errors.sum() / totals.sum() if totals.sum() else float("nan")
        return rate, rate
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    den = totals[idx].sum(axis=1)
    rates = np.divide(errors[idx].sum(axis=1), den, out=np.full(n_boot, np.nan), where=den > 0)
    lo, hi = np.nanpercentile(rates, [2.5, 97.5])
    return float(lo), float(hi)


def aggregate(
    scores: pd.DataFrame,
    by: Iterable[str] = (),
    ref_format: str = "min",
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Corpus-level WER/CER per group, with recording-level bootstrap 95% CIs."""
    df = scores[scores.ref_format == ref_format]
    by = list(by)
    groups = df.groupby(by) if by else [((), df)]
    out = []
    for key, g in groups:
        rec = g.groupby("recording_id")[_COUNTS].sum()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        for metric, err, tot in _METRICS:
            e, t = rec[err].to_numpy(), rec[tot].to_numpy()
            row[metric] = e.sum() / t.sum() if t.sum() else float("nan")
            row[f"{metric}_lo"], row[f"{metric}_hi"] = _bootstrap_ci(e, t, n_boot, seed)
        row.update(
            recordings=len(rec),
            utterances=g.utt_id.nunique(),
            ref_words=int(rec.ref_words.sum()),
            halluc_rate=float(g.halluc.mean()) if "halluc" in g else float("nan"),
        )
        out.append(row)
    return pd.DataFrame(out)
