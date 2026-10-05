"""Shared statistics: cluster bootstrap over recordings (eval protocol section 0)."""

from __future__ import annotations

import numpy as np


def bootstrap_ratio_ci(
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
