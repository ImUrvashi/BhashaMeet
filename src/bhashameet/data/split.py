"""Dev/test split by recording, stratified by language x condition.

Clips from the same recording share speakers and acoustics, so a recording is never split
across dev and test. Recordings vary from ~1 to ~67 minutes, so dev is filled to a target
share of *hours* (not recording count): recordings are shuffled with a fixed seed and added
in that order, skipping any that would overshoot `max_frac`, until `dev_frac` is reached.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path


def make_split(
    rows: list[dict], dev_frac: float = 0.2, max_frac: float = 0.25, seed: int = 42
) -> dict:
    rec_hours: dict[str, float] = defaultdict(float)
    rec_stratum: dict[str, tuple[str, str]] = {}
    for r in rows:
        rec_hours[r["recording_id"]] += r["duration_s"] / 3600
        rec_stratum[r["recording_id"]] = (r["lang"], r["condition"])

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rec, stratum in rec_stratum.items():
        strata[stratum].append(rec)

    rng = random.Random(seed)
    dev_recs: set[str] = set()
    for stratum in sorted(strata):
        recs = sorted(strata[stratum])
        rng.shuffle(recs)
        total = sum(rec_hours[r] for r in recs)
        dev_hours = 0.0
        for rec in recs:
            if dev_hours >= dev_frac * total:
                break
            first = dev_hours == 0.0  # every stratum gets at least one dev recording
            if first or dev_hours + rec_hours[rec] <= max_frac * total:
                dev_recs.add(rec)
                dev_hours += rec_hours[rec]

    dev = sorted(r["sample_id"] for r in rows if r["recording_id"] in dev_recs)
    test = sorted(r["sample_id"] for r in rows if r["recording_id"] not in dev_recs)
    return {
        "seed": seed,
        "dev_frac": dev_frac,
        "max_frac": max_frac,
        "dev_recordings": sorted(dev_recs),
        "dev": dev,
        "test": test,
    }


def write_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")


def load_split(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
