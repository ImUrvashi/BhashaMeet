"""Code-switching analysis (dev): is code-mixed speech harder, once utterance length is controlled?

Pure-language utterances are mostly short backchannels and code-mixed ones are long, so a raw
comparison mostly measures length. We compare pure vs mixed *within length bins* (source words)
and report a length-standardized difference: the mean of per-bin differences weighted by the
number of utterances in each bin (bins with < MIN_N utterances in either group are skipped).
95% CIs by cluster bootstrap over recordings.

Metrics: ASR WER/CER (IndicConformer RNNT, oracle segments) and MT CometKiwi QE (gold input).
    uv run python experiments/codeswitch_analysis.py   (needs BHASHAMEET_DATA)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bhashameet.asr.runner import load_hypotheses
from bhashameet.config import load_config
from bhashameet.data.diarbench import load_references
from bhashameet.data.split import load_split
from bhashameet.evaluation.asr_metrics import score_utterances
from bhashameet.store import RunStore

BINS = [0, 2, 5, 10, 20, 10_000]
LABELS = ["1-2", "3-5", "6-10", "11-20", "21+"]
MIN_N = 30
N_BOOT, SEED = 1000, 42


def bin_words(n: pd.Series) -> pd.Series:
    return pd.cut(n, BINS, labels=LABELS)


def standardized_diff(df: pd.DataFrame, value: str, weight: str | None = None) -> dict:
    """Length-standardized (mixed - pure) difference of a per-utterance value.

    With `weight`, the per-bin statistic is a ratio sum(value)/sum(weight) (e.g. errors/words);
    otherwise it is a plain mean.
    """

    def stat(d: pd.DataFrame) -> tuple[float, dict]:
        diffs, ns, per_bin = [], [], {}
        for b, g in d.groupby("bin", observed=True):
            pure, mixed = g[~g.mixed], g[g.mixed]
            if min(len(pure), len(mixed)) < MIN_N:
                continue

            def agg(x):
                return x[value].sum() / x[weight].sum() if weight else x[value].mean()

            per_bin[b] = {
                "pure": agg(pure),
                "mixed": agg(mixed),
                "n_pure": len(pure),
                "n_mixed": len(mixed),
            }
            diffs.append(agg(mixed) - agg(pure))
            ns.append(len(g))
        return (np.average(diffs, weights=ns) if diffs else np.nan), per_bin

    point, per_bin = stat(df)
    recs = df.recording_id.unique()
    groups = {r: g for r, g in df.groupby("recording_id")}
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        sample = pd.concat([groups[r] for r in rng.choice(recs, len(recs))])
        boot.append(stat(sample)[0])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"diff": point, "lo": lo, "hi": hi, "bins": per_bin}


def main() -> None:
    cfg = load_config(overrides=["models.asr=indic-conformer-600m-rnnt"])
    with open("data/manifests/diarbench.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    dev = set(load_split(Path("data/manifests/diarbench_split.json"))["dev"])
    rows = [r for r in rows if r["sample_id"] in dev]
    out: dict = {"method": __doc__.split("\n\n")[1].strip(), "results": {}}

    # ASR: per-utterance errors (min over reference formats), oracle segments
    refs, meta = load_references(cfg.paths.data_root, rows)
    hyps = load_hypotheses(RunStore(cfg.paths.runs_dir, cfg.hash()), [r["sample_id"] for r in rows])
    asr = score_utterances(refs, hyps, meta)
    asr = asr[asr.ref_format == "min"].copy()
    asr["mixed"] = asr.lang.str.contains("-")
    asr["bin"] = bin_words(asr.ref_words)
    for lang in ("hi", "kn"):
        a = asr[(asr.clip_lang == lang) & (asr.ref_words > 0)]
        out["results"][f"asr_wer_{lang}"] = standardized_diff(a, "word_errors", "ref_words")
        out["results"][f"asr_cer_{lang}"] = standardized_diff(a, "char_errors", "ref_chars")

    # MT: CometKiwi QE on gold-transcript input, both systems
    for f in sorted(glob.glob("results/translation/*_on_gold_*_dev.json")):
        res = json.load(open(f, encoding="utf-8"))
        mt = pd.read_json(cfg.paths.data_root / res["utterance_scores"], lines=True)
        mt["mixed"] = mt.lang.str.contains("-")
        mt["bin"] = bin_words(mt.source.str.split().str.len())
        for lang in ("hi", "kn"):
            key = f"mt_qe_{res['translation']}_{lang}"
            out["results"][key] = standardized_diff(mt[mt.clip_lang == lang], "qe")

    dest = Path("results/analysis/codeswitch_dev.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1, default=float))
    print(f"{'metric':38s} {'mixed - pure (length-standardized)':>36s}")
    for k, v in out["results"].items():
        ci = f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"
        print(f"{k:38s} {v['diff']:+.3f} {ci}  bins used: {list(v['bins'])}")
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
