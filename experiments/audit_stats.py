"""Independent audit of every number shown in the UI and reported so far (dev split).

Recomputes from the RAW DiarBench parquet and with separately written code (own frame-based DER,
own cpWER via Hungarian assignment + rapidfuzz Levenshtein), then compares with what the app
serves (/api/...) and with results/*.json.

    BHASHAMEET_DATA=... uv run python experiments/audit_stats.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment
from starlette.testclient import TestClient

from bhashameet.data.diarbench import REFERENCE_ID, to_native, to_normalized
from bhashameet.evaluation.normalize import normalize
from bhashameet.schemas import DiarizationDoc, TranscriptDoc
from bhashameet.web import app

DATA = Path(os.environ["BHASHAMEET_DATA"])
RAW = DATA / "datasets/indic-diarbench"
LANG = {"hi": "Hindi", "kn": "Kannada"}
FAILS: list[str] = []


def check(ok: bool, what: str) -> bool:
    if not ok:
        FAILS.append(what)
    return ok


def report(title: str, n_ok: int, n: int, worst: str = "") -> None:
    mark = "OK " if n_ok == n else "FAIL"
    print(f"[{mark}] {title}: {n_ok}/{n}" + (f"  ({worst})" if worst else ""))


# ---------- raw data ----------
manifest = pd.read_json("data/manifests/diarbench.jsonl", lines=True).set_index("sample_id")
dev = json.load(open("data/manifests/diarbench_split.json"))["dev"]
raw = {}
for lang in LANG.values():
    t = pq.read_table(
        RAW / lang / "test-00000-of-00001.parquet",
        columns=["sample_id", "annotated_transcript", "duration_seconds", "num_speakers"],
    )
    for r in t.to_pylist():
        if r["sample_id"] in dev:
            raw[r["sample_id"]] = r


def frames(turns, dur, step=0.01):
    """speaker -> boolean activity array at 10 ms."""
    n = int(np.ceil(dur / step)) + 1
    act = {}
    for s, a, b in turns:
        arr = act.setdefault(s, np.zeros(n, bool))
        arr[int(round(a / step)) : int(round(b / step))] = True
    return act


def der_frames(ref, hyp, dur):
    """NIST-style DER (collar 0, overlap scored) with optimal 1:1 speaker mapping."""
    R, H = frames(ref, dur), frames(hyp, dur)
    rs, hs = list(R), list(H)
    ov = (
        np.array([[np.sum(R[r] & H[h]) for h in hs] for r in rs]) if rs and hs else np.zeros((0, 0))
    )
    rr, cc = linear_sum_assignment(-ov) if ov.size else ([], [])
    nref = sum(R.values()).astype(int) if rs else 0
    nhyp = sum(H.values()).astype(int) if hs else 0
    correct = (
        sum((R[rs[i]] & H[hs[j]]).astype(int) for i, j in zip(rr, cc, strict=False))
        if len(rr)
        else 0
    )
    miss = np.maximum(nref - nhyp, 0).sum()
    fa = np.maximum(nhyp - nref, 0).sum()
    conf = (np.minimum(nref, nhyp) - correct).sum()
    return (miss + fa + conf) / max(np.sum(nref), 1)


def streams(utts, text):
    """speaker -> word list in start order."""
    out = {}
    for u in sorted(utts, key=lambda u: (u.start, u.end)):
        out.setdefault(u.speaker, []).extend(normalize(text(u), u.lang).split())
    return out


def cpwer_indep(ref_utts, hyp_utts, text):
    R, H = streams(ref_utts, text), streams(hyp_utts, lambda u: u.text)
    rs, hs = list(R), list(H)
    n = max(len(rs), len(hs))
    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            a = R[rs[i]] if i < len(rs) else []
            b = H[hs[j]] if j < len(hs) else []
            cost[i, j] = Levenshtein.distance(a, b)
    rr, cc = linear_sum_assignment(cost)
    return cost[rr, cc].sum(), sum(len(v) for v in R.values())


# ---------- A. source data ----------
print("\n== A. Source data (raw parquet vs manifest vs audio files)")
ok_dur = ok_spk = ok_seg = ok_mp3 = 0
for sid in dev:
    r, m = raw[sid], manifest.loc[sid]
    wav = sf.info(str(DATA / m.audio))
    wav_s = wav.frames / wav.samplerate
    ok_dur += check(
        abs(r["duration_seconds"] - m.duration_s) < 0.05 and abs(wav_s - m.duration_s) < 0.05,
        f"{sid}: duration {r['duration_seconds']:.2f}/{m.duration_s:.2f}/{wav_s:.2f}",
    )
    spk = {s["speaker_id"] for s in r["annotated_transcript"]}
    ok_spk += check(
        len(spk) == m.num_speakers == r["num_speakers"],
        f"{sid}: speakers {len(spk)}/{m.num_speakers}/{r['num_speakers']}",
    )
    gold = TranscriptDoc.model_validate_json(
        (DATA / f"references/{REFERENCE_ID}/{sid}/asr.json").read_text()
    )
    ok_seg += check(
        len(gold.utterances) == len(r["annotated_transcript"]) - m.dropped_segments,
        f"{sid}: gold utts {len(gold.utterances)} vs raw-dropped",
    )
report("duration: raw == manifest == WAV length (±0.05 s)", ok_dur, len(dev))
report("speaker count: unique raw ids == manifest == raw field", ok_spk, len(dev))
report("gold segments == raw segments − dropped", ok_seg, len(dev))

# ---------- B. what the UI serves ----------
print(
    "\n== B. UI payloads (every dev meeting × both transcript sources) vs independent recomputation"
)
client = TestClient(app)
lib = {m["id"]: m for m in client.get("/api/meetings").json()["meetings"]}
cnt = {k: 0 for k in ["lib", "spk", "talk", "turns", "times", "english", "turnsen", "der", "cpwer"]}
worst = {"english": (0, ""), "der": (0, ""), "cpwer": (0, "")}
n_pay = 0
for sid in dev:
    m = manifest.loc[sid]
    cnt["lib"] += check(
        abs(lib[sid]["duration"] - m.duration_s) <= 0.1
        and lib[sid]["speakers"] == m.num_speakers
        and lib[sid]["lang"] == m.lang,
        f"{sid}: library card mismatch",
    )
    # independent English share from RAW text: glossed tokens whose gloss has Latin letters
    words = english = turns_any = turns_en = 0
    for seg in raw[sid]["annotated_transcript"]:
        txt = re.sub(r"\[[^\]]*\]|<[^>]*>", " ", seg["transcript"])
        toks_norm = normalize(to_normalized(txt), m.lang).split()
        n_en = sum(bool(re.search("[a-z]", t)) for t in toks_norm)
        words, english = words + len(toks_norm), english + n_en
        turns_any += bool(toks_norm)
        turns_en += n_en > 0
    for pipe in ("system", "gold"):
        p = client.get(f"/api/meeting/{sid}?pipeline={pipe}&translator=indic-translate-ctx8").json()
        n_pay += 1
        if pipe == "system":
            diar = DiarizationDoc.model_validate_json(
                (DATA / "runs/d5d1c7740693" / sid / "diarization.json").read_text()
            )
            hyp = TranscriptDoc.model_validate_json(
                (DATA / "runs/30c854248d45" / sid / "asr.json").read_text()
            )
            turns = [(t.speaker, t.start, t.end) for t in diar.turns]
            utts = [u for u in hyp.utterances if u.text.strip()]
        else:
            gold = TranscriptDoc.model_validate_json(
                (DATA / f"references/{REFERENCE_ID}/{sid}/asr.json").read_text()
            )
            gd = DiarizationDoc.model_validate_json(
                (DATA / f"references/{REFERENCE_ID}/{sid}/diarization.json").read_text()
            )
            turns = [(t.speaker, t.start, t.end) for t in gd.turns]
            utts = [u for u in gold.utterances if to_native(u.text).strip()]
        cnt["spk"] += check(
            len(p["speakers"]) == len({t[0] for t in turns} | {u.speaker for u in utts}),
            f"{sid}/{pipe}: speakers {len(p['speakers'])}",
        )
        # talk share: independent per-speaker durations -> percent (as served, rounded)
        tot = sum(b - a for _, a, b in turns)
        names = {}
        for s in [u.speaker for u in sorted(utts, key=lambda u: (u.start, u.end))] + [
            t[0] for t in sorted(turns, key=lambda x: x[1])
        ]:
            names.setdefault(s, f"S{len(names) + 1}")
        talk = {
            names[s]: round(100 * sum(b - a for x, a, b in turns if x == s) / tot) for s in names
        }
        cnt["talk"] += check(
            all(p["talk"][k] == v for k, v in talk.items())
            and abs(sum(talk.values()) - 100) <= len(talk),
            f"{sid}/{pipe}: talk {p['talk']} vs {talk}",
        )
        cnt["turns"] += check(
            len(p["utts"]) == len(utts), f"{sid}/{pipe}: turns {len(p['utts'])} vs {len(utts)}"
        )
        src = sorted(utts, key=lambda u: (u.start, u.end))
        cnt["times"] += check(
            all(
                abs(x["a"] - u.start) < 0.01
                and abs(x["e"] - u.end) < 0.01
                and abs(x["b"] - max(u.end, u.start + 0.3)) < 0.01
                for x, u in zip(p["utts"], src, strict=False)
            ),
            f"{sid}/{pipe}: turn times",
        )
        e = abs(p["mix"]["english_words"] - english / max(words, 1))
        cnt["english"] += check(
            e < 0.005,
            f"{sid}/{pipe}: english {p['mix']['english_words']} vs {english / max(words, 1):.3f}",
        )
        worst["english"] = max(worst["english"], (e, sid))
        cnt["turnsen"] += check(
            abs(p["mix"]["turns_with_english"] - turns_en / max(turns_any, 1)) < 0.005,
            f"{sid}/{pipe}: turns_with_english",
        )
        if pipe == "system":  # quality tiles always describe the automatic pipeline
            gd = DiarizationDoc.model_validate_json(
                (DATA / f"references/{REFERENCE_ID}/{sid}/diarization.json").read_text()
            )
            d_ind = der_frames([(t.speaker, t.start, t.end) for t in gd.turns], turns, m.duration_s)
            de = abs(p["metrics"]["DER"] - d_ind)
            cnt["der"] += check(
                de < 0.01, f"{sid}: DER served {p['metrics']['DER']:.4f} vs independent {d_ind:.4f}"
            )
            worst["der"] = max(worst["der"], (de, sid))
            gold = TranscriptDoc.model_validate_json(
                (DATA / f"references/{REFERENCE_ID}/{sid}/asr.json").read_text()
            )
            best = min(
                (
                    cpwer_indep(gold.utterances, hyp.utterances, f)
                    for f in (lambda u: to_native(u.text), lambda u: to_normalized(u.text))
                ),
                key=lambda x: x[0] / max(x[1], 1),
            )
            c_ind = best[0] / max(best[1], 1)
            ce = abs(p["metrics"]["cpWER"] - c_ind)
            cnt["cpwer"] += check(
                ce < 0.01,
                f"{sid}: cpWER served {p['metrics']['cpWER']:.4f} vs independent {c_ind:.4f}",
            )
            worst["cpwer"] = max(worst["cpwer"], (ce, sid))
report("library cards: duration, speakers, language", cnt["lib"], len(dev))
report("speakers detected", cnt["spk"], n_pay)
report("talk-time % per speaker (rounded, sums ≈ 100)", cnt["talk"], n_pay)
report("turn count", cnt["turns"], n_pay)
report("turn start/end shown == source; highlight window >= 0.3 s", cnt["times"], n_pay)
report(
    "English-word share vs RAW text",
    cnt["english"],
    n_pay,
    f"max diff {worst['english'][0]:.4f} on {worst['english'][1]}",
)
report("turns-with-English share vs RAW text", cnt["turnsen"], n_pay)
report(
    "DER tile vs independent frame-based DER (±1 pt)",
    cnt["der"],
    len(dev),
    f"max diff {100 * worst['der'][0]:.2f} pts on {worst['der'][1]}",
)
report(
    "cpWER tile vs independent Hungarian+Levenshtein (±1 pt)",
    cnt["cpwer"],
    len(dev),
    f"max diff {100 * worst['cpwer'][0]:.2f} pts on {worst['cpwer'][1]}",
)

# MP3s served == real duration (only for cached ones)
mp3s = sorted((DATA / "cache/audio_mp3").glob("*.mp3"))
ok = 0
for f in mp3s:
    d = float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(f),
            ],
            capture_output=True,
            text=True,
        ).stdout
    )
    ok += check(
        abs(d - manifest.loc[f.stem].duration_s) < 0.15,
        f"{f.stem}: mp3 {d:.2f}s vs {manifest.loc[f.stem].duration_s:.2f}s",
    )
report("cached MP3 duration == meeting duration (±0.15 s)", ok, len(mp3s))

# ---------- C. reported results ----------
print("\n== C. Reported results tables")
n = ok = 0
for f in sorted(glob.glob("results/**/*_dev.json", recursive=True)):
    j = json.load(open(f))
    for tname, rows in j.get("tables", {}).items():
        for row in rows:
            for k, v in row.items():
                if k.endswith("_lo") and v == v:
                    base = k[:-3]
                    if base in row and row[base] == row[base]:
                        n += 1
                        ok += check(
                            row[k] - 1e-6 <= row[base] <= row[k.replace("_lo", "_hi")] + 1e-6,
                            f"{Path(f).name}/{tname}: {base} {row[base]} outside CI",
                        )
report("every reported point estimate lies inside its 95% CI", ok, n)

# corpus DER / cpWER recomputed from per-clip rows (not from the stored aggregate)
d = json.load(open(next(iter(glob.glob("results/diarization/pyannote-community-1_*_dev.json")))))
c = pd.DataFrame(d["clips"])
tab = {r.get("lang", "all"): r for r in d["tables"]["lang"]}
ok = 0
for lang, g in c.groupby("lang"):
    der = g[["collar0_miss", "collar0_fa", "collar0_conf"]].sum().sum() / g.collar0_total.sum()
    ok += check(abs(der - tab[lang]["der_collar0"]) < 1e-3, f"corpus DER {lang}")
report("corpus DER per language == sum of clip errors / sum of clip time", ok, 2)
s = json.load(open(next(iter(glob.glob("results/speaker_asr/pyannote*_dev.json")))))
c = pd.DataFrame(s["clips"])
c = c[c.ref_format == "min"]
tab = {r["lang"]: r for r in s["tables"]["min/lang"]}
ok = sum(
    check(
        abs(g.cp_errors.sum() / g.ref_words.sum() - tab[lang]["cpwer"]) < 1e-3,
        f"corpus cpWER {lang}",
    )
    for lang, g in c.groupby("lang")
)
report("corpus cpWER per language == sum of clip errors / sum of clip words", ok, 2)
ok = n = 0
for f in glob.glob("results/translation/*_dev.json"):
    j = json.load(open(f))
    u = pd.read_json(Path(os.environ["BHASHAMEET_DATA"]) / j["utterance_scores"], lines=True)
    tab = {r["clip_lang"]: r for r in j["tables"]["clip_lang"]}
    for lang, g in u.groupby("clip_lang"):
        n += 1
        ok += check(abs(g.qe.mean() - tab[lang]["qe"]) < 1e-3, f"{Path(f).name}: QE {lang}")
report("translation QE means == mean of per-utterance scores", ok, n)

# ASR WER/CER tables (oracle segments) recomputed with rapidfuzz instead of jiwer
from bhashameet.data.diarbench import load_references  # noqa: E402

rows = [
    r
    for r in pd.read_json("data/manifests/diarbench.jsonl", lines=True).to_dict("records")
    if r["sample_id"] in dev
]
refs, meta = load_references(DATA, rows)
ok = n = 0
for f in sorted(glob.glob("results/asr/*_dev.json")):
    j = json.load(open(f))
    run = DATA / "runs" / j["config_hash"]
    hyp = {
        u.utt_id: u.text
        for r in rows
        for u in TranscriptDoc.model_validate_json(
            (run / r["sample_id"] / "asr.json").read_text()
        ).utterances
    }
    tot = {}
    for uid, fmts in refs.items():
        lang = meta[uid]["lang"]
        h = normalize(hyp.get(uid, ""), lang)
        cand = []
        for ref in fmts.values():
            r_ = normalize(ref, lang)
            cand.append(
                (
                    Levenshtein.distance(r_.split(), h.split()),
                    len(r_.split()),
                    Levenshtein.distance(r_.replace(" ", ""), h.replace(" ", "")),
                    len(r_.replace(" ", "")),
                )
            )
        we, wn = min((c[0], -c[1]) for c in cand)
        wn = -wn
        ce, cn = min((c[2], -c[3]) for c in cand)
        cn = -cn
        t = tot.setdefault(meta[uid]["clip_lang"], [0, 0, 0, 0])
        t[0] += we
        t[1] += wn
        t[2] += ce
        t[3] += cn
    tab = {r["clip_lang"]: r for r in j["tables"]["min/clip_lang"]}
    for lang, (we, wn, ce, cn) in tot.items():
        n += 2
        ok += check(
            abs(we / wn - tab[lang]["wer"]) < 1e-3,
            f"{j['model']} WER {lang} {we / wn:.4f} vs {tab[lang]['wer']}",
        )
        ok += check(
            abs(ce / cn - tab[lang]["cer"]) < 1e-3,
            f"{j['model']} CER {lang} {ce / cn:.4f} vs {tab[lang]['cer']}",
        )
report("ASR WER/CER tables (4 systems x hi/kn) vs rapidfuzz recomputation", ok, n)

# Speaker labels: LLM prompt labels (written into extracted item text) == labels shown in the UI
from bhashameet.meeting_intelligence.extract import build_prompt  # noqa: E402
from bhashameet.meeting_view import PIPELINES, load_meeting  # noqa: E402
from bhashameet.schemas import Utterance  # noqa: E402

man = pd.read_json("data/manifests/diarbench.jsonl", lines=True)
man = man[man.sample_id.isin(dev)]
ok = n = 0
for sid in dev:
    for label in PIPELINES:
        view = load_meeting(sid, label, "indic-translate-ctx8", man)
        raw_of = {shown: raw for raw, shown in view.speaker_names.items()}  # "S1" -> stored id
        utts = [
            Utterance(
                utt_id=r.utt_id,
                speaker=raw_of[r.speaker],
                start=r.start,
                end=r.end,
                lang="hi",
                text=r.original,
            )
            for r in view.utterances.itertuples()
        ]
        prompt_labels = build_prompt(utts, {}, "hi").label_to_speaker  # "S1" -> stored id
        n += 1
        ok += check(
            all(raw_of[s] == raw for s, raw in prompt_labels.items()),
            f"{sid}/{label}: prompt {prompt_labels} vs UI {raw_of}",
        )
report("LLM prompt speaker labels == UI speaker labels", ok, n)

print(f"\n{len(FAILS)} problem(s)")
for x in FAILS[:40]:
    print("  -", x)
