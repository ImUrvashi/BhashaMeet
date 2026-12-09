"""Command-line entry point: `bhashameet <command>`."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import yaml

from bhashameet.config import DEFAULT_CONFIG, load_config

MANIFESTS = Path("data/manifests")


def _cmd_config(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, args.set)
    print(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False).rstrip())
    print(f"# config_hash: {cfg.hash()}")


def _cmd_info(args: argparse.Namespace) -> None:
    import torch

    cfg = load_config(args.config, args.set)
    print(f"bhashameet  {version('bhashameet')} | python {platform.python_version()}")
    print(f"torch       {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"gpus        {torch.cuda.device_count()} on {platform.node()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i}    {props.name}, {props.total_memory / 2**30:.1f} GiB")
    print(f"config      {args.config} (hash {cfg.hash()})")
    print(f"runs_dir    {cfg.paths.runs_dir}")


def _cmd_prepare_diarbench(args: argparse.Namespace) -> None:
    from bhashameet.data import diarbench

    cfg = load_config(args.config, args.set)
    rows = []
    for lang in args.langs:
        lang_rows = diarbench.prepare(lang, cfg.paths.data_root)
        hours = sum(r["duration_s"] for r in lang_rows) / 3600
        print(f"{lang}: {len(lang_rows)} clips, {hours:.2f} h")
        rows += lang_rows
    diarbench.write_manifest(rows, args.manifest)
    print(f"manifest: {args.manifest} ({len(rows)} rows)")
    print(f"references: {cfg.paths.data_root / 'references' / diarbench.REFERENCE_ID}")


def _cmd_split(args: argparse.Namespace) -> None:
    from bhashameet.data.split import make_split, write_split

    cfg = load_config(args.config, args.set)
    with args.manifest.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    split = make_split(rows, dev_frac=args.dev_frac, seed=cfg.seed)
    write_split(split, args.out)
    print(f"dev: {len(split['dev'])} clips / {len(split['dev_recordings'])} recordings")
    print(f"test: {len(split['test'])} clips -> {args.out}")


def _split_rows(args: argparse.Namespace) -> list[dict]:
    from bhashameet.data.split import load_split

    with args.manifest.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    keep = set(load_split(args.split_file)[args.split])
    rows = [r for r in rows if r["sample_id"] in keep and r["lang"] in args.langs]
    if getattr(args, "ids", None):
        rows = [r for r in rows if r["sample_id"] in set(args.ids)]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def shard_rows(rows: list[dict], shard: str) -> list[dict]:
    """'i/n' -> every n-th clip, longest first, so shards get similar amounts of audio."""
    i, n = map(int, shard.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"bad shard {shard!r}: need 0 <= i < n")
    ordered = sorted(rows, key=lambda r: (-r["duration_s"], r["sample_id"]))
    return ordered[i::n]


def speaker_bucket(n: int) -> str:
    return "2-3" if n <= 3 else "4-5" if n <= 5 else "6-9"


def _merge_timing(root: Path, prefix: str) -> dict:
    """Combine per-shard timing files into total audio/processing seconds and RTF."""
    shards = [json.loads(p.read_text()) for p in root.glob(f"{prefix}_*.json")]
    audio_s, proc_s = sum(s["audio_s"] for s in shards), sum(s["proc_s"] for s in shards)
    rtf = round(proc_s / audio_s, 4) if audio_s else None
    return {"shards": shards, "audio_s": audio_s, "proc_s": proc_s, "rtf": rtf}


def _cmd_asr(args: argparse.Namespace) -> None:
    from bhashameet.asr.models import load_asr
    from bhashameet.asr.runner import diarized_spans, gold_spans, transcribe_spans
    from bhashameet.data.diarbench import REFERENCE_ID
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    if not cfg.models.asr:
        raise SystemExit("set the model: --set models.asr=<name>")
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    if cfg.models.diarization:  # system segmentation, from the diarization-only run
        diar = RunStore(cfg.paths.runs_dir, cfg.upstream("asr").hash())
        spans_for = lambda sid: diarized_spans(diar, sid)  # noqa: E731
    else:  # oracle segmentation and speakers
        gold = RunStore(cfg.paths.data_root / "references", REFERENCE_ID)
        spans_for = lambda sid: gold_spans(gold, sid)  # noqa: E731
    asr = load_asr(cfg.models.asr, args.device)
    rows = shard_rows(_split_rows(args), args.shard)
    timing = transcribe_spans(asr, rows, cfg.paths.data_root, store, spans_for, force=args.force)
    timing |= {"split": args.split, "device": args.device, "shard": args.shard}
    tag = args.shard.replace("/", "of")
    store.root.mkdir(parents=True, exist_ok=True)
    (store.root / f"asr_timing_{args.split}_{tag}.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


def _cmd_score_asr(args: argparse.Namespace) -> None:
    from bhashameet.asr.runner import load_hypotheses
    from bhashameet.data.diarbench import load_references
    from bhashameet.evaluation.asr_metrics import aggregate, score_utterances
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    rows = _split_rows(args)
    refs, meta = load_references(cfg.paths.data_root, rows)
    scores = score_utterances(refs, load_hypotheses(store, [r["sample_id"] for r in rows]), meta)
    tables = {
        f"{fmt}/{'+'.join(by) or 'all'}": aggregate(scores, by=by, ref_format=fmt, seed=cfg.seed)
        for fmt in ("min", "native", "normalized")
        for by in ([], ["clip_lang"], ["clip_lang", "condition"], ["lang"])
    }
    timing = _merge_timing(store.root, f"asr_timing_{args.split}")
    out = Path("results") / "asr" / f"{cfg.models.asr}_{cfg.hash()}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "model": cfg.models.asr,
        "config_hash": cfg.hash(),
        "split": args.split,
        "segmentation": "oracle",
        "timing": timing,
        "tables": {k: v.round(4).to_dict("records") for k, v in tables.items()},
    }
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    cols = ["wer", "wer_lo", "wer_hi", "cer", "cer_lo", "cer_hi", "recordings", "ref_words"]
    for key in ("min/clip_lang", "min/clip_lang+condition", "min/lang"):
        df = tables[key]
        df = df[[c for c in df.columns if c not in cols] + cols].round(3)
        print(f"== {key}\n{df.to_string(index=False)}")
    print(f"RTF: {timing.get('rtf')} -> {out}")


def _cmd_diarize(args: argparse.Namespace) -> None:
    from bhashameet.diarization.pyannote_diar import PyannoteDiarizer, diarize_clips
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    if not cfg.models.diarization:
        raise SystemExit("set the model: --set models.diarization=<name>")
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    diarizer = PyannoteDiarizer(cfg.models.diarization, args.device)
    rows = shard_rows(_split_rows(args), args.shard)
    timing = diarize_clips(diarizer, rows, cfg.paths.data_root, store, force=args.force)
    timing |= {"split": args.split, "device": args.device, "shard": args.shard}
    tag = args.shard.replace("/", "of")
    store.root.mkdir(parents=True, exist_ok=True)
    (store.root / f"diar_timing_{args.split}_{tag}.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


def _cmd_score_diar(args: argparse.Namespace) -> None:
    import pandas as pd

    from bhashameet.data.diarbench import REFERENCE_ID
    from bhashameet.evaluation.diar_metrics import aggregate_der, score_clip
    from bhashameet.schemas import DiarizationDoc
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    gold = RunStore(cfg.paths.data_root / "references", REFERENCE_ID)
    rows = _split_rows(args)
    clips = []
    for r in rows:
        ref = gold.read(r["sample_id"], DiarizationDoc).turns
        hyp = store.read(r["sample_id"], DiarizationDoc).turns
        meta = {k: r[k] for k in ("sample_id", "recording_id", "lang", "condition", "num_speakers")}
        meta["spk_bucket"] = (
            "2-3" if r["num_speakers"] <= 3 else "4-5" if r["num_speakers"] <= 5 else "6-9"
        )
        clips.append(meta | score_clip(ref, hyp, r["duration_s"], r["sample_id"]))
    scores = pd.DataFrame(clips)
    tables = {
        "+".join(by) or "all": aggregate_der(scores, by=by, seed=cfg.seed)
        for by in ([], ["lang"], ["lang", "condition"], ["spk_bucket"])
    }
    timing = _merge_timing(store.root, f"diar_timing_{args.split}")
    name = f"{cfg.models.diarization}_{cfg.hash()}_{args.split}.json"
    out = Path("results") / "diarization" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "model": cfg.models.diarization,
        "config_hash": cfg.hash(),
        "split": args.split,
        "timing": timing,
        "tables": {k: v.round(4).to_dict("records") for k, v in tables.items()},
        "clips": scores.round(4).to_dict("records"),
    }
    out.write_text(json.dumps(result, indent=1))
    cols = [
        "der_collar0",
        "der_collar0_lo",
        "der_collar0_hi",
        "miss_collar0",
        "fa_collar0",
        "conf_collar0",
        "der_collar0.25",
        "jer_mean",
        "spk_count_exact",
        "recordings",
    ]
    for key, df in tables.items():
        df = df[
            [
                c
                for c in df.columns
                if c not in cols and not c.startswith(("der_", "miss_", "fa_", "conf_"))
            ]
            + cols
        ]
        print(f"== {key}\n{df.round(3).to_string(index=False)}")
    print(f"RTF: {timing['rtf']} -> {out}")


def _cmd_score_sa(args: argparse.Namespace) -> None:
    import pandas as pd

    from bhashameet.data.diarbench import REFERENCE_ID, to_native, to_normalized
    from bhashameet.evaluation.sa_metrics import aggregate, score_clip_formats
    from bhashameet.schemas import TranscriptDoc
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    gold = RunStore(cfg.paths.data_root / "references", REFERENCE_ID)
    formats = {"native": lambda u: to_native(u.text), "normalized": lambda u: to_normalized(u.text)}
    rows = []
    for r in _split_rows(args):
        sid = r["sample_id"]
        meta = {k: r[k] for k in ("sample_id", "recording_id", "lang", "condition")}
        meta["spk_bucket"] = speaker_bucket(r["num_speakers"])
        ref = gold.read(sid, TranscriptDoc).utterances
        hyp = store.read(sid, TranscriptDoc).utterances
        rows += [meta | s for s in score_clip_formats(ref, hyp, sid, formats)]
    scores = pd.DataFrame(rows)
    groupings = ([], ["lang"], ["lang", "condition"], ["spk_bucket"])
    tables = {
        f"{fmt}/{'+'.join(by) or 'all'}": aggregate(scores, by=by, ref_format=fmt, seed=cfg.seed)
        for fmt in ("min", "native", "normalized")
        for by in groupings
    }
    name = f"{cfg.models.diarization or 'oracle'}+{cfg.models.asr}"
    out = Path("results") / "speaker_asr" / f"{name}_{cfg.hash()}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "diarization": cfg.models.diarization or "oracle",
        "asr": cfg.models.asr,
        "config_hash": cfg.hash(),
        "split": args.split,
        "tables": {k: v.round(4).to_dict("records") for k, v in tables.items()},
        "clips": scores.to_dict("records"),
    }
    out.write_text(json.dumps(result, indent=1))
    cols = ["cpwer", "cpwer_lo", "cpwer_hi", "orcwer", "speaker_cost", "tcpwer", "recordings"]
    for by in groupings:
        df = tables[f"min/{'+'.join(by) or 'all'}"]
        print(f"== {'+'.join(by) or 'all'}\n{df[by + cols].round(3).to_string(index=False)}")
    print(f"-> {out}")


def _cmd_translate(args: argparse.Namespace) -> None:
    from bhashameet.data.diarbench import REFERENCE_ID, to_native
    from bhashameet.schemas import TranscriptDoc
    from bhashameet.store import RunStore
    from bhashameet.translation.models import load_translator
    from bhashameet.translation.runner import translate_clips

    cfg = load_config(args.config, args.set)
    if not cfg.models.translation:
        raise SystemExit("set the model: --set models.translation=<name>")
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    if cfg.models.asr:  # translate the system transcript of the upstream ASR run
        source = RunStore(cfg.paths.runs_dir, cfg.upstream("translation").hash())
        text = lambda u: u.text  # noqa: E731
    else:  # oracle ASR: translate the gold transcript (native script, tags removed)
        source = RunStore(cfg.paths.data_root / "references", REFERENCE_ID)
        text = lambda u: to_native(u.text)  # noqa: E731
    translator = load_translator(cfg.models.translation, args.device)
    rows = shard_rows(_split_rows(args), args.shard)
    timing = translate_clips(
        translator,
        rows,
        lambda sid: source.read(sid, TranscriptDoc).utterances,
        text,
        store,
        force=args.force,
    )
    timing |= {"split": args.split, "shard": args.shard}
    tag = args.shard.replace("/", "of")
    store.root.mkdir(parents=True, exist_ok=True)
    (store.root / f"mt_timing_{args.split}_{tag}.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


def _comet_qe(pairs: list[tuple[str, str]]) -> list[float]:
    """CometKiwi scores for (source, translation) pairs, via the isolated COMET env."""
    import os
    import subprocess
    import sys
    import tempfile

    python = os.environ.get(
        "BHASHAMEET_COMET_PYTHON",
        f"{os.environ.get('BHASHAMEET_DATA', 'workdir')}/envs/comet/bin/python",
    )
    worker = Path(__file__).parent / "evaluation" / "comet_worker.py"
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp, "in.jsonl"), Path(tmp, "out.jsonl")
        with inp.open("w", encoding="utf-8") as f:
            for i, (src, mt) in enumerate(pairs):
                f.write(json.dumps({"id": i, "src": src, "mt": mt}, ensure_ascii=False) + "\n")
        subprocess.run([python, str(worker), str(inp), str(out)], check=True, stdout=sys.stderr)
        with out.open(encoding="utf-8") as f:
            return [json.loads(line)["score"] for line in f]


def _cmd_score_mt(args: argparse.Namespace) -> None:
    import pandas as pd

    from bhashameet.evaluation.mt_metrics import aggregate, diagnose
    from bhashameet.schemas import TranslationDoc
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    rows = []
    for r in _split_rows(args):
        meta = {k: r[k] for k in ("sample_id", "recording_id", "condition")}
        meta["clip_lang"] = r["lang"]
        for t in store.read(r["sample_id"], TranslationDoc).translations:
            if t.source:
                rows.append(
                    meta
                    | {
                        "utt_id": t.utt_id,
                        "lang": t.src_lang,
                        "source": t.source,
                        "translation": t.text,
                    }
                    | diagnose(t.source, t.text)
                )
    scores = pd.DataFrame(rows)
    if not args.no_qe:
        scores["qe"] = _comet_qe(list(zip(scores.source, scores.translation, strict=True)))
    groupings = ([], ["clip_lang"], ["clip_lang", "condition"], ["lang"])
    tables = {"+".join(by) or "all": aggregate(scores, by=by, seed=cfg.seed) for by in groupings}
    asr = cfg.models.asr or "gold"
    name = f"{cfg.models.translation}_on_{asr}"
    out = Path("results") / "translation" / f"{name}_{cfg.hash()}_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "translation": cfg.models.translation,
        "source": "gold transcript" if not cfg.models.asr else f"{cfg.models.diarization}+{asr}",
        "qe_model": None if args.no_qe else "Unbabel/wmt22-cometkiwi-da",
        "config_hash": cfg.hash(),
        "split": args.split,
        "tables": {k: v.round(4).to_dict("records") for k, v in tables.items()},
        # relative to $BHASHAMEET_DATA, so committed results hold no machine-specific paths
        "utterance_scores": str(
            (store.root / f"mt_scores_{args.split}.jsonl").relative_to(cfg.paths.data_root)
        ),
    }
    scores.to_json(
        store.root / f"mt_scores_{args.split}.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for by in groupings:
        df = tables["+".join(by) or "all"]
        print(f"== {'+'.join(by) or 'all'}\n{df.round(3).to_string(index=False)}")
    print(f"-> {out}")


def _llm_inputs(args: argparse.Namespace):
    """Config, output store and (utterances_for, english_for) readers for LLM stages."""
    from bhashameet.data.diarbench import REFERENCE_ID, to_native
    from bhashameet.schemas import TranscriptDoc, TranslationDoc
    from bhashameet.store import RunStore

    cfg = load_config(args.config, args.set)
    if not (cfg.models.llm and cfg.models.translation):
        raise SystemExit("set --set models.llm=<name> and models.translation=<name>")
    store = RunStore(cfg.paths.runs_dir, cfg.hash())
    english = RunStore(cfg.paths.runs_dir, cfg.upstream("llm").hash())
    if cfg.models.asr:  # system transcript of the upstream ASR run
        source = RunStore(cfg.paths.runs_dir, cfg.upstream("translation", "llm").hash())

        def utterances_for(sid):
            return source.read(sid, TranscriptDoc).utterances
    else:  # gold transcript (native script, tags removed)
        source = RunStore(cfg.paths.data_root / "references", REFERENCE_ID)

        def utterances_for(sid):
            return [
                u.model_copy(update={"text": to_native(u.text)})
                for u in source.read(sid, TranscriptDoc).utterances
            ]

    def english_for(sid):
        return {t.utt_id: t.text for t in english.read(sid, TranslationDoc).translations}

    return cfg, store, utterances_for, english_for


def _run_llm_stage(args: argparse.Namespace, stage: str) -> None:
    from bhashameet.meeting_intelligence.guard_llm import guard_meetings
    from bhashameet.meeting_intelligence.llm import LocalLLM
    from bhashameet.meeting_intelligence.runner import extract_meetings

    cfg, store, utterances_for, english_for = _llm_inputs(args)
    run = {"intel": extract_meetings, "guard": guard_meetings}[stage]
    llm = LocalLLM(cfg.models.llm)
    rows = shard_rows(_split_rows(args), args.shard)
    info = run(llm, rows, utterances_for, english_for, store, force=args.force)
    info |= {"split": args.split, "shard": args.shard}
    tag = args.shard.replace("/", "of")
    store.root.mkdir(parents=True, exist_ok=True)
    (store.root / f"{stage}_timing_{args.split}_{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def _cmd_intel(args: argparse.Namespace) -> None:
    _run_llm_stage(args, "intel")


def _cmd_guard(args: argparse.Namespace) -> None:
    _run_llm_stage(args, "guard")


def _cmd_serve(args: argparse.Namespace) -> None:
    import os
    import socket

    import uvicorn

    data = Path(os.environ.get("BHASHAMEET_DATA", ""))
    if not (data / "references").is_dir():
        raise SystemExit(f"BHASHAMEET_DATA={str(data)!r} has no references/ folder (wrong path?)")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit(
                f"Port {args.port} is already in use. If BhashaMeet is running, just open it "
                "(./scripts/ui.sh status shows the links); otherwise use --port <other>."
            )
    print(f"BhashaMeet UI on http://{args.host}:{args.port}  (forward the port to open it locally)")
    uvicorn.run("bhashameet.web:app", host=args.host, port=args.port, log_level="warning")


def _cmd_run(args: argparse.Namespace) -> None:
    from bhashameet.meeting_view import INTEL_LLMS
    from bhashameet.pipeline import run_meeting

    if not args.audio.exists():
        raise SystemExit(f"no such file: {args.audio}")
    out = run_meeting(
        args.audio,
        args.lang,
        args.llm or INTEL_LLMS[0],
        out_dir=args.out,
        device=args.device,
        sample_id=args.id,
        config=args.config,
        extra=args.set,
        force=args.force,
    )
    print(json.dumps(out))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bhashameet", description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("config", help="print the resolved config and its hash").set_defaults(
        func=_cmd_config
    )
    sub.add_parser("info", help="show environment, GPUs and config").set_defaults(func=_cmd_info)
    prep = sub.add_parser("prepare-diarbench", help="download Indic DiarBench, write gold refs")
    prep.add_argument("--langs", nargs="+", default=["hi", "kn"])
    prep.add_argument("--manifest", type=Path, default=Path("data/manifests/diarbench.jsonl"))
    prep.set_defaults(func=_cmd_prepare_diarbench)
    split = sub.add_parser("split", help="make the dev/test split (by recording)")
    split.add_argument("--manifest", type=Path, default=Path("data/manifests/diarbench.jsonl"))
    split.add_argument("--out", type=Path, default=Path("data/manifests/diarbench_split.json"))
    split.add_argument("--dev-frac", type=float, default=0.2)
    split.set_defaults(func=_cmd_split)
    for name, func, help_ in (
        ("asr", _cmd_asr, "run ASR on gold segments of a split"),
        ("score-asr", _cmd_score_asr, "score stored ASR output (WER/CER + CIs)"),
        ("diarize", _cmd_diarize, "run speaker diarization on a split"),
        ("score-diar", _cmd_score_diar, "score stored diarization (DER/JER + CIs)"),
        ("score-sa", _cmd_score_sa, "score speaker-attributed ASR (cpWER/ORC-WER/tcpWER)"),
        ("translate", _cmd_translate, "translate transcripts (system ASR or gold) to English"),
        ("score-mt", _cmd_score_mt, "score translations (CometKiwi QE + diagnostics)"),
        ("intel", _cmd_intel, "extract decisions/actions/questions/disagreements (local LLM)"),
        ("guard", _cmd_guard, "flag translations that change negation/hedge/number/date/person"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--split", choices=["dev", "test"], default="dev")
        p.add_argument("--langs", nargs="+", default=["hi", "kn"])
        p.add_argument("--limit", type=int, default=0, help="first N clips only (smoke tests)")
        p.add_argument("--ids", nargs="+", help="only these sample ids")
        p.add_argument("--manifest", type=Path, default=MANIFESTS / "diarbench.jsonl")
        p.add_argument("--split-file", type=Path, default=MANIFESTS / "diarbench_split.json")
        if name in ("asr", "diarize", "translate", "intel", "guard"):
            p.add_argument("--device", default="cuda:0")
            p.add_argument("--shard", default="0/1", help="i/n: run every n-th clip (one per GPU)")
            p.add_argument("--force", action="store_true", help="recompute cached outputs")
        if name == "score-mt":
            p.add_argument("--no-qe", action="store_true", help="skip CometKiwi (no GPU)")
        p.set_defaults(func=func)
    run = sub.add_parser("run", help="run the full pipeline on a new recording (GPU)")
    run.add_argument("audio", type=Path, help="any audio file ffmpeg can read")
    run.add_argument("--lang", choices=["hi", "kn"], required=True, help="main language")
    run.add_argument("--id", help="meeting id (default: upload_<file name>)")
    run.add_argument("--llm", help="LLM variant (default: the one the UI shows)")
    run.add_argument("--out", type=Path, help="output dir (default: $BHASHAMEET_DATA/uploads/out)")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--force", action="store_true", help="recompute cached stages")
    run.set_defaults(func=_cmd_run)
    serve = sub.add_parser("serve", help="run the demo web UI (read-only, no GPU)")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=_cmd_serve)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
