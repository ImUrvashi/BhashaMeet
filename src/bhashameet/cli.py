"""Command-line entry point: `bhashameet <command>`."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import yaml

from bhashameet.config import DEFAULT_CONFIG, load_config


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
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
