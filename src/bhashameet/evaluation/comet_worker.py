"""Reference-free COMET (CometKiwi) scoring, run in the isolated env from envs/comet.txt.

unbabel-comet pins transformers<5 and torchmetrics<0.11, so this file imports nothing from
bhashameet: it reads JSONL {"id", "src", "mt"} and writes JSONL {"id", "score"}.

    envs/comet/bin/python comet_worker.py IN.jsonl OUT.jsonl --model Unbabel/wmt22-cometkiwi-da

CometKiwi models are CC BY-NC-SA 4.0 (research use only).
"""

from __future__ import annotations

import argparse
import json

MODELS = {  # pinned revisions
    "Unbabel/wmt22-cometkiwi-da": "1ad785194e391eebc6c53e2d0776cada8f83179a",
}


def main() -> None:
    from comet import load_from_checkpoint
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", choices=MODELS, default="Unbabel/wmt22-cometkiwi-da")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    with open(args.inp, encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    # comet's download_model() cannot pin a revision, so fetch the pinned snapshot ourselves
    folder = snapshot_download(args.model, revision=MODELS[args.model])
    model = load_from_checkpoint(f"{folder}/checkpoints/model.ckpt")
    data = [{"src": it["src"], "mt": it["mt"]} for it in items]
    scores = model.predict(data, batch_size=args.batch_size, gpus=1, progress_bar=False).scores
    with open(args.out, "w", encoding="utf-8") as f:
        for it, s in zip(items, scores, strict=True):
            f.write(json.dumps({"id": it["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
