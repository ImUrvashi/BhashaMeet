"""IndicTrans2 batch translation, run in the isolated env built from envs/indictrans2.txt.

IndicTransToolkit 1.1.1 and IT2's remote code need transformers 4.x; the main project uses
transformers 5. So this file imports nothing from bhashameet: it reads JSONL
{"id", "text", "src"} (src = "hi"/"kn") and writes JSONL {"id", "text"}.

    envs/indictrans2/bin/python indictrans2_worker.py IN.jsonl OUT.jsonl --model 1B

IT2's remote code fails with the KV cache of recent transformers 4.x, so generation runs
with use_cache=False (correct, about 2x slower; still fast for utterances).
"""

from __future__ import annotations

import argparse
import json

MODELS = {  # size -> (HF repo, pinned revision)
    "1B": ("ai4bharat/indictrans2-indic-en-1B", "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a"),
    "200M": (
        "ai4bharat/indictrans2-indic-en-dist-200M",
        "eb9e49d81077cfc5311e82ff36d8c1fc11557b5d",
    ),
}
FLORES = {"hi": "hin_Deva", "kn": "kan_Knda"}


def main() -> None:
    import torch
    from IndicTransToolkit.processor import IndicProcessor
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", choices=MODELS, default="1B")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-beams", type=int, default=5)
    args = ap.parse_args()

    repo, rev = MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        repo, revision=rev, trust_remote_code=True, dtype=torch.float16
    )
    model = model.to("cuda").eval()
    ip = IndicProcessor(inference=True)

    with open(args.inp, encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    out = {}
    for src in sorted({it["src"] for it in items}):
        group = sorted((it for it in items if it["src"] == src), key=lambda it: len(it["text"]))
        for i in range(0, len(group), args.batch_size):
            batch = group[i : i + args.batch_size]
            pre = ip.preprocess_batch(
                [b["text"] for b in batch], src_lang=FLORES[src], tgt_lang="eng_Latn"
            )
            enc = tok(pre, truncation=True, padding="longest", return_tensors="pt").to("cuda")
            with torch.inference_mode():
                gen = model.generate(
                    **enc, num_beams=args.num_beams, max_length=256, use_cache=False
                )
            texts = ip.postprocess_batch(
                tok.batch_decode(gen, skip_special_tokens=True), lang="eng_Latn"
            )
            out |= {b["id"]: t for b, t in zip(batch, texts, strict=True)}
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], "text": out[it["id"]]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
