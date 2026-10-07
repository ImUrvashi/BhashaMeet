"""Translation model registry (Indic -> English). Every model is pinned to an HF revision.

- indictrans2-1b / -200m: sentence-level NMT, run in an isolated env (see indictrans2_worker).
- indic-translate: Bodhan AI / AI4Bharat Gemma-4-E4B translation LLM (Indic Open Model
  License), run in the main env. Text-only, so the tokenizer's chat template is used instead
  of the multimodal processor (which needs torchvision). Prompt per the model card: one user
  turn, no system message, greedy decoding.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Protocol

INDIC_TRANSLATE = ("bodhan-ai/indic-translate", "353410e9811e079e1b64d10ea80900d0f531ef3a")
# Isolated IndicTrans2 env (build: envs/README.md); override with BHASHAMEET_IT2_PYTHON.
IT2_PYTHON = os.environ.get(
    "BHASHAMEET_IT2_PYTHON",
    f"{os.environ.get('BHASHAMEET_DATA', 'workdir')}/envs/indictrans2/bin/python",
)
TRANSLATION_MODELS = ("indictrans2-1b", "indictrans2-200m", "indic-translate")


class Translator(Protocol):
    name: str

    def translate(self, texts: list[str], src_lang: str) -> list[str]:
        """Indic texts (one language) -> English translations, same order."""
        ...


class IndicTrans2:
    """Calls the isolated-env worker once per batch of texts (all of one clip)."""

    def __init__(self, name: str):
        self.name = name
        self.size = {"indictrans2-1b": "1B", "indictrans2-200m": "200M"}[name]

    def translate(self, texts: list[str], src_lang: str) -> list[str]:
        worker = Path(__file__).with_name("indictrans2_worker.py")
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp, "in.jsonl"), Path(tmp, "out.jsonl")
            with inp.open("w", encoding="utf-8") as f:
                for i, t in enumerate(texts):
                    f.write(json.dumps({"id": i, "text": t, "src": src_lang}) + "\n")
            cmd = [IT2_PYTHON, str(worker), str(inp), str(out), "--model", self.size]
            subprocess.run(cmd, check=True, stdout=sys.stderr)
            with out.open(encoding="utf-8") as f:
                return [json.loads(line)["text"] for line in f]


class IndicTranslate:
    MAX_NEW_TOKENS = 512  # model card: sentence / short segment

    def __init__(self, name: str, device: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        repo, rev = INDIC_TRANSLATE
        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.model = AutoModelForImageTextToText.from_pretrained(
            repo, revision=rev, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa"
        ).eval()
        self.name = name

    def prompt(self, text: str) -> str:
        msg = [{"role": "user", "content": f"Translate the following text into English:\n\n{text}"}]
        return self.tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)

    def translate(self, texts: list[str], src_lang: str) -> list[str]:
        import torch

        outs = []
        for text in texts:  # one at a time: exact greedy output, no padding effects
            enc = self.tok(self.prompt(text), return_tensors="pt", add_special_tokens=False)
            enc = enc.to(self.model.device)
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc, max_new_tokens=self.MAX_NEW_TOKENS, do_sample=False
                )
            new = gen[0, enc["input_ids"].shape[-1] :]
            outs.append(self.tok.decode(new, skip_special_tokens=True).strip())
        return outs


def load_translator(name: str, device: str) -> Translator:
    if name.startswith("indictrans2"):
        return IndicTrans2(name)
    if name == "indic-translate":
        return IndicTranslate(name, device)
    raise KeyError(f"unknown translation model {name!r}; known: {TRANSLATION_MODELS}")
