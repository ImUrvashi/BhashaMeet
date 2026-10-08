"""Local LLMs for meeting intelligence. Every model is pinned to an exact HF revision."""

from __future__ import annotations

LLM_MODELS: dict[str, tuple[str, str]] = {
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}


class LocalLLM:
    """Greedy chat generation with transformers; spread over the visible GPUs (device_map=auto).

    Thinking mode is off: the task is extraction into JSON, and the JSON is validated anyway.
    """

    def __init__(self, name: str, max_new_tokens: int = 4096):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        if name not in LLM_MODELS:
            raise KeyError(f"unknown LLM {name!r}; known: {sorted(LLM_MODELS)}")
        repo, rev = LLM_MODELS[name]
        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.model = AutoModelForImageTextToText.from_pretrained(
            repo, revision=rev, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
        ).eval()
        self.name, self.max_new_tokens = name, max_new_tokens

    def generate(self, prompt: str) -> tuple[str, dict]:
        import torch

        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0, enc["input_ids"].shape[-1] :]
        stats = {
            "prompt_tokens": int(enc["input_ids"].shape[-1]),
            "output_tokens": int(new.shape[-1]),
        }
        return self.tok.decode(new, skip_special_tokens=True), stats
