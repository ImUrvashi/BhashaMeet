"""Local LLMs for meeting intelligence. Every model is pinned to an exact HF revision."""

from __future__ import annotations

LLM_MODELS: dict[str, tuple[str, str]] = {  # base model -> (HF repo, pinned revision)
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
}

# config name (models.llm) -> (base model, prompt version, thinking mode). Each variant has its
# own config hash, so results of different prompts/modes never overwrite each other.
LLM_VARIANTS: dict[str, tuple[str, str, bool]] = {
    "qwen3.8-27b": ("qwen3.8-27b", "extract.v1", False),
    "qwen3.8-27b-v2": ("qwen3.8-27b", "extract.v2", False),
    "qwen3.8-27b-v2-think": ("qwen3.8-27b", "extract.v2", True),
    "qwen3.5-9b": ("qwen3.5-9b", "extract.v1", False),
}


class LocalLLM:
    """Greedy chat generation with transformers; spread over the visible GPUs (device_map=auto).

    With thinking mode the model reasons inside <think>…</think> before the JSON (removed when
    parsing), so it gets a larger token budget.
    """

    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        if name not in LLM_VARIANTS:
            raise KeyError(f"unknown LLM {name!r}; known: {sorted(LLM_VARIANTS)}")
        base, self.prompt_version, self.thinking = LLM_VARIANTS[name]
        repo, rev = LLM_MODELS[base]
        max_new_tokens = 16384 if self.thinking else 4096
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
            enable_thinking=self.thinking,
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
