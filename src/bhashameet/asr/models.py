"""ASR model registry. Every model is pinned to an exact Hugging Face revision."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np

SAMPLE_RATE = 16_000

WHISPER_V3 = ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1")

# OpenAI's reference safeguard against repetition loops: temperature fallback when the output
# compresses too well or has low confidence. transformers computes the compression ratio on
# token ids, so its documented threshold is 1.35 (OpenAI's 2.4 is on text).
WHISPER_FALLBACK = {
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "compression_ratio_threshold": 1.35,
    "logprob_threshold": -1.0,
}

# AI4Bharat IndicConformer (gated, MIT). Runs AI4Bharat's own model_onnx.py, audited at this
# revision: it only reads the snapshot's files and runs ONNX/TorchScript components.
INDIC_CONFORMER = (
    "ai4bharat/indic-conformer-600m-multilingual",
    "e9b71b369c048e2c6b634d4c131061c34e441179",
)

# name -> (HF repo, pinned revision, model-specific options)
ASR_MODELS: dict[str, tuple[str, str, dict]] = {
    "whisper-large-v3": (*WHISPER_V3, {}),  # default greedy decoding (primary baseline)
    "whisper-large-v3-fallback": (*WHISPER_V3, WHISPER_FALLBACK),
    "indic-conformer-600m-ctc": (*INDIC_CONFORMER, {"decoding": "ctc"}),
    "indic-conformer-600m-rnnt": (*INDIC_CONFORMER, {"decoding": "rnnt"}),
}


class ASRModel(Protocol):
    name: str

    def transcribe(self, audios: list[np.ndarray], lang: str) -> list[str]:
        """16 kHz mono float32 segments -> one transcript per segment."""
        ...


class WhisperASR:
    def __init__(self, name: str, device: str, batch_size: int = 16):
        import torch
        from transformers import pipeline

        repo, revision, self.generate_kwargs = ASR_MODELS[name]
        self.name = name
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=repo,
            revision=revision,
            dtype=torch.float16,
            device=device,
            chunk_length_s=30,  # long segments (up to ~90 s) are chunked
            batch_size=batch_size,
        )

    def transcribe(self, audios: list[np.ndarray], lang: str) -> list[str]:
        # Batch similar lengths together (less padding); outputs are restored to input order.
        order = sorted(range(len(audios)), key=lambda i: len(audios[i]))
        inputs = [{"raw": audios[i], "sampling_rate": SAMPLE_RATE} for i in order]
        kwargs = {"language": lang, "task": "transcribe", **self.generate_kwargs}
        out = self.pipe(inputs, generate_kwargs=kwargs)
        texts = [""] * len(audios)
        for i, o in zip(order, out, strict=True):
            texts[i] = o["text"].strip()
        return texts


class IndicConformerASR:
    """IndicConformer via AI4Bharat's remote code, loaded from the pinned snapshot.

    Their `from_pretrained` ignores `revision` (always downloads the latest snapshot), so we
    download the pinned snapshot ourselves and build the model from it. Their code always
    uses the first visible GPU: select the GPU with CUDA_VISIBLE_DEVICES.
    """

    MIN_SAMPLES = SAMPLE_RATE // 10  # shorter inputs are zero-padded to 0.1 s

    def __init__(self, name: str, device: str):
        import importlib.util

        import onnxruntime as ort
        import torch  # noqa: F401  (loads the CUDA/cuDNN libraries bundled with PyTorch)
        from huggingface_hub import snapshot_download

        ort.preload_dlls(cuda=True, cudnn=True)  # let onnxruntime use torch's CUDA 12 libs
        if device not in ("cuda", "cuda:0"):
            raise ValueError("IndicConformer uses the first visible GPU; set CUDA_VISIBLE_DEVICES")
        repo, revision, options = ASR_MODELS[name]
        # Real files, not the HF cache's symlinks into blobs/: onnxruntime >= 1.26 rejects ONNX
        # external weights that resolve outside the model folder.
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        folder = snapshot_download(
            repo, revision=revision, local_dir=hf_home / "local" / repo / revision
        )
        code = f"{folder}/model_onnx.py"
        spec = importlib.util.spec_from_file_location("indic_conformer_onnx", code)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.IndicASRModel(module.IndicASRConfig(ts_folder=folder))
        self.decoding = options["decoding"]
        self.name = name

    def transcribe(self, audios: list[np.ndarray], lang: str) -> list[str]:
        import torch

        texts = []
        for audio in audios:  # their decoder handles one segment at a time
            if len(audio) < self.MIN_SAMPLES:
                audio = np.pad(audio, (0, self.MIN_SAMPLES - len(audio)))
            wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
            with torch.inference_mode():
                texts.append(self.model(wav, lang, self.decoding).strip())
        return texts


def load_asr(name: str, device: str) -> ASRModel:
    if name not in ASR_MODELS:
        raise KeyError(f"unknown ASR model {name!r}; known: {sorted(ASR_MODELS)}")
    if name.startswith("whisper"):
        return WhisperASR(name, device)
    if name.startswith("indic-conformer"):
        return IndicConformerASR(name, device)
    raise NotImplementedError(name)
