# BhashaMeet

**Speaker-aware multilingual meeting intelligence for Indian languages.**

BhashaMeet transcribes, attributes, translates and analyses meetings where people speak Hindi, Kannada, English, or code-mixed speech naturally. It records who spoke, what they said, what it means in English, and what the meeting decided.

> **Research question:** Where do meeting-critical commitments, hedges, negations and disagreements get lost as code-mixed Indian-language meetings pass through diarization → ASR → translation → LLM summaries, and do standard metrics notice?

**Status:** Stage 1 (building the MVP).

## Setup
Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (tested: RTX A6000, driver 550, CUDA 12.6 wheels).
```bash
uv sync                      # creates .venv from uv.lock (Python 3.11, PyTorch 2.11 cu126)
uv run python -c "import torch; print(torch.cuda.device_count())"
```
COMET is kept out of the main environment because its dependency pins conflict. Run it in an isolated tool environment:
```bash
uvx --from unbabel-comet==2.2.7 comet-score -s src.txt -t mt.txt -r ref.txt
```

## Sections (to be filled in as the project progresses)
1. Problem
2. Why Indian multilingual meetings?
3. Architecture — `architecture/`
4. Models — ASR, diarization, MT, LLM
5. Datasets — Indic DiarBench plus the BhashaMeet semantic stress set
6. Experiments — `experiments/`
7. Results — `results/`
8. Failure cases
9. Demo
10. Future work

## Repository layout
```
asr/                   Indic ASR (IndicConformer / IndicWhisper / Whisper baselines)
diarization/           Speaker diarization (pyannote)
translation/           IndicTrans2 and Indic-Translate
meeting_intelligence/  Decisions, actions, questions, disagreements
evaluation/            WER/CER/LLM-WER, DER/cpWER/WDER, COMET, Semantic Fidelity
streaming/             Real-time pipeline
frontend/              Demo UI
experiments/           Ablation configs
results/               JSON results and tables
data/                  Manifests (no raw audio committed)
architecture/          Diagrams
docs/                  Private notes (not tracked)
```

## Builds on
- Indic DiarBench — Sarvam AI and AI4Bharat (Interspeech 2026, arXiv:2607.23808)
- *Evaluating Indian-language ASR* — Sarvam AI (LLM-WER, Intent Score, Entity Preservation Score)
- Indic-Translate — Bodhan AI and AI4Bharat; IndicTrans2 — AI4Bharat
