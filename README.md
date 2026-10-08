# BhashaMeet

**Speaker-aware multilingual meeting intelligence for Indian languages.**

BhashaMeet transcribes, attributes, translates and analyses meetings where people speak Hindi, Kannada, English, or code-mixed speech naturally. It records who spoke, what they said, what it means in English, and what the meeting decided.

> **Research question:** Where do meeting-critical commitments, hedges, negations and disagreements get lost as code-mixed Indian-language meetings pass through diarization → ASR → translation → LLM summaries, and do standard metrics notice?

**Status:** Stage 1 (building the MVP).

## Setup
Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (tested: RTX A6000, driver 550, CUDA 12.6 wheels).
```bash
uv sync                      # creates .venv from uv.lock (Python 3.11, PyTorch 2.11 cu126)
export BHASHAMEET_DATA=/path/to/large/disk   # stage outputs go to $BHASHAMEET_DATA/runs
uv run bhashameet info                       # environment, GPUs, config hash
uv run pytest
```
IndicTrans2 and COMET/CometKiwi need `transformers<5`, so they run in isolated environments that the
main code calls automatically. See [envs/README.md](envs/README.md) to build them.

## Demo UI
A web app over the stored pipeline outputs (no GPU): meeting library, synced audio player with
a speaker timeline, a transcript (speaker, language, original, English) that follows playback,
and meeting insights. Light and dark themes.

**1. Start it on the server** (the machine that holds the data). This is the only command needed:
```bash
./scripts/ui.sh        # starts it in the background (or reports it is already running) and prints the links
```
One-time setup: put your real data folder in a `.env` file at the repo root (gitignored), e.g.
`echo 'BHASHAMEET_DATA=/data/<you>/bhashameet' > .env`. Replace the example path with yours.
Also: `./scripts/ui.sh status | stop | restart`; another port: `PORT=8766 ./scripts/ui.sh`.
(Equivalent foreground command: `uv run bhashameet serve --port 8765`.)

**2. Open it from your laptop.** The app runs on the server, so forward the port first:
- **VS Code Remote-SSH:** open the **Ports** tab → *Forward a Port* → `8765`.
- **Plain SSH:** in a terminal *on your laptop* (keep it open):
  ```bash
  ssh -N -L 8765:localhost:8765 <user>@<server>
  ```

Then open **http://localhost:8765**. On the same network you can skip forwarding and open
`http://<server-ip>:8765`. If a port is busy ("port not available"), pick another number in both
places.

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
src/bhashameet/
  schemas.py             Stage data contracts (pydantic): utterances, translations, meaning units, ...
  config.py              YAML config + overrides + experiment hash
  store.py               Stage outputs: runs/<config_hash>/<meeting_id>/<stage>.json
  cli.py                 `bhashameet` command
  asr/ diarization/ translation/ meeting_intelligence/ evaluation/ streaming/
configs/                 Experiment configs (default.yaml)
tests/                   pytest suite
experiments/ results/    Ablation configs, JSON results
data/ architecture/      Data manifests (no raw audio), diagrams
frontend/                Demo UI
```

## Builds on
- Indic DiarBench — Sarvam AI and AI4Bharat (Interspeech 2026, arXiv:2607.23808)
- *Evaluating Indian-language ASR* — Sarvam AI (LLM-WER, Intent Score, Entity Preservation Score)
- Indic-Translate — Bodhan AI and AI4Bharat (Indic Open Model License). Built with Indic-Translate from Bodhan AI / AI4Bharat.
- IndicTrans2 — AI4Bharat (MIT)
- CometKiwi (Unbabel, CC BY-NC-SA 4.0, research use) for reference-free translation quality
