# BhashaMeet

**Speaker-aware multilingual meeting intelligence for Indian languages.**

BhashaMeet transcribes, attributes, translates and analyses meetings where people speak Hindi, Kannada, English, or code-mixed speech naturally. It records who spoke, what they said, what it means in English, and what the meeting decided.

> **Research question:** Where do meeting-critical commitments, hedges, negations and disagreements get lost as code-mixed Indian-language meetings pass through diarization → ASR → translation → LLM summaries, and do standard metrics notice?

**Status:** a working product, evaluated on Indic DiarBench (Hindi, Kannada):
- **Pipeline:** speaker diarization → Indic ASR → translation with meeting context → local-LLM meeting intelligence. The intelligence covers a summary, decisions, action items with owner and commitment strength, questions and disagreements, each citing the turns it comes from.
- **Misinterpretation Guard:** flags turns where the English may change a negation, hedge, number, date or person.
- **Web app:** upload a recording, follow it with synced audio, and download the minutes.

Next: the research stage (see Results for where meaning is lost).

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
A web app over the stored pipeline outputs (the app itself needs no GPU). It has:
- a meeting library
- a synced audio player with a speaker timeline
- a transcript (speaker, language, original, English) that follows playback, with translation-warning chips
- an Intelligence tab: summary, decisions, action items, questions and disagreements, each linked to its turns
- meeting insights
- a Markdown minutes download
- recording upload
- light and dark themes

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

**Upload a recording** with the **Upload** button in the library. Choose Hindi or Kannada; processing
takes a few minutes and the meeting appears in the library when done. The same thing from the command line:
```bash
./scripts/run_meeting.sh meeting.mp3 --lang hi   # picks the 2 freest GPUs (ssh to the GPU node if needed)
# writes $BHASHAMEET_DATA/uploads/out/<id>.json (bilingual, speaker-attributed) and <id>-minutes.md
```

## Architecture
See [architecture/README.md](architecture/README.md):
- **Stages:** pyannote community-1 → IndicConformer 600M (RNNT) → Indic-Translate (8-turn meeting context) → Qwen3.8-27B (meeting intelligence + Misinterpretation Guard).
- **Storage:** every stage is stored per config hash.
- **Hardware:** all models run locally (2× 48 GB GPUs for the LLM).

## Results
Indic DiarBench Hindi and Kannada, split by recording into **dev** (36 clips, 4.2 h, used for every
choice) and **test** (147 clips, 15 h, run once at the end). Corpus-level scores; brackets are 95%
bootstrap CIs over recordings. All tables are in [`results/`](results/).

| Stage | Metric | Dev | Test |
|---|---|---|---|
| ASR, human segments (IndicConformer RNNT) | WER hi | 28.2 [21.4, 37.6] | 38.2 [28.0, 48.2] |
| | WER kn | 59.7 [49.3, 66.5] | 58.8 [52.9, 64.0] |
| | CER kn | 30.6 [22.4, 36.5] | 31.9 [25.3, 37.3] |
| Diarization (pyannote, no oracle speaker count) | DER, collar 0 | 16.7 [11.4, 22.6] | 22.7 [18.0, 27.0] |
| Speaker-attributed ASR (diarization → ASR) | cpWER | 42.2 [32.9, 54.0] | 46.4 [41.3, 51.9] |
| Translation of the human transcript (Indic-Translate, meeting context) | CometKiwi QE ↑ | 0.738 [0.717, 0.766] | 0.762 [0.748, 0.774] |
| Translation of the automatic transcript (diarization → ASR → ctx8) | CometKiwi QE ↑ | 0.723 [0.709, 0.738] | 0.731 [0.722, 0.739] |

- **Dev → test:** the test split has more far-field Hindi rooms (WER 49.0) and more meetings with 6–9 speakers (DER 31.6), so DER and Hindi WER rise. Kannada is stable.
- **Kannada:** CER is the fairer metric for agglutinative Kannada; WER overstates its errors.

**Translation (dev):**
- Indic-Translate ≥ IndicTrans2 on CometKiwi quality estimation.
- Translating with **meeting context** (8 turns, speaker-tagged) beats per-utterance translation. CometKiwi +0.01; a blind LLM-judge panel preferred context 47 vs 26 times (p = 0.019).
- Once utterance length is controlled, code-mixing itself shows no effect on quality.

**Meeting intelligence (dev, human transcript, blind review):**

| Prompt | Action items | Wrong | Real tasks found | Inflated commitments |
|---|---|---|---|---|
| v1 | 31 | 42% | 18/19 | 5 |
| **v2 (default)** | 15 | **27%** | 11/19 | 2 |

v2 trades recall for precision. A wrong task with an inflated commitment is the failure this project
targets, so v2 is the default. Automatic instead of human transcripts lose about half of the questions
and disagreements.

**Misinterpretation Guard (dev, blind review of 40 warnings each):** the LLM guard flags 3.6% of
turns, and 68% of its flags point to a real meaning error. The rule baseline flags 8.0% of turns at
35%. Example caught: Kannada "no need to call in advance" translated as "I'll call you in advance".

**Caveats:**
- Reviews of intelligence and guard output were done by a single non-native annotator (an LLM agent with the guidelines). They are indicative; a native-speaker review is planned.
- Translation quality is reference-free (CometKiwi), which is blind to ASR errors.

## Repository layout
```
src/bhashameet/
  cli.py                  `bhashameet` command (prepare-diarbench, split, asr, diarize, translate,
                          intel, guard, run, score-*, serve)
  pipeline.py             `bhashameet run`: one recording through every stage -> JSON + minutes
  config.py store.py schemas.py   Config + experiment hash, stage store, data contracts
  data/                   DiarBench converter, dev/test split
  asr/ diarization/       IndicConformer / Whisper; pyannote
  translation/            IndicTrans2 (isolated env), Indic-Translate (+ meeting context)
  meeting_intelligence/   LLM extraction + Misinterpretation Guard (Qwen3.8-27B), versioned prompts
  guard.py                rule-based guard baseline
  evaluation/             normalization, WER/CER, DER, cpWER, MT QE, bootstrap CIs
  meeting_view.py web.py  Demo UI data layer + API
frontend/index.html       Demo UI (single page)
scripts/ui.sh             Start/stop the demo UI
scripts/run_meeting.sh    Full pipeline on one recording on the 2 freest GPUs
architecture/             Pipeline diagram and design rules
envs/                     Isolated environments (IndicTrans2, COMET)
experiments/              Analyses and the independent stats audit
results/                  JSON results (dev and test splits, analyses)
configs/ data/ tests/     Config, data manifests (no audio), pytest suite
```

## Builds on
- Indic DiarBench — Sarvam AI and AI4Bharat (Interspeech 2026, arXiv:2607.23808)
- *Evaluating Indian-language ASR* — Sarvam AI (LLM-WER, Intent Score, Entity Preservation Score)
- Indic-Translate — Bodhan AI and AI4Bharat (Indic Open Model License). Built with Indic-Translate from Bodhan AI / AI4Bharat.
- IndicTrans2 — AI4Bharat (MIT)
- CometKiwi (Unbabel, CC BY-NC-SA 4.0, research use) for reference-free translation quality
- IndicConformer (AI4Bharat, MIT), pyannote `speaker-diarization-community-1` (CC BY 4.0),
  Qwen3.8-27B (Apache-2.0)
