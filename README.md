# BhashaMeet

![BhashaMeet: Hindi meeting with speaker timeline, bilingual transcript and per-meeting DER/cpWER](assets/ui.png)

Speaker-aware meeting transcription, translation and minutes for Indian-language meetings (Hindi, Kannada, English and code-mixed speech). Runs fully locally on open models.

Given a recording, BhashaMeet works out who spoke when, transcribes each turn, translates it to English using the surrounding conversation, and writes minutes: a summary, decisions, action items (with owner and how firm the commitment is), open questions and disagreements. Every item links back to the turns it came from, and a separate check flags turns where the English may have flipped a negation, hedge, number, date or name.

**On a held-out 15 h test set:** DER 22.7, cpWER 46.4, Kannada CER 31.9.

## What I built

This is a solo project: I designed and built the pipeline, the evaluation and the web app.

- **Pipeline:** pyannote community-1 (diarization) → IndicConformer 600M (ASR) → Indic-Translate with 8 turns of speaker-tagged context → Qwen3.8-27B (minutes and translation check). Every model is pinned to an exact version, and each stage's output is cached by config hash, so reruns are reproducible and different settings never overwrite each other.
- **Translation check:** flags turns whose English may contradict the original. For example, it caught a Kannada "no need to call in advance" translated as "I'll call you in advance".
- **Web app:** meeting library, recording upload, synced audio with a speaker timeline, bilingual transcript with warning chips, minutes view and Markdown export.
- **Evaluation:** on Indic DiarBench (Hindi, Kannada), split by recording into dev (36 clips, 4.2 h) and test (147 clips, 15 h). I made every design choice on dev and ran test once at the end. Baselines: Whisper large-v3, IndicTrans2, per-turn translation and a rule-based translation check. An [audit script](experiments/audit_stats.py) recomputes the reported numbers with independently written metric code.

## Results

Corpus-level scores with 95% bootstrap CIs over recordings. Full results are in [results/](results/).

| Stage | Metric | Dev | Test |
|---|---|---|---|
| ASR on reference segments | WER hi | 28.2 [21.4, 37.6] | 38.2 [28.0, 48.2] |
| | WER kn | 59.7 [49.3, 66.5] | 58.8 [52.9, 64.0] |
| | CER kn | 30.6 [22.4, 36.5] | 31.9 [25.3, 37.3] |
| Diarization (speaker count not given) | DER | 16.7 [11.4, 22.6] | 22.7 [18.0, 27.0] |
| Diarization → ASR | cpWER | 42.2 [32.9, 54.0] | 46.4 [41.3, 51.9] |
| Translation of reference transcript | CometKiwi ↑ | 0.738 [0.717, 0.766] | 0.762 [0.748, 0.774] |
| Translation of automatic transcript | CometKiwi ↑ | 0.723 [0.709, 0.738] | 0.731 [0.722, 0.739] |

What I found:

- **Test is harder than dev:** more far-field Hindi rooms (WER 49.0) and more meetings with 6–9 speakers (DER 31.6). Kannada stays stable; for Kannada, CER is the fairer number since WER overcounts errors in agglutinative words.
- **Meeting context helps translation:** CometKiwi +0.01, and a blind panel of three LLM judges preferred the context version 47 vs 26 (p = 0.019). Code-mixing has no measurable effect once turn length is controlled.
- **Minutes (dev, reference transcript):** the default prompt (v2) produces fewer action items than v1 but fewer are wrong (27% vs 42%) and fewer inflate a commitment (2 vs 5), at the cost of recall (11/19 real tasks vs 18/19). On automatic transcripts about half of the questions and disagreements are lost.
- **Translation check (dev):** flags 3.6% of turns, and 68% of its flags are real meaning errors. A rule-based baseline flags 8.0% of turns at 35% precision.

## Limitations

- Kannada ASR is still weak (WER ~59), and Hindi degrades badly in far-field rooms. These errors propagate to everything downstream.
- Diarization struggles with larger meetings (6+ speakers).
- Translation quality is measured reference-free (CometKiwi), which cannot see ASR errors.
- The minutes and translation-check numbers come from an LLM annotator following written guidelines, on dev only, with no native-speaker review yet. Treat them as indicative.
- Only Hindi and Kannada are evaluated. The LLM stage needs two 48 GB GPUs.

## Next steps

- Native-speaker annotation of minutes and translation warnings, and a reference-based translation test set.
- Trace where commitments, hedges, negations and disagreements get lost across diarization → ASR → translation → minutes, and whether standard metrics notice.
- Better far-field ASR and diarization for large meetings.
- More languages and a smaller LLM for the minutes stage.

## Running it

Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. Five of the models are gated on Hugging Face: accept their terms once on each model page ([pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1), [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual), [Indic-Translate](https://huggingface.co/bodhan-ai/indic-translate), and for the baselines [IndicTrans2](https://huggingface.co/ai4bharat/indictrans2-indic-en-1B) and [CometKiwi](https://huggingface.co/Unbabel/wmt22-cometkiwi-da)), then log in.

```bash
uv sync
echo 'BHASHAMEET_DATA=/path/to/data' > .env
HF_HOME=/path/to/data/hf_cache uv run hf auth login   # read token; the scripts look here
./scripts/ui.sh                                  # web app on port 8765
./scripts/run_meeting.sh meeting.mp3 --lang hi   # full pipeline on one recording
uv run pytest -q                                 # tests (data-dependent ones skip without data)
```

IndicTrans2 and COMET run in separate environments, see [envs/README.md](envs/README.md). Pipeline design is in [architecture/README.md](architecture/README.md).

## License

Code is MIT ([LICENSE](LICENSE)). Uses, under their own licenses: Indic DiarBench (Sarvam AI, AI4Bharat; CC BY 4.0), IndicConformer and IndicTrans2 (AI4Bharat; MIT), Indic-Translate (Bodhan AI, AI4Bharat; own license), pyannote community-1 (CC BY 4.0), Qwen3.8-27B (Apache-2.0), CometKiwi (Unbabel; CC BY-NC-SA 4.0, evaluation only).
