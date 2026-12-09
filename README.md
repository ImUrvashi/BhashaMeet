# BhashaMeet

![BhashaMeet: Hindi meeting with speaker timeline, bilingual transcript and per-meeting DER/cpWER](assets/ui.png)

Speaker-aware meeting transcription, translation and minutes for Indian-language meetings (Hindi, Kannada, English and code-mixed speech).

Given a meeting recording, BhashaMeet works out who spoke when, transcribes each turn, translates it to English using the surrounding conversation, and produces meeting minutes: a summary, decisions, action items (with owner and how firm the commitment is), open questions and disagreements. Every extracted item links back to the turns it came from. A separate check flags turns where the English translation may have changed a negation, hedge, number, date or name.

## What we did

- **Pipeline:** pyannote community-1 (diarization) → IndicConformer 600M (ASR) → Indic-Translate with 8 turns of speaker-tagged context → Qwen3.8-27B (minutes and translation check). Everything runs locally; each stage's output is cached by config hash.
- **Translation check:** flags turns whose English may contradict the original. Caught, for example, a Kannada "no need to call in advance" translated as "I'll call you in advance".
- **Web app:** meeting library, recording upload, synced audio with a speaker timeline, bilingual transcript with warning chips, minutes view and Markdown export.
- **Evaluation:** on Indic DiarBench (Hindi, Kannada), split by recording into dev (36 clips, 4.2 h, used for all design choices) and test (147 clips, 15 h, run once at the end).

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

- Test is harder than dev: more far-field Hindi rooms (WER 49.0) and more meetings with 6–9 speakers (DER 31.6). Kannada stays stable. For Kannada, CER is the fairer number since WER overcounts errors in agglutinative words.
- Translating with meeting context beats translating each turn alone (CometKiwi +0.01; preferred 47 vs 26 in a blind pairwise comparison, p = 0.019). Code-mixing has no measurable effect on quality once turn length is controlled.
- Minutes (dev, reference transcript): the default prompt (v2) produces fewer action items than v1 but with fewer errors, 27% wrong vs 42%, and fewer inflated commitments (2 vs 5), at the cost of recall (11/19 real tasks vs 18/19). On automatic transcripts about half of the questions and disagreements are lost.
- Translation check (dev): flags 3.6% of turns, and 68% of flags are real meaning errors. A rule-based baseline flags 8.0% of turns at 35% precision.

## Limitations

- Kannada ASR is still weak (WER ~59), and Hindi degrades badly in far-field rooms. Errors here propagate to everything downstream.
- Diarization struggles with larger meetings (6+ speakers).
- Translation quality is measured reference-free (CometKiwi), which cannot see ASR errors.
- Reviews of the minutes and translation check were done by a single non-native reviewer, LLM-assisted, following written guidelines, on dev only. Treat those numbers as indicative.
- Only Hindi and Kannada are evaluated. The LLM stage needs two 48 GB GPUs.

## Future work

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
```

IndicTrans2 and COMET run in separate environments, see [envs/README.md](envs/README.md). Pipeline design is in [architecture/README.md](architecture/README.md).

## License

Code is MIT ([LICENSE](LICENSE)). Uses, under their own licenses: Indic DiarBench (Sarvam AI, AI4Bharat; CC BY 4.0), IndicConformer and IndicTrans2 (AI4Bharat; MIT), Indic-Translate (Bodhan AI, AI4Bharat; own license), pyannote community-1 (CC BY 4.0), Qwen3.8-27B (Apache-2.0), CometKiwi (Unbabel; CC BY-NC-SA 4.0, evaluation only).
