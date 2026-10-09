# Architecture

```mermaid
flowchart LR
    A[Meeting audio<br/>any format] -->|ffmpeg 16 kHz mono| B[Speaker diarization<br/>pyannote community-1]
    B -->|speaker turns<br/>≤30 s chunks| C[ASR<br/>IndicConformer 600M RNNT]
    C -->|speaker-attributed<br/>transcript| D[Translation to English<br/>Indic-Translate, 8-turn meeting context]
    C --> E
    D --> E[Meeting intelligence<br/>Qwen3.8-27B, local]
    C --> G
    D --> G[Misinterpretation Guard<br/>same LLM, prompt guard.v1]
    E --> F[(RunStore<br/>runs/&lt;config hash&gt;/&lt;meeting&gt;/&lt;stage&gt;.json)]
    G --> F
    B --> F
    C --> F
    D --> F
    F --> W[Web app<br/>Starlette API + single-page UI]
    F --> M[Exports<br/>meeting JSON · minutes.md]
```

## Stages and contracts

| Stage | Model (pinned revision) | Output document (`schemas.py`) |
|---|---|---|
| Diarization | pyannote `speaker-diarization-community-1` | `DiarizationDoc`: speaker turns |
| ASR | AI4Bharat IndicConformer 600M multilingual, RNNT decoding (ONNX) | `TranscriptDoc`: utterances with speaker, time, text |
| Translation | Indic-Translate (Gemma-4 based), blocks of 8 numbered, speaker-tagged turns | `TranslationDoc`: English per utterance |
| Meeting intelligence | Qwen3.8-27B, bf16 on 2 GPUs, greedy, versioned prompt | `MeetingIntelDoc`: summary, decisions, action items (owner, deadline, commitment strength), questions, disagreements; each item cites its source turns |
| Misinterpretation Guard | same LLM, prompt `guard.v1` | `GuardDoc`: turns where the English changes negation, hedge, number, date or person |

Every original sentence is kept next to its translation. The LLM reads both and is told to trust
the original.

## Design rules

- **One store, content-addressed by config.** Each stage writes `runs/<hash>/<meeting>/<stage>.json`.
  The hash covers the models and options of that stage and of all stages before it
  (`Config.upstream()`), so changing the translator never reuses a stale intelligence result, and a
  re-run skips finished work.
- **Gold or system input.** Every stage can read the human reference (oracle) or the previous system
  stage. This is how the evaluation measures where meaning is lost.
- **Local models only.** No API calls; isolated environments for tools that need older
  `transformers` (IndicTrans2, COMET).
- **The web app needs no GPU.** It reads stored outputs. Uploads run `scripts/run_meeting.sh` on the
  GPU node (over ssh from the head node) and appear in the library when finished.

## Entry points

```bash
bhashameet run meeting.wav --lang hi     # one recording, all stages -> JSON + minutes.md
./scripts/run_meeting.sh meeting.wav --lang hi   # same, picks the 2 freest GPUs (ssh to the GPU node)
./scripts/ui.sh                          # web app
bhashameet diarize|asr|translate|intel|guard --split dev   # batch stages on DiarBench
bhashameet score-asr|score-diar|score-sa|score-mt --split dev   # evaluation
```
