# Data

Only metadata lives here. Audio and references are written to `$BHASHAMEET_DATA`.

## `manifests/diarbench.jsonl`
One row per clip of **Indic DiarBench** (Hindi + Kannada), built with:
```bash
uv run bhashameet prepare-diarbench --langs hi kn
```
Fields: `sample_id`, `recording_id` (group by this; clips from one recording are not independent),
`lang`, `condition` (`nf` near-field / `ff` far-field / `itw` in-the-wild), `duration_s`,
`num_speakers`, `num_segments`, `dropped_segments`, `codemixed_utt_frac`, `overlap_ratio`,
and the `audio` and `reference` paths, relative to `$BHASHAMEET_DATA`.

Source: [sarvamai/indic-diarbench](https://huggingface.co/datasets/sarvamai/indic-diarbench)
at revision `92877ba`, licensed **CC BY 4.0**. Mehendale et al., *Indic DiarBench: A Multilingual
Joint Diarization and ASR Benchmark for Indian Languages*, Interspeech 2026 (arXiv:2607.23808).
