# Isolated environments

Two tools pin `transformers<5`, which conflicts with the main project (transformers 5).
They run as separate Python environments that exchange JSONL files with the main code.

| Env | Used by | Why isolated |
|---|---|---|
| `indictrans2` | `bhashameet/translation/indictrans2_worker.py` | IndicTransToolkit 1.1.1 and IndicTrans2's remote code need transformers 4.x |
| `comet` | `bhashameet/evaluation/comet_worker.py` | unbabel-comet pins transformers<5 and torchmetrics<0.11 |

Build (torch from the PyTorch CUDA 12.6 index, everything else from PyPI):
```bash
E=$BHASHAMEET_DATA/envs/indictrans2     # or .../envs/comet with comet.txt
uv venv --python 3.11 $E
grep -v '^torch==' envs/indictrans2.txt > /tmp/rest.txt
VIRTUAL_ENV=$E uv pip install --no-deps -r /tmp/rest.txt
VIRTUAL_ENV=$E uv pip install --no-deps "torch==2.11.0+cu126" --index https://download.pytorch.org/whl/cu126
```
`*.in` are the inputs and `*.txt` the locked versions (`uv pip compile`).
Override the env locations with `BHASHAMEET_IT2_PYTHON` / `BHASHAMEET_COMET_PYTHON`.
