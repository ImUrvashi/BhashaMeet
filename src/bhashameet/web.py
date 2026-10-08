"""BhashaMeet demo web app: a small read-only JSON API plus a single-page frontend.

    bhashameet serve --port 8765        (needs BHASHAMEET_DATA; no GPU)

Routes
  GET /                              frontend/index.html
  GET /api/meetings                  meetings in the dev split + available pipelines/translators
  GET /api/meeting/{id}?pipeline=&translator=   one meeting, ready for the player
  GET /audio/{id}.mp3                cached MP3 (HTTP range requests, so the player can seek)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from bhashameet.data.split import load_split
from bhashameet.meeting_view import (
    TRANSLATORS,
    clip_metrics,
    ensure_mp3,
    load_manifest,
    load_meeting,
    player_payload,
)

REPO = Path(__file__).resolve().parents[2]
INDEX = REPO / "frontend" / "index.html"
PIPELINE_KEYS = {"system": "System: pyannote + IndicConformer", "gold": "Gold transcript (oracle)"}
TRANSLATOR_KEYS = {v: k for k, v in TRANSLATORS.items()}  # model name -> label


@lru_cache(maxsize=1)
def _manifest() -> pd.DataFrame:
    m = load_manifest(REPO / "data/manifests/diarbench.jsonl")
    dev = set(load_split(REPO / "data/manifests/diarbench_split.json")["dev"])
    return m[m.sample_id.isin(dev)].sort_values("sample_id").reset_index(drop=True)


def _audio_cache() -> Path:
    return Path(os.environ.get("BHASHAMEET_DATA", "workdir")) / "cache" / "audio_mp3"


async def index(_: Request) -> FileResponse:
    return FileResponse(INDEX, media_type="text/html")


async def meetings(_: Request) -> JSONResponse:
    m = _manifest()
    items = [
        {
            "id": r.sample_id,
            "lang": r.lang,
            "condition": r.condition,
            "duration": round(r.duration_s, 1),
            "speakers": int(r.num_speakers),
            "codemixed": round(float(r.codemixed_utt_frac), 3),
        }
        for r in m.itertuples()
    ]
    return JSONResponse(
        {
            "meetings": items,
            "pipelines": [{"key": k, "label": v} for k, v in PIPELINE_KEYS.items()],
            "translators": [{"key": v, "label": k} for k, v in TRANSLATORS.items()],
        }
    )


@lru_cache(maxsize=128)
def _gold_mix(sid: str) -> float:
    """Share of words in code-mixed turns, from the human transcript (the only one labelled:
    the ASR writes English words in Indic script, so system output can't be split)."""
    u = load_meeting(sid, PIPELINE_KEYS["gold"], "indic-translate", _manifest()).utterances
    words = u.original.str.split().str.len()
    return round(float(words[u.lang.str.contains("-")].sum() / max(words.sum(), 1)), 3)


@lru_cache(maxsize=64)
def _meeting_payload(sid: str, pipeline: str, translator: str) -> dict:
    view = load_meeting(sid, PIPELINE_KEYS[pipeline], translator, _manifest())
    payload = player_payload(view, f"/audio/{sid}.mp3")
    u = view.utterances
    payload |= {
        "id": sid,
        "lang": view.meta["lang"],
        "condition": view.meta["condition"],
        "speakers_actual": int(view.meta["num_speakers"]),
        "metrics": clip_metrics(sid, REPO / "results"),
        "mix": {"mixed": _gold_mix(sid), "source": "human transcript"},
        "translated": bool((u.english != "").any()),
    }
    return payload


async def meeting(request: Request) -> JSONResponse:
    sid = request.path_params["sid"]
    pipeline = request.query_params.get("pipeline", "system")
    translator = request.query_params.get("translator", "indic-translate-ctx8")
    if sid not in set(_manifest().sample_id):
        raise HTTPException(404, "unknown meeting")
    if pipeline not in PIPELINE_KEYS or translator not in TRANSLATOR_KEYS:
        raise HTTPException(400, "unknown pipeline or translator")
    return JSONResponse(_meeting_payload(sid, pipeline, translator))


async def audio(request: Request) -> FileResponse:
    sid = request.path_params["sid"]
    rows = _manifest().set_index("sample_id")
    if sid not in rows.index:
        raise HTTPException(404, "unknown meeting")
    wav = Path(os.environ.get("BHASHAMEET_DATA", "workdir")) / rows.loc[sid, "audio"]
    return FileResponse(ensure_mp3(wav, _audio_cache()), media_type="audio/mpeg")


def create_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/meetings", meetings),
            Route("/api/meeting/{sid}", meeting),
            Route("/audio/{sid}.mp3", audio),
        ]
    )


app = create_app()
