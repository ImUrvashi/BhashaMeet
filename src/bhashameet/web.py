"""BhashaMeet demo web app: a small read-only JSON API plus a single-page frontend.

    bhashameet serve --port 8765        (needs BHASHAMEET_DATA; no GPU)

Routes
  GET /                              frontend/index.html
  GET /api/meetings                  meetings in the dev split + available pipelines/translators
  GET /api/meeting/{id}?pipeline=&translator=   one meeting, ready for the player
  GET /api/meeting/{id}/minutes.md?pipeline=&translator=   meeting minutes (Markdown)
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
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from bhashameet.data.split import load_split
from bhashameet.meeting_view import (
    TRANSLATORS,
    MeetingView,
    build_minutes,
    clip_metrics,
    ensure_mp3,
    language_mix,
    load_intel,
    load_manifest,
    load_meeting,
    load_warnings,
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
            "english": _mix(r.sample_id)["english_words"],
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
def _mix(sid: str) -> dict:
    return language_mix(sid, Path(os.environ.get("BHASHAMEET_DATA", "workdir")))


@lru_cache(maxsize=64)
def _meeting_payload(sid: str, pipeline: str, translator: str) -> tuple[dict, MeetingView]:
    view = load_meeting(sid, PIPELINE_KEYS[pipeline], translator, _manifest())
    payload = player_payload(view, f"/audio/{sid}.mp3")
    u = view.utterances
    payload |= {
        "id": sid,
        "lang": view.meta["lang"],
        "condition": view.meta["condition"],
        "speakers_actual": int(view.meta["num_speakers"]),
        "metrics": clip_metrics(sid, REPO / "results"),
        "mix": _mix(sid),
        "translated": bool((u.english != "").any()),
    }
    return payload, view


async def meeting(request: Request) -> JSONResponse:
    sid = request.path_params["sid"]
    pipeline = request.query_params.get("pipeline", "system")
    translator = request.query_params.get("translator", "indic-translate-ctx8")
    if sid not in set(_manifest().sample_id):
        raise HTTPException(404, "unknown meeting")
    if pipeline not in PIPELINE_KEYS or translator not in TRANSLATOR_KEYS:
        raise HTTPException(400, "unknown pipeline or translator")
    payload, view = _meeting_payload(sid, pipeline, translator)
    # intel/warnings are read per request (not cached): new runs show up without a restart
    return JSONResponse(payload | {"intel": load_intel(view), "warnings": load_warnings(view)})


async def minutes(request: Request) -> Response:
    sid = request.path_params["sid"]
    pipeline = request.query_params.get("pipeline", "system")
    translator = request.query_params.get("translator", "indic-translate-ctx8")
    if sid not in set(_manifest().sample_id):
        raise HTTPException(404, "unknown meeting")
    if pipeline not in PIPELINE_KEYS or translator not in TRANSLATOR_KEYS:
        raise HTTPException(400, "unknown pipeline or translator")
    _, view = _meeting_payload(sid, pipeline, translator)
    text = build_minutes(view, load_intel(view), load_warnings(view))
    headers = {"Content-Disposition": f'attachment; filename="{sid}-minutes.md"'}
    return Response(text, media_type="text/markdown; charset=utf-8", headers=headers)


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
            Route("/api/meeting/{sid}/minutes.md", minutes),
            Route("/audio/{sid}.mp3", audio),
        ]
    )


app = create_app()
