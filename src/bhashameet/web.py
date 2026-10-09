"""BhashaMeet demo web app: a small JSON API plus a single-page frontend.

    bhashameet serve --port 8765        (needs BHASHAMEET_DATA; no GPU)

Uploads run `scripts/run_meeting.sh` in the background (on the GPU host over ssh when this machine
has no GPU), one at a time; a finished upload is listed with the dev meetings (system pipeline).

Routes
  GET /                              frontend/index.html
  GET /api/meetings                  meetings in the dev split + available pipelines/translators
  GET /api/meeting/{id}?pipeline=&translator=   one meeting, ready for the player
  GET /api/meeting/{id}/minutes.md?pipeline=&translator=   meeting minutes (Markdown)
  POST /api/upload  (multipart: file, lang)   start the full pipeline on a new recording
  GET /api/jobs                      upload jobs with status (running / done / failed) and stage
  GET /audio/{id}.mp3                cached MP3 (HTTP range requests, so the player can seek)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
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
from bhashameet.pipeline import read_uploads, upload_id

REPO = Path(__file__).resolve().parents[2]
INDEX = REPO / "frontend" / "index.html"
PIPELINE_KEYS = {"system": "System: pyannote + IndicConformer", "gold": "Gold transcript (oracle)"}
TRANSLATOR_KEYS = {v: k for k, v in TRANSLATORS.items()}  # model name -> label


@lru_cache(maxsize=1)
def _manifest() -> pd.DataFrame:
    m = load_manifest(REPO / "data/manifests/diarbench.jsonl")
    dev = set(load_split(REPO / "data/manifests/diarbench_split.json")["dev"])
    return m[m.sample_id.isin(dev)].sort_values("sample_id").reset_index(drop=True)


def _data() -> Path:
    return Path(os.environ.get("BHASHAMEET_DATA", "workdir"))


def _audio_cache() -> Path:
    return _data() / "cache" / "audio_mp3"


# ---- uploads ---------------------------------------------------------------------------------
UPLOAD_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm", ".mp4", ".aac"}
MAX_UPLOAD_MB = 1024
RUN_SCRIPT = REPO / "scripts" / "run_meeting.sh"
_procs: dict[str, subprocess.Popen] = {}  # jobs started by this server process


def _jobs_dir() -> Path:
    return _data() / "uploads" / "jobs"


def _finished(sid: str) -> bool:
    return (_data() / "uploads" / "out" / f"{sid}.json").exists()


def _uploads() -> pd.DataFrame:
    rows = [r for r in read_uploads(_data()) if _finished(r["sample_id"])]
    return pd.DataFrame(rows)


def _catalog() -> pd.DataFrame:
    """Dev meetings plus finished uploads (re-read each call: uploads appear without restart)."""
    up = _uploads()
    return pd.concat([_manifest(), up], ignore_index=True) if len(up) else _manifest()


def _is_upload(sid: str) -> bool:
    return sid.startswith("upload_")


def _job_status(meta: dict) -> dict:
    sid = meta["id"]
    log = _jobs_dir() / f"{sid}.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    stages = re.findall(r"^\[run\] (.+?) \.\.\.$", text, re.M)
    proc = _procs.get(sid)
    if _finished(sid):
        status = "done"
    elif proc is not None:
        status = "running" if proc.poll() is None else "failed"
    else:  # started by an earlier server process: running only if its pid is alive
        try:
            os.kill(meta["pid"], 0)
            status = "running"
        except OSError:
            status = "failed"
    out = {k: meta[k] for k in ("id", "file", "lang", "started")}
    out |= {"status": status, "stage": stages[-1] if stages else "starting"}
    if status == "failed":
        out["error"] = "\n".join(text.strip().splitlines()[-6:])
    return out


def _all_jobs() -> list[dict]:
    metas = [json.loads(p.read_text()) for p in sorted(_jobs_dir().glob("*.json"))]
    return sorted((_job_status(m) for m in metas), key=lambda j: -j["started"])


async def jobs(_: Request) -> JSONResponse:
    return JSONResponse({"jobs": _all_jobs()})


async def upload(request: Request) -> JSONResponse:
    if any(j["status"] == "running" for j in _all_jobs()):
        raise HTTPException(409, "another recording is still being processed; try again later")
    async with request.form(max_files=1, max_fields=4) as form:
        file, lang = form.get("file"), str(form.get("lang", ""))
        if lang not in ("hi", "kn"):
            raise HTTPException(400, "lang must be hi or kn")
        if file is None or not hasattr(file, "filename") or not file.filename:
            raise HTTPException(400, "no file")
        ext = Path(file.filename).suffix.lower()
        if ext not in UPLOAD_EXT:
            raise HTTPException(400, f"unsupported file type {ext or '(none)'}")
        if file.size is not None and file.size > MAX_UPLOAD_MB * 2**20:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
        base = upload_id(Path(file.filename))
        taken = set(_catalog().sample_id) | {p.stem for p in _jobs_dir().glob("*.json")}
        sid, k = base, 2
        while sid in taken:
            sid, k = f"{base}_{k}", k + 1
        incoming = _data() / "uploads" / "incoming"
        incoming.mkdir(parents=True, exist_ok=True)
        src = incoming / f"{sid}{ext}"
        with src.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        name = Path(file.filename).name
    _jobs_dir().mkdir(parents=True, exist_ok=True)
    cmd = ["bash", str(RUN_SCRIPT), str(src), "--lang", lang, "--id", sid]
    with (_jobs_dir() / f"{sid}.log").open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    _procs[sid] = proc
    meta = {"id": sid, "file": name, "lang": lang, "started": time.time(), "pid": proc.pid}
    (_jobs_dir() / f"{sid}.json").write_text(json.dumps(meta))
    return JSONResponse(_job_status(meta), status_code=202)


async def index(_: Request) -> FileResponse:
    return FileResponse(INDEX, media_type="text/html")


async def meetings(_: Request) -> JSONResponse:
    m = _catalog()
    items = [
        {
            "id": r.sample_id,
            "lang": r.lang,
            "condition": r.condition,
            "duration": round(r.duration_s, 1),
            "speakers": None if _is_upload(r.sample_id) else int(r.num_speakers),
            "english": None if _is_upload(r.sample_id) else _mix(r.sample_id)["english_words"],
            "upload": _is_upload(r.sample_id),
            "file": getattr(r, "source", None) if _is_upload(r.sample_id) else None,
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
    return language_mix(sid, _data())


@lru_cache(maxsize=64)
def _meeting_payload(sid: str, pipeline: str, translator: str) -> tuple[dict, MeetingView]:
    view = load_meeting(sid, PIPELINE_KEYS[pipeline], translator, _catalog())
    payload = player_payload(view, f"/audio/{sid}.mp3")
    u = view.utterances
    up = _is_upload(sid)  # no human reference: no speaker count, metrics or language mix
    payload |= {
        "id": sid,
        "lang": view.meta["lang"],
        "condition": view.meta["condition"],
        "speakers_actual": None if up else int(view.meta["num_speakers"]),
        "metrics": {} if up else clip_metrics(sid, REPO / "results"),
        "mix": None if up else _mix(sid),
        "translated": bool((u.english != "").any()),
        "upload": up,
    }
    return payload, view


def _check(sid: str, pipeline: str, translator: str) -> None:
    if sid not in set(_catalog().sample_id):
        raise HTTPException(404, "unknown meeting")
    if pipeline not in PIPELINE_KEYS or translator not in TRANSLATOR_KEYS:
        raise HTTPException(400, "unknown pipeline or translator")
    if _is_upload(sid) and (pipeline != "system" or translator != "indic-translate-ctx8"):
        raise HTTPException(400, "uploads have only the automatic transcript and ctx8 translation")


async def meeting(request: Request) -> JSONResponse:
    sid = request.path_params["sid"]
    pipeline = request.query_params.get("pipeline", "system")
    translator = request.query_params.get("translator", "indic-translate-ctx8")
    _check(sid, pipeline, translator)
    payload, view = _meeting_payload(sid, pipeline, translator)
    # intel/warnings are read per request (not cached): new runs show up without a restart
    return JSONResponse(payload | {"intel": load_intel(view), "warnings": load_warnings(view)})


async def minutes(request: Request) -> Response:
    sid = request.path_params["sid"]
    pipeline = request.query_params.get("pipeline", "system")
    translator = request.query_params.get("translator", "indic-translate-ctx8")
    _check(sid, pipeline, translator)
    _, view = _meeting_payload(sid, pipeline, translator)
    text = build_minutes(view, load_intel(view), load_warnings(view))
    headers = {"Content-Disposition": f'attachment; filename="{sid}-minutes.md"'}
    return Response(text, media_type="text/markdown; charset=utf-8", headers=headers)


async def audio(request: Request) -> FileResponse:
    sid = request.path_params["sid"]
    rows = _catalog().set_index("sample_id")
    if sid not in rows.index:
        raise HTTPException(404, "unknown meeting")
    wav = _data() / rows.loc[sid, "audio"]
    return FileResponse(ensure_mp3(wav, _audio_cache()), media_type="audio/mpeg")


def create_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/meetings", meetings),
            Route("/api/meeting/{sid}", meeting),
            Route("/api/meeting/{sid}/minutes.md", minutes),
            Route("/api/upload", upload, methods=["POST"]),
            Route("/api/jobs", jobs),
            Route("/audio/{sid}.mp3", audio),
        ]
    )


app = create_app()
