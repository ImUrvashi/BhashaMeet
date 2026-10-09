import os
from pathlib import Path

import pytest

DATA = Path(os.environ.get("BHASHAMEET_DATA", "/data/urvashib/bhashameet"))
pytestmark = pytest.mark.skipif(
    not (DATA / "runs").exists(), reason="pipeline outputs not available"
)


@pytest.fixture(scope="module")
def client():
    os.environ.setdefault("BHASHAMEET_DATA", str(DATA))
    from starlette.testclient import TestClient

    from bhashameet.web import app

    return TestClient(app)


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "BhashaMeet" in r.text
    assert "text/html" in r.headers["content-type"]


def test_meetings_list(client):
    j = client.get("/api/meetings").json()
    assert len(j["meetings"]) == 36
    assert {p["key"] for p in j["pipelines"]} == {"system", "gold"}
    assert "indic-translate-ctx8" in {t["key"] for t in j["translators"]}


@pytest.mark.parametrize("pipeline", ["system", "gold"])
def test_meeting_payload(client, pipeline):
    j = client.get(f"/api/meeting/hindi_036?pipeline={pipeline}&translator=indic-translate").json()
    assert j["id"] == "hindi_036" and j["audio"] == "/audio/hindi_036.mp3"
    assert len(j["utts"]) > 10 and j["translated"]
    assert 0 <= j["mix"]["english_words"] <= j["mix"]["turns_with_english"] <= 1
    assert "DER" in j["metrics"]


def test_bad_requests(client):
    assert client.get("/api/meeting/nope").status_code == 404
    assert client.get("/api/meeting/hindi_036?pipeline=x").status_code == 400
    assert client.get("/audio/nope.mp3").status_code == 404


def test_audio_supports_range_requests(client):
    r = client.get("/audio/hindi_036.mp3", headers={"Range": "bytes=0-1023"})
    assert r.status_code == 206 and len(r.content) == 1024
    assert r.headers["content-type"] == "audio/mpeg"


def test_meeting_has_intel_and_warnings_keys(client):
    j = client.get("/api/meeting/hindi_036?pipeline=gold").json()
    assert "intel" in j and "warnings" in j


def test_minutes_download(client):
    r = client.get("/api/meeting/hindi_036/minutes.md?pipeline=gold")
    assert r.status_code == 200 and r.text.startswith("# Meeting minutes — hindi_036")
    assert "text/markdown" in r.headers["content-type"]
    assert "attachment" in r.headers["content-disposition"]
    assert client.get("/api/meeting/nope/minutes.md").status_code == 404
