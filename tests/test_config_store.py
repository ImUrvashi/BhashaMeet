from pathlib import Path

import pytest

from bhashameet.config import load_config
from bhashameet.schemas import TranscriptDoc, Utterance
from bhashameet.store import RunStore

DEFAULT = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_default_config_loads(monkeypatch):
    monkeypatch.setenv("BHASHAMEET_DATA", "/tmp/bm")
    cfg = load_config(DEFAULT)
    assert cfg.languages == ["hi", "kn", "en"]
    assert cfg.paths.runs_dir == Path("/tmp/bm/runs")


def test_env_default_when_unset(monkeypatch):
    monkeypatch.delenv("BHASHAMEET_DATA", raising=False)
    assert load_config(DEFAULT).paths.data_root == Path("./workdir")


def test_override_changes_hash():
    base = load_config(DEFAULT)
    other = load_config(DEFAULT, ["models.asr=indicconformer"])
    assert other.models.asr == "indicconformer"
    assert other.hash() != base.hash()


def test_paths_do_not_change_hash():
    a = load_config(DEFAULT, ["paths.runs_dir=/a"])
    b = load_config(DEFAULT, ["paths.runs_dir=/b"])
    assert a.hash() == b.hash()


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        load_config(DEFAULT, ["models.asrr=x"])


def test_store_roundtrip(tmp_path):
    store = RunStore(tmp_path, "abc123")
    doc = TranscriptDoc(
        meeting_id="m1",
        config_hash="abc123",
        utterances=[Utterance(utt_id="u1", speaker="S1", start=0, end=1, lang="kn", text="ಸರಿ")],
    )
    path = store.write(doc)
    assert path == tmp_path / "abc123" / "m1" / "asr.json"
    assert store.exists("m1", "asr")
    assert store.read("m1", TranscriptDoc) == doc
    assert not list(path.parent.glob("*.tmp"))


def test_store_rejects_hash_mismatch(tmp_path):
    doc = TranscriptDoc(meeting_id="m1", config_hash="other", utterances=[])
    with pytest.raises(ValueError, match="hash"):
        RunStore(tmp_path, "abc123").write(doc)
