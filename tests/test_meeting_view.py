import os
from pathlib import Path

import pandas as pd
import pytest

from bhashameet.meeting_view import (
    MeetingView,
    _speaker_names,
    build_minutes,
    clip_metrics,
    ensure_mp3,
    load_manifest,
    load_meeting,
    player_payload,
)

DATA = Path(os.environ.get("BHASHAMEET_DATA", "/data/urvashib/bhashameet"))


def test_speaker_names_by_first_appearance():
    names = _speaker_names(pd.Series(["SPEAKER_05", "Speaker D", "SPEAKER_05", "x"]))
    assert names == {"SPEAKER_05": "S1", "Speaker D": "S2", "x": "S3"}


@pytest.mark.skipif(not (DATA / "runs").exists(), reason="pipeline outputs not available")
@pytest.mark.parametrize(
    "pipeline", ["System: pyannote + IndicConformer", "Gold transcript (oracle)"]
)
def test_load_meeting_joins_translation(monkeypatch, pipeline):
    monkeypatch.setenv("BHASHAMEET_DATA", str(DATA))
    view = load_meeting("hindi_036", pipeline, "indic-translate-ctx8", load_manifest())
    u = view.utterances
    assert len(u) > 10 and u.start.is_monotonic_increasing
    assert (u.english != "").mean() > 0.95  # translations joined by utt_id
    assert set(u.speaker) <= set(view.turns.speaker) | {f"S{i}" for i in range(1, 20)}
    assert all(s.startswith("S") for s in u.speaker)
    assert view.audio.exists()


def test_clip_metrics_reads_results():
    m = clip_metrics("hindi_036")
    if m:  # results present in the repo
        assert 0 <= m["DER"] <= 1.5 and 0 <= m["cpWER"] <= 2


def _view():
    utts = pd.DataFrame(
        {
            "utt_id": ["u0", "u1"],
            "speaker": ["S1", "S2"],
            "start": [0.0, 2.0],
            "end": [2.0, 2.1],
            "lang": ["hi", "hi-en"],
            "original": ["हाँ", "</script><b>x"],
            "english": ["yes", ""],
        }
    )
    turns = pd.DataFrame({"speaker": ["S1", "S2"], "start": [0.0, 2.0], "end": [2.0, 4.0]})
    return MeetingView("m", {"duration_s": 4.0}, utts, turns, Path("m.wav"), {"a": "S1"})


def test_player_payload_shape():
    p = player_payload(_view(), "/app/static/audio/m.mp3")
    assert p["speakers"] == ["S1", "S2"] and p["talk"] == {"S1": 50, "S2": 50}
    assert p["utts"][1]["b"] == pytest.approx(2.3)  # very short turn stretched to 0.3 s
    assert p["duration"] == 4.0 and len(p["turns"]) == 2


@pytest.mark.skipif(not (DATA / "runs").exists(), reason="pipeline outputs not available")
def test_ensure_mp3_is_cached(tmp_path):
    wav = DATA / "datasets/indic-diarbench/audio/hindi_001.wav"
    first = ensure_mp3(wav, tmp_path)
    mtime = first.stat().st_mtime
    assert first.suffix == ".mp3" and first.stat().st_size > 10_000
    assert ensure_mp3(wav, tmp_path).stat().st_mtime == mtime  # not re-encoded


def test_language_mix_counts_english_words_not_whole_turns(tmp_path):
    from bhashameet.data.diarbench import REFERENCE_ID
    from bhashameet.meeting_view import language_mix
    from bhashameet.schemas import TranscriptDoc, Utterance
    from bhashameet.store import RunStore

    def u(i, text, lang):
        return Utterance(utt_id=f"m_{i}", speaker="A", start=i, end=i + 1, lang=lang, text=text)

    doc = TranscriptDoc(
        meeting_id="m",
        config_hash=REFERENCE_ID,
        utterances=[
            u(0, "हम कल मीटिंग(meeting) में बात करेंगे", "hi-en"),  # 1 English word of 6
            u(1, "ठीक है", "hi"),
        ],
    )
    RunStore(tmp_path / "references", REFERENCE_ID).write(doc)
    mix = language_mix("m", tmp_path)
    assert mix["english_words"] == pytest.approx(1 / 8, abs=1e-3)  # not 6/8 (whole turn)
    assert mix["turns_with_english"] == pytest.approx(0.5)


def test_build_minutes_sections_and_timestamps():
    view = _view()
    view.meta.update(lang="hi")
    view.pipeline = "Gold transcript (oracle)"
    intel = {
        "model": "qwen3.8-27b",
        "summary": ["Budget discussed."],
        "decisions": [{"text": "Ship v2", "ids": ["u1"], "for": ["S1"], "against": []}],
        "actions": [
            {
                "owner": None,
                "text": "Call vendor",
                "deadline": "Friday",
                "strength": "hedged",
                "ids": ["u0"],
            }
        ],
        "questions": [],
        "disagreements": [],
    }
    warnings = [{"id": "u1", "kind": "negation", "message": "Original: not — English: yes"}]
    md = build_minutes(view, intel, warnings)
    assert md.startswith("# Meeting minutes — m")
    assert "- Ship v2 (for: S1) _(at 00:02)_" in md
    assert "- [ ] **Owner unclear:** Call vendor — due Friday · _hedged_ _(at 00:00)_" in md
    assert "_No questions._" in md and "## Translation warnings" in md
    assert "has not been extracted" in build_minutes(view, None, None)
