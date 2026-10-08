import os
from pathlib import Path

import pandas as pd
import pytest

from bhashameet.meeting_view import _speaker_names, clip_metrics, load_manifest, load_meeting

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


@pytest.mark.skipif(not (DATA / "runs").exists(), reason="pipeline outputs not available")
def test_app_renders_every_combination(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("BHASHAMEET_DATA", str(DATA))
    app = Path(__file__).parents[1] / "frontend" / "app.py"
    monkeypatch.chdir(app.parents[1])  # the app reads data/manifests relative to the repo
    at = AppTest.from_file(str(app), default_timeout=120).run()
    assert not at.exception
    for pipeline in at.radio[1].options:
        for translator in at.radio[2].options:
            at.radio[1].set_value(pipeline)
            at.radio[2].set_value(translator).run()
            assert not at.exception, (pipeline, translator)
            assert any("turns" in c.value for c in at.caption)
