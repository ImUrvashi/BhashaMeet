import pandas as pd
import pytest

from bhashameet.evaluation.sa_metrics import aggregate, score_clip_formats
from bhashameet.schemas import Utterance


def utt(i, spk, start, end, text):
    return Utterance(utt_id=f"u{i}", speaker=spk, start=start, end=end, lang="hi", text=text)


REF = [utt(0, "A", 0, 2, "हम कल करेंगे"), utt(1, "B", 2, 4, "ठीक है")]
FORMATS = {"native": lambda u: u.text}


def scores(hyp):
    return {r["ref_format"]: r for r in score_clip_formats(REF, hyp, "m", FORMATS)}


def test_perfect_with_renamed_speakers():
    r = scores([utt(0, "x", 0, 2, "हम कल करेंगे"), utt(1, "y", 2, 4, "ठीक है")])["min"]
    assert (r["cp_errors"], r["orc_errors"], r["tcp_errors"], r["ref_words"]) == (0, 0, 0, 5)


def test_wrong_speaker_costs_cpwer_not_orcwer():
    # all words right, but B's words attributed to A's hypothesis speaker
    r = scores([utt(0, "x", 0, 4, "हम कल करेंगे ठीक है")])["min"]
    assert r["orc_errors"] == 0
    assert r["cp_errors"] == 4  # "ठीक है": 2 deletions from B + 2 insertions on A


def test_empty_hypothesis_is_all_deletions():
    r = scores([])["min"]
    assert r["cp_errors"] == 5


def test_min_picks_better_format():
    fmts = {"a": lambda u: u.text, "b": lambda u: "x y z" if u.utt_id == "u0" else ""}
    rows = score_clip_formats(REF, [utt(0, "s", 0, 4, "x y z")], "m", fmts)
    best = next(r for r in rows if r["ref_format"] == "min")
    assert best["cp_errors"] == 0


def test_aggregate_speaker_cost():
    df = pd.DataFrame(
        [
            {
                "ref_format": "min",
                "recording_id": "r1",
                "cp_errors": 3,
                "orc_errors": 1,
                "tcp_errors": 3,
                "ref_words": 10,
            },
            {
                "ref_format": "min",
                "recording_id": "r2",
                "cp_errors": 1,
                "orc_errors": 1,
                "tcp_errors": 2,
                "ref_words": 10,
            },
        ]
    )
    a = aggregate(df)
    assert a.cpwer.item() == pytest.approx(0.2)
    assert a.speaker_cost.item() == pytest.approx(0.1)
