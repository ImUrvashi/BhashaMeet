import pandas as pd
import pytest

from bhashameet.evaluation.diar_metrics import aggregate_der, score_clip
from bhashameet.schemas import SpeakerTurn


def turns(*spans):
    return [SpeakerTurn(speaker=s, start=a, end=b) for s, a, b in spans]


REF = turns(("A", 0, 4), ("B", 4, 8))


def test_perfect_diarization_with_renamed_labels():
    c = score_clip(REF, turns(("x", 0, 4), ("y", 4, 8)), 8.0, "u")
    assert c["collar0_miss"] + c["collar0_fa"] + c["collar0_conf"] == 0
    assert c["jer"] == pytest.approx(0)


def test_missed_speech_and_confusion():
    c = score_clip(REF, turns(("x", 0, 4)), 8.0, "u")
    assert c["collar0_miss"] == pytest.approx(4) and c["collar0_total"] == pytest.approx(8)
    c = score_clip(REF, turns(("x", 0, 8)), 8.0, "u")  # one speaker for everything
    assert c["collar0_conf"] == pytest.approx(4)


def test_collar_forgives_boundary_errors():
    hyp = turns(("x", 0, 4.2), ("y", 4.2, 8))
    c = score_clip(REF, hyp, 8.0, "u")
    assert c["collar0_conf"] == pytest.approx(0.2)
    assert c["collar0.25_conf"] == pytest.approx(0)


def test_aggregate_is_corpus_level():
    rows = []
    for rec, (err, tot) in enumerate([(1, 10), (0, 90)]):
        rows.append(
            {
                "recording_id": f"r{rec}",
                "collar0_miss": err,
                "collar0_fa": 0,
                "collar0_conf": 0,
                "collar0_total": tot,
                "collar0.25_miss": 0,
                "collar0.25_fa": 0,
                "collar0.25_conf": 0,
                "collar0.25_total": tot,
                "jer": 0.0,
                "n_ref_speakers": 2,
                "n_hyp_speakers": 2,
            }
        )
    agg = aggregate_der(pd.DataFrame(rows))
    assert agg.der_collar0.item() == pytest.approx(0.01)
    assert agg.spk_count_exact.item() == 1.0


def test_same_speaker_self_overlap_counted_once():
    ref = turns(("A", 0, 4), ("A", 2, 6), ("B", 6, 8))  # A's two segments overlap 2-4
    c = score_clip(ref, turns(("x", 0, 6), ("y", 6, 8)), 8.0, "u")
    assert c["collar0_total"] == pytest.approx(8)  # not 10
    assert c["collar0_miss"] + c["collar0_fa"] + c["collar0_conf"] == pytest.approx(0)
