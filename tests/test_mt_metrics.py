import pandas as pd
import pytest

from bhashameet.evaluation.mt_metrics import aggregate, diagnose, indic_share


def test_indic_share():
    assert indic_share("We will deploy") == 0.0
    assert indic_share("हम deploy") == pytest.approx(2 / 8)
    assert indic_share("ನಾವು") == 1.0
    assert indic_share("123 !") == 0.0


def test_diagnose_flags():
    ok = diagnose("हम कल करेंगे", "We will do it tomorrow")
    assert not ok["empty_out"] and ok["untranslated"] == 0 and not ok["looping"]
    assert ok["len_ratio"] == pytest.approx(5 / 3)
    assert diagnose("हम कल करेंगे", " ")["empty_out"]
    assert diagnose("हाँ", "yes " * 40)["looping"]
    assert diagnose("ಸರಿ", "ಸರಿ")["untranslated"] == 1.0


def test_aggregate_mean_and_ci():
    df = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r2", "r2"],
            "lang": ["hi", "hi", "kn", "kn"],
            "qe": [0.8, 0.6, 0.4, 0.2],
            "empty_out": [False, False, True, False],
        }
    )
    a = aggregate(df)
    assert a.qe.item() == pytest.approx(0.5)
    assert a.qe_lo.item() <= 0.5 <= a.qe_hi.item()
    assert a.empty_out.item() == pytest.approx(0.25)
    by = aggregate(df, by=["lang"]).set_index("lang")
    assert by.qe["hi"] == pytest.approx(0.7)
