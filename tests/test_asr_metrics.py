import pandas as pd
import pytest

from bhashameet.evaluation.asr_metrics import aggregate, score_pair, score_utterances


def _meta(utt_ids, rec="r1"):
    return {u: {"lang": "hi", "sample_id": "s1", "recording_id": rec} for u in utt_ids}


def test_perfect_and_empty_hypothesis():
    assert score_pair("हम कल करेंगे", "हम कल करेंगे", "hi")["word_errors"] == 0
    empty = score_pair("हम कल करेंगे", "", "hi")
    assert (empty["del"], empty["word_errors"], empty["ref_words"]) == (3, 3, 3)


def test_normalization_applied_before_scoring():
    assert score_pair("हिंदी, ठीक है।", "हिन्दी ठीक है", "hi")["word_errors"] == 0


def test_cer_ignores_spaces():
    c = score_pair("ಮಾಡ್ತೀನಿ ಅಂತ", "ಮಾಡ್ತೀನಿಅಂತ", "kn")
    assert c["char_errors"] == 0 and c["word_errors"] > 0


def test_empty_reference_counts_insertions():
    c = score_pair("<noise>", "हाँ", "hi")
    assert (c["ref_words"], c["ins"]) == (0, 1)


def test_min_picks_best_reference_format():
    refs = {"u1": {"native": "सर चलिए", "normalized": "sir चलिए"}}
    df = score_utterances(refs, {"u1": "sir चलिए"}, _meta(["u1"]))
    errs = df.set_index("ref_format").word_errors
    assert (errs["native"], errs["normalized"], errs["min"]) == (1, 0, 0)


def test_missing_hypothesis_is_all_deletions_and_unknown_raises():
    refs = {"u1": {"native": "एक दो"}}
    df = score_utterances(refs, {}, _meta(["u1"]))
    assert df[df.ref_format == "min"].word_errors.item() == 2
    with pytest.raises(KeyError):
        score_utterances(refs, {"u9": "x"}, _meta(["u1"]))


def test_aggregate_is_corpus_level():
    # 1 error / 2 words and 0 errors / 8 words -> 1/10, not mean(0.5, 0.0)
    refs = {"u1": {"f": "एक दो"}, "u2": {"f": "एक दो तीन चार पांच छह सात आठ"}}
    hyps = {"u1": "एक", "u2": "एक दो तीन चार पांच छह सात आठ"}
    meta = {"u1": _meta(["u1"], "r1")["u1"], "u2": _meta(["u2"], "r2")["u2"]}
    agg = aggregate(score_utterances(refs, hyps, meta), ref_format="f")
    assert agg.wer.item() == pytest.approx(0.1)
    assert agg.wer_lo.item() <= 0.1 <= agg.wer_hi.item()
    assert agg.recordings.item() == 2


def test_aggregate_groups_and_is_deterministic():
    rows = []
    for rec in range(10):
        for u in range(3):
            rows.append(
                {
                    "utt_id": f"{rec}_{u}",
                    "ref_format": "min",
                    "recording_id": f"r{rec}",
                    "lang": "hi" if rec % 2 else "kn",
                    "word_errors": rec % 3,
                    "ref_words": 5,
                    "char_errors": 1,
                    "ref_chars": 20,
                }
            )
    df = pd.DataFrame(rows)
    a, b = aggregate(df, by=["lang"]), aggregate(df, by=["lang"])
    assert list(a.lang) == ["hi", "kn"]
    pd.testing.assert_frame_equal(a, b)


def test_hallucination_flags():
    loop = "दो लाइक कर " * 40
    assert score_pair("दो लाइक", loop, "hi")["halluc"]  # repetition loop
    assert not score_pair("हम कल करेंगे", "हम कल करेंगे", "hi")["halluc"]
    assert score_pair("हाँ", " ".join(f"शब्द{i}" for i in range(15)), "hi")["halluc"]  # runaway
