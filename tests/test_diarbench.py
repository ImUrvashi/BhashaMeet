import pytest

from bhashameet.data.diarbench import (
    _overlap_ratio,
    convert_row,
    strip_tags,
    to_native,
    to_normalized,
    utterance_lang,
)
from bhashameet.schemas import SpeakerTurn

RAW = "[Laughter] हमने एग्ज़ैक्टली(exactly) दो-हजार(2000) <noise> किया।"


def test_strip_tags():
    assert strip_tags(RAW) == "हमने एग्ज़ैक्टली(exactly) दो-हजार(2000) किया।"


def test_native_and_normalized_views():
    assert to_native(RAW) == "हमने एग्ज़ैक्टली दो-हजार किया।"
    assert to_normalized(RAW) == "हमने exactly 2000 किया।"


def test_gloss_with_space_before_parenthesis():
    # 56% of DiarBench glosses are written "word (gloss)"; the native word must be replaced
    assert to_normalized("हैं, सर (sir)? दिल्ली (Delhi) चलें") == "हैं, sir? Delhi चलें"
    assert to_native("सर (sir) जी") == "सर जी"


def test_kannada_suffix_gloss():
    assert to_normalized("ನಾಲ್ಕರಲ್ಲಿ(4-ರಲ್ಲಿ) ಬನ್ನಿ") == "4-ರಲ್ಲಿ ಬನ್ನಿ"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("ಹಾ ಹಿಯರ್(hear).", "kn-en"), ("ಎಂಟು(8) ಜನ", "kn"), ("ಹ್ಮ್.", "kn")],
)
def test_utterance_lang_marks_code_mixing(text, expected):
    assert utterance_lang(text, "kn") == expected


def _row(segments):
    return {"sample_id": "hindi_999", "annotated_transcript": segments}


def _seg(spk, start, end, text="हाँ"):
    return {"speaker_id": spk, "transcript": text, "start_time": start, "end_time": end}


def test_convert_row_sorts_drops_and_skips():
    segments = [
        _seg("B", 2.0, 3.0, "बाद(later)"),
        _seg("A", 0.0, 1.0),
        _seg("C", 9.0, 1.0, "<unintelligible>"),  # end < start: dropped
        _seg("A", 4.0, 4.0),  # zero length: kept in transcript, not a diarization turn
    ]
    diar, asr, dropped = convert_row(_row(segments), "hi")
    assert dropped == 1
    assert [u.utt_id[-4:] for u in asr.utterances] == ["0000", "0001", "0002"]
    assert [u.speaker for u in asr.utterances] == ["A", "B", "A"]
    assert asr.utterances[1].lang == "hi-en"
    assert len(diar.turns) == 2


def test_overlap_ratio():
    turns = [SpeakerTurn(speaker="A", start=0, end=4), SpeakerTurn(speaker="B", start=2, end=6)]
    assert _overlap_ratio(turns) == pytest.approx(2 / 6)
