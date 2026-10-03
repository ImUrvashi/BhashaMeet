import os
from pathlib import Path

import pytest

from bhashameet.evaluation.normalize import normalize, words

ZWNJ = chr(0x200C)


@pytest.mark.parametrize(
    ("text", "lang", "expected"),
    [
        ("हम कर देंगे।", "hi", "हम कर देंगे"),  # danda removed
        ("[Laughter] हाँ <noise>", "hi", "हां"),  # tags removed, chandrabindu -> anusvara
        ("ज़रूरी", "hi", "जरूरी"),  # loanword nukta dropped
        ("हिन्दी", "hi", "हिंदी"),  # homorganic nasal -> anusvara
        ("पन्ना", "hi", "पन्ना"),  # geminate nasal kept
        ("१५ लाख", "hi", "15 लाख"),  # Devanagari digits
        ("೧೫ ಲಕ್ಷ", "kn", "15 ಲಕ್ಷ"),  # Kannada digits
        ("दो-हजार", "hi", "दो हजार"),  # hyphen splits
        ("₹1,500 और 98.6% at 3:00.", "hi", "₹1500 और 98.6% at 3:00"),  # numbers kept intact
        ("Can't DEPLOY, okay?", "en", "cant deploy okay"),
        ("ಹಾ ಕೇಳಿಸ್ತಿದೆಯಾ?", "kn", "ಹಾ ಕೇಳಿಸ್ತಿದೆಯಾ"),
        (f"ಮಾಡ್{ZWNJ}ತೀನಿ", "kn", "ಮಾಡ್ತೀನಿ"),  # zero-width joiner removed
        (
            "हमने model deploy किया but latency ज़्यादा है।",
            "hi-en",
            "हमने model deploy किया but latency ज्यादा है",
        ),  # code-mixed
    ],
)
def test_normalize(text, lang, expected):
    assert normalize(text, lang) == expected


def test_retroflex_nukta_is_kept():
    # ड़ / ढ़ are distinct letters, unlike loanword nuktas
    assert normalize("पढ़ाई", "hi") != normalize("पढाई", "hi")


def test_words_split():
    assert words("हाँ, ठीक है।", "hi") == ["हां", "ठीक", "है"]


REFS = Path(os.environ.get("BHASHAMEET_DATA", "/data/urvashib/bhashameet")) / "references"


@pytest.mark.skipif(not REFS.exists(), reason="DiarBench references not prepared")
def test_idempotent_on_gold_transcripts():
    from bhashameet.data.diarbench import REFERENCE_ID, to_native, to_normalized
    from bhashameet.schemas import TranscriptDoc

    n = 0
    for path in sorted((REFS / REFERENCE_ID).glob("*/asr.json")):
        doc = TranscriptDoc.model_validate_json(path.read_text(encoding="utf-8"))
        for u in doc.utterances:
            for ref in (to_native(u.text), to_normalized(u.text)):
                once = normalize(ref, u.lang)
                assert normalize(once, u.lang) == once, (u.utt_id, ref)
                n += 1
    assert n > 30000
