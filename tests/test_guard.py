import pytest

from bhashameet.guard import check_turn


def kinds(src, en):
    return [w.kind for w in check_turn(src, en)]


@pytest.mark.parametrize(
    ("src", "en", "expected"),
    [
        # the real case from the dev review: "no need to call in advance" -> "I'll call in advance"
        ("ಅಡ್ವಾನ್ಸ್ ಫೋನ್ ಅಚ್ಚಿ ಹೇಳ್ಬೇಕಿಲ್ಲ", "Don't worry, I'll call you in advance.", []),
        ("ಅಡ್ವಾನ್ಸ್ ಫೋನ್ ಅಚ್ಚಿ ಹೇಳ್ಬೇಕಿಲ್ಲ", "I'll call you in advance.", ["negation"]),
        ("अभी deploy मत करो", "Deploy now.", ["negation"]),
        ("अभी deploy मत करो", "Don't deploy now.", []),
        ("testing ಇನ್ನೂ ಮುಗಿದಿಲ್ಲ", "Testing is not finished yet.", []),
        ("testing ಇನ್ನೂ ಮುಗಿದಿಲ್ಲ", "Testing is finished.", ["negation"]),
        ("हम शायद शुक्रवार तक कर पाएंगे", "We will finish by Friday.", ["hedge"]),
        ("हम शायद शुक्रवार तक कर पाएंगे", "We might be able to finish by Friday.", []),
        ("हमारे चार दिनों का पैसा नहीं दिया गया", "We were not paid for four days.", []),
        ("हमारे चार दिनों का पैसा नहीं दिया गया", "We were not paid for years.", ["number"]),
        ("15 लाख का बजट है", "The budget is 15 lakh.", []),
        ("ನಾಳೆ report ಕಳಿಸ್ತೀನಿ", "I will send the report.", ["date"]),
        ("ನಾಳೆ report ಕಳಿಸ್ತೀನಿ", "I will send the report tomorrow.", []),
        ("आ रहे हो ना?", "Are you coming?", []),  # tag question, not a negation
        ("ठीक है", "Okay.", []),
        ("कुछ मैं करता नहीं", "I don\u2019t do anything else.", []),  # curly apostrophe
        ("ಅದೆಲ್ಲ ನೈಟ್", "All that is night", []),  # ಅದೆಲ್ಲ = "all that", not a negation
    ],
)
def test_check_turn(src, en, expected):
    assert kinds(src, en) == expected


def test_empty_inputs_are_ignored():
    assert check_turn("", "x") == [] and check_turn("नहीं", "") == []
