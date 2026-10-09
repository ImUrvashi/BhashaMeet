"""Misinterpretation Guard v0: flag turns whose English translation may change the meaning.

Rule-based, per turn, comparing the ORIGINAL (Hindi / Kannada / code-mixed) with its English
translation. Each check looks for a meaning-critical cue in one side that has no counterpart in
the other:

  negation  original negates, English does not (or the reverse)
  hedge     original hedges ("शायद", "ಬಹುಶಃ", "maybe"), English states it as certain
  number    a number in the original is missing from the English
  date      a day / relative-date word in the original has no English counterpart

These are warnings for a human to check, not verdicts. Measured on dev (WALKTHROUGH D35), rule
precision is low (colloquial ಇಲ್ಲ = "or", tag ಅಲ್ಲ/ಅಲ್ವಾ, "दो" = give, "लगता है" = starts to...), so
the product uses the LLM guard (`meeting_intelligence`, prompt guard.v1) and keeps these rules as
a transparent baseline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---- cue lists -------------------------------------------------------------------------------
# Hindi negation words (whole words). "न" alone is too ambiguous ("न्यूज़", "ना" as tag) and is
# only used in "न तो" / "ना ही" style phrases, so it is left out of v0.
HI_NEG = {
    "नहीं",
    "नही",
    "मत",
    "नहिं",
    "ना ही",
    "न तो",
}  # bare "ना"/"न" is mostly a softener ("देखो ना")
# Kannada negation is a WORD-FINAL ending: -ಇಲ್ಲ / -ಲ್ಲ (ಮಾಡಲ್ಲ, ಬರಲ್ಲ), -ಬೇಕಿಲ್ಲ (no need), ಬೇಡ
# (don't), ಅಲ್ಲ (is not). Words that merely end in ಲ್ಲ without negating are excluded.
KN_NEG_END = re.compile(r"(ಇಲ್ಲ|ಲ್ಲ|ಲ್ಲಾ|ಬೇಡ|ಬೇಡಾ)$")
KN_NOT_NEG = {"ಎಲ್ಲ", "ಎಲ್ಲಾ", "ಎಲ್ಲಾರು", "ಎಲ್ಲರು", "ಎಲ್ಲರೂ", "ಎಲ್ಲೆಲ್ಲ", "ಎಲ್ಲೆಲ್ಲಾ", "ಹಲ್ಲ"}
EN_NEG_RE = re.compile(
    r"\b(not|no|never|none|nothing|nobody|neither|nor|cannot|without|n't|don't|didn't|"
    r"doesn't|won't|can't|isn't|aren't|wasn't|weren't|haven't|hasn't|shouldn't|wouldn't|"
    r"no need|refuse[sd]?)\b",
    re.I,
)
# tag questions like "आ रहे हो ना?" / "ಅಲ್ವಾ" are not real negations
HI_TAG_RE = re.compile(r"\b(ना|न)\s*[?।]?\s*$")

HEDGE_SRC = [
    "शायद",
    "लगता है",
    "हो सकता है",
    "सकता है",
    "सकती है",
    "कोशिश",
    "पता नहीं",
    "मेरे ख्याल से",
    "मुझे लगता",
    "ಬಹುಶಃ",
    "ಅನ್ಸುತ್ತೆ",
    "ಅನಿಸುತ್ತೆ",
    "ಆಗಬಹುದು",
    "ಪ್ರಯತ್ನ",
    "ಗೊತ್ತಿಲ್ಲ",
    "maybe",
    "probably",
    "possibly",
    "perhaps",
    "might",
    "try",
]
EN_HEDGE_RE = re.compile(
    r"\b(maybe|may|might|perhaps|probably|possibly|could|try|trying|tried|think|thinks|"
    r"thought|guess|seems?|likely|unsure|not sure|i feel|kind of|sort of|hopefully|"
    r"don't know|can)\b",
    re.I,
)

NUM_WORDS = {  # common number words -> value (Hindi, Kannada)
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "छः": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
    "बीस": 20,
    "पचास": 50,
    "सौ": 100,
    "हज़ार": 1000,
    "हजार": 1000,
    "लाख": 100000,
    "करोड़": 10000000,
    "ಒಂದು": 1,
    "ಎರಡು": 2,
    "ಮೂರು": 3,
    "ನಾಲ್ಕು": 4,
    "ಐದು": 5,
    "ಆರು": 6,
    "ಏಳು": 7,
    "ಎಂಟು": 8,
    "ಒಂಬತ್ತು": 9,
    "ಹತ್ತು": 10,
    "ಇಪ್ಪತ್ತು": 20,
    "ನೂರು": 100,
    "ಸಾವಿರ": 1000,
    "ಲಕ್ಷ": 100000,
}
EN_NUM = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "twenty": 20,
    "fifty": 50,
    "hundred": 100,
    "thousand": 1000,
    "lakh": 100000,
    "lakhs": 100000,
    "crore": 10000000,
    "a": 1,
    "an": 1,
    "once": 1,
    "twice": 2,
    "first": 1,
    "second": 2,
    "third": 3,
    "half": 0.5,
    "couple": 2,
    "single": 1,
}
INDIC_DIGITS = str.maketrans({chr(b + i): str(i) for b in (0x0966, 0x0CE6) for i in range(10)})

DATE_SRC = {  # source word -> acceptable English words
    "कल": {"tomorrow", "yesterday"},
    "परसों": {"day after", "day before", "two days"},
    "आज": {"today", "now"},
    "अभी": {"now", "right now", "currently", "just", "yet", "still"},
    "सोमवार": {"monday"},
    "मंगलवार": {"tuesday"},
    "बुधवार": {"wednesday"},
    "गुरुवार": {"thursday"},
    "शुक्रवार": {"friday"},
    "शनिवार": {"saturday"},
    "रविवार": {"sunday"},
    "ನಾಳೆ": {"tomorrow"},
    "ನಿನ್ನೆ": {"yesterday"},
    "ಇವತ್ತು": {"today"},
    "ಇವತ್ತೇ": {"today"},
    "ನಾಡಿದ್ದು": {"day after"},
    "ಸೋಮವಾರ": {"monday"},
    "ಮಂಗಳವಾರ": {"tuesday"},
    "ಬುಧವಾರ": {"wednesday"},
    "ಗುರುವಾರ": {"thursday"},
    "ಶುಕ್ರವಾರ": {"friday"},
    "ಶನಿವಾರ": {"saturday"},
    "ಭಾನುವಾರ": {"sunday"},
}
EN_DAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}


@dataclass(frozen=True)
class Warning:
    kind: str  # negation | hedge | number | date
    message: str


def _words(text: str) -> list[str]:
    return re.findall(r"[\wऀ-ॿಀ-೿']+", text.lower())


def _has_src_negation(src: str) -> bool:
    body = HI_TAG_RE.sub("", src.strip())
    if any(re.search(rf"(?<![\wऀ-ॿ]){re.escape(w)}(?![\wऀ-ॿ])", body) for w in HI_NEG):
        return True
    for w in re.findall(r"[\u0C80-\u0CFF]+", body):
        if KN_NEG_END.search(w) and w not in KN_NOT_NEG and not w.endswith(("ೆಲ್ಲ", "ೆಲ್ಲಾ")):
            return True
    return bool(re.search(r"\b(not|no|never|don't|didn't|can't|won't)\b", body, re.I))


def _numbers(text: str, words: dict) -> set[float]:
    text = text.translate(INDIC_DIGITS).lower()
    out = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    toks = _words(text)
    out |= {float(words[t]) for t in toks if t in words}
    return out


def check_turn(original: str, english: str) -> list[Warning]:
    """Meaning warnings for one turn (empty list = nothing suspicious)."""
    src = original.strip()
    en = english.strip().replace("\u2019", "'").replace("\u2018", "'")  # curly apostrophes
    if not src or not en:
        return []
    out: list[Warning] = []

    src_neg, en_neg = _has_src_negation(src), bool(EN_NEG_RE.search(en))
    if src_neg and not en_neg:
        out.append(Warning("negation", "The original contains a negation that the English drops."))
    elif en_neg and not src_neg and len(_words(src)) >= 3:
        out.append(Warning("negation", "The English adds a negation that is not in the original."))

    src_l = src.lower()
    if any(h in src_l for h in HEDGE_SRC) and not EN_HEDGE_RE.search(en):
        out.append(Warning("hedge", "The original is tentative; the English states it as certain."))

    src_nums = _numbers(src, NUM_WORDS) - {1.0}  # "one/a" is too common to check reliably
    en_nums = _numbers(en, EN_NUM)
    missing = sorted(n for n in src_nums if n not in en_nums)
    if missing:
        shown = ", ".join(f"{n:g}" for n in missing)
        out.append(
            Warning("number", f"Number(s) {shown} in the original are missing in the English.")
        )

    en_l = en.lower()
    for word, targets in DATE_SRC.items():
        if re.search(rf"(?<![ऀ-ॿಀ-೿]){word}(?![ऀ-ॿಀ-೿])", src):
            if not any(t in en_l for t in targets) and not any(d in en_l for d in EN_DAYS):
                out.append(Warning("date", f"'{word}' has no matching time word in the English."))
                break
    return out
