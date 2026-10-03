"""Text normalization for WER/CER/cpWER (eval protocol §2).

Applied identically to references and hypotheses, in this order:
  1. Unicode NFC                     6. Indic digits -> ASCII
  2. remove [tags] and <tags>        7. lowercase Latin
  3. remove ZWNJ / ZWJ               8. punctuation -> space (keep 98.6, 3:00, 1500, %, ₹)
  4. Indic NLP normalizer            9. collapse whitespace
     (nasals: to_anusvaara_strict)
  5. Hindi spelling variants: drop the nukta on loanword letters (क़ ख़ ग़ ज़ फ़ -> क ख ग ज फ)
     but keep it on ड़ ढ़ (distinct letters); chandrabindu ँ -> anusvara ं

Step 3 of the protocol (choosing the native or normalized reference) happens in the
scorer; this module only cleans text.
"""

from __future__ import annotations

import re
import unicodedata
from functools import cache

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

from bhashameet.data.diarbench import strip_tags

INDIC_LANGS = {"hi", "kn"}

ZWNJ, ZWJ = chr(0x200C), chr(0x200D)
NUKTA, CHANDRABINDU, ANUSVARA = chr(0x093C), chr(0x0901), chr(0x0902)
DANDA, DOUBLE_DANDA, ABBREV_SIGN = chr(0x0964), chr(0x0965), chr(0x0970)
DEVANAGARI = f"{chr(0x0900)}-{chr(0x097F)}"
KANNADA = f"{chr(0x0C80)}-{chr(0x0CFF)}"
_PROTECT = chr(0xE000)  # private-use placeholder for . and : inside numbers

_ZERO_WIDTH = re.compile(f"[{ZWNJ}{ZWJ}]")
_LOANWORD_NUKTA = re.compile(f"(?<=[कखगजफ]){NUKTA}")  # drop nukta on क़ ख़ ग़ ज़ फ़, keep ड़ ढ़
_CHANDRABINDU = str.maketrans({CHANDRABINDU: ANUSVARA})
_INDIC_DIGITS = str.maketrans(
    {chr(base + i): str(i) for base in (0x0966, 0x0CE6) for i in range(10)}  # ० ೦
)
_DIGIT_SEP = re.compile(r"(?<=\d),(?=\d{3}\b)")  # 1,500 -> 1500
_KEEP_IN_NUMBER = re.compile(r"(?<=\d)([.:])(?=\d)")  # 98.6, 3:00
_APOSTROPHE = re.compile(r"(?<=[A-Za-z])['’](?=[A-Za-z])")  # can't -> cant
_DANDAS = re.compile(f"[{DANDA}{DOUBLE_DANDA}{ABBREV_SIGN}]")  # inside the Devanagari block
_PUNCT = re.compile(rf"[^\w\s%₹{DEVANAGARI}{KANNADA}{_PROTECT}]|_")  # keep scripts, %, ₹
_SPACES = re.compile(r"\s+")


@cache
def _indic_normalizer(lang: str):
    return IndicNormalizerFactory().get_normalizer(lang, nasals_mode="to_anusvaara_strict")


def base_lang(lang: str) -> str:
    """'hi-en' -> 'hi' (the Indic part decides the script rules)."""
    return lang.split("-")[0]


def normalize(text: str, lang: str) -> str:
    lang = base_lang(lang)
    text = unicodedata.normalize("NFC", text)
    text = strip_tags(text)
    text = _ZERO_WIDTH.sub("", text)
    if lang in INDIC_LANGS:
        text = _indic_normalizer(lang).normalize(text)
    if lang == "hi":
        text = unicodedata.normalize("NFD", text)  # split precomposed nukta letters
        text = _LOANWORD_NUKTA.sub("", text).translate(_CHANDRABINDU)
        text = unicodedata.normalize("NFC", text)
    text = text.translate(_INDIC_DIGITS).lower()
    text = _DIGIT_SEP.sub("", text)
    text = _APOSTROPHE.sub("", text)
    text = _KEEP_IN_NUMBER.sub(lambda m: _PROTECT + str(".:".index(m[1])), text)
    text = _PUNCT.sub(" ", _DANDAS.sub(" ", text))
    text = text.replace(_PROTECT + "0", ".").replace(_PROTECT + "1", ":")
    return _SPACES.sub(" ", text).strip()


def words(text: str, lang: str) -> list[str]:
    return normalize(text, lang).split()
