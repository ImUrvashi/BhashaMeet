from bhashameet.schemas import TranslationDoc, Utterance
from bhashameet.store import RunStore
from bhashameet.translation.runner import translate_clips


class FakeTranslator:
    name = "fake"

    def __init__(self):
        self.calls = []

    def translate(self, texts, src_lang):
        self.calls.append((src_lang, len(texts)))
        return [f"EN({src_lang}):{t}" for t in texts]


def utts(sid, lang, texts):
    return [
        Utterance(utt_id=f"{sid}_{i}", speaker="A", start=i, end=i + 1, lang=lang, text=t)
        for i, t in enumerate(texts)
    ]


DATA = {
    "h1": utts("h1", "hi", ["हाँ", ""]),
    "h2": utts("h2", "hi-en", ["ok"]),
    "k1": utts("k1", "kn", ["ಸರಿ"]),
}
ROWS = [
    {"sample_id": "h1", "lang": "hi"},
    {"sample_id": "h2", "lang": "hi"},
    {"sample_id": "k1", "lang": "kn"},
]


def test_one_call_per_language_and_original_kept(tmp_path):
    store, fake = RunStore(tmp_path, "cfg"), FakeTranslator()
    info = translate_clips(fake, ROWS, DATA.__getitem__, lambda u: u.text, store)
    assert sorted(fake.calls) == [("hi", 2), ("kn", 1)]  # empty utterance not sent
    doc = store.read("h1", TranslationDoc)
    assert [(t.source, t.text) for t in doc.translations] == [("हाँ", "EN(hi):हाँ"), ("", "")]
    assert store.read("h2", TranslationDoc).translations[0].src_lang == "hi-en"
    assert info["utterances"] == 3 and info["clips_done"] == 3


def test_cached_clips_are_skipped(tmp_path):
    store, fake = RunStore(tmp_path, "cfg"), FakeTranslator()
    translate_clips(fake, ROWS, DATA.__getitem__, lambda u: u.text, store)
    info = translate_clips(fake, ROWS, DATA.__getitem__, lambda u: u.text, store)
    assert info["clips_cached"] == 3 and len(fake.calls) == 2
