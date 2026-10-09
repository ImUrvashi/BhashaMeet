import numpy as np
import soundfile as sf

from bhashameet.asr.runner import transcribe_spans
from bhashameet.schemas import TranscriptDoc
from bhashameet.store import RunStore


class FakeASR:
    name = "fake"

    def __init__(self):
        self.lengths = []

    def transcribe(self, segments, lang):
        self.lengths += [len(s) / 16000 for s in segments]
        return [f"w{len(self.lengths) - len(segments) + i}" for i in range(len(segments))]


def test_over_long_segments_are_chunked_and_rejoined(tmp_path):
    sf.write(tmp_path / "m.wav", np.zeros(16000 * 200, dtype="float32"), 16000)
    spans = [("u0", "A", 0.0, 10.0), ("u1", "B", 10.0, 190.0), ("u2", "A", 190.0, 190.0)]
    asr, store = FakeASR(), RunStore(tmp_path / "runs", "cfg")
    row = {"sample_id": "m", "audio": "m.wav", "lang": "hi"}
    transcribe_spans(asr, [row], tmp_path, store, lambda s: spans)
    assert [round(x) for x in asr.lengths] == [10, 60, 60, 60]  # 180 s > 120 s -> 3 x 60 s
    texts = [u.text for u in store.read("m", TranscriptDoc).utterances]
    assert texts == ["w0", "w1 w2 w3", ""]
