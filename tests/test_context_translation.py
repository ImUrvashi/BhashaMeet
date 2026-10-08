from bhashameet.translation.models import IndicTranslateContext


class FakeContext(IndicTranslateContext):
    """No model: _generate returns a scripted reply, translate() is utterance-level fallback."""

    def __init__(self, reply):
        self.reply, self.stats, self.name = reply, {"blocks": 0, "fallback_blocks": 0}, "fake"
        self.prompts = []

    def _generate(self, text):
        self.prompts.append(text)
        return self.reply(text)

    def translate(self, texts, src_lang):
        return [f"U:{t}" for t in texts]


TURNS = [("SPK_9", "हाँ"), ("SPK_2", "ठीक है"), ("SPK_9", "चलो")]


def echo(text):  # well-formed: same indices and speaker tags
    return "\n".join(
        line.replace("हाँ", "yes").replace("ठीक है", "ok").replace("चलो", "go")
        for line in text.splitlines()
    )


def test_aligned_block_uses_context_output_and_relabels_speakers():
    t = FakeContext(echo)
    assert t.translate_meeting(TURNS, "hi") == ["yes", "ok", "go"]
    assert t.prompts[0].splitlines() == ["[1] S1: हाँ", "[2] S2: ठीक है", "[3] S1: चलो"]
    assert t.stats == {"blocks": 1, "fallback_blocks": 0}


def test_merged_lines_fall_back_to_utterance_level():
    t = FakeContext(lambda text: "[1] S1: yes ok\n[3] S1: go")  # line 2 missing
    assert t.translate_meeting(TURNS, "hi") == ["U:हाँ", "U:ठीक है", "U:चलो"]
    assert t.stats["fallback_blocks"] == 1


def test_wrong_speaker_tag_falls_back():
    t = FakeContext(lambda text: "[1] S2: yes\n[2] S2: ok\n[3] S1: go")
    assert t.translate_meeting(TURNS, "hi")[0] == "U:हाँ"


def test_blocks_of_eight():
    turns = [("A", f"t{i}") for i in range(10)]
    t = FakeContext(lambda text: text)
    assert len(t.translate_meeting(turns, "hi")) == 10
    assert t.stats["blocks"] == 2
