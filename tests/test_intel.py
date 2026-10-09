import json

import pytest

from bhashameet.meeting_intelligence.extract import build_prompt, extract_json, parse_response
from bhashameet.meeting_intelligence.runner import extract_meetings
from bhashameet.schemas import MeetingIntelDoc, Utterance
from bhashameet.store import RunStore


def u(i, spk, start, text):
    return Utterance(utt_id=f"m_{i}", speaker=spk, start=start, end=start + 2, lang="hi", text=text)


UTTS = [
    u(2, "SPEAKER_07", 9.0, "ठीक है, final है"),
    u(0, "SPEAKER_07", 1.0, "हम शायद शुक्रवार तक कर पाएंगे"),
    u(1, "Speaker D", 4.0, "मैं कल report भेज दूँगा"),
    u(3, "Speaker D", 12.0, "   "),  # empty: not shown to the model
]
EN = {"m_0": "We might manage by Friday", "m_1": "I will send the report tomorrow"}


def test_prompt_numbers_turns_in_time_order_and_relabels_speakers():
    mt = build_prompt(UTTS, EN, "hi")
    assert mt.line_to_utt == {1: "m_0", 2: "m_1", 3: "m_2"}
    assert mt.label_to_speaker == {"S1": "SPEAKER_07", "S2": "Speaker D"}
    assert "[1] S1 (00:01) हम शायद शुक्रवार तक कर पाएंगे ‖ EN: We might manage by Friday" in mt.prompt
    assert "[3] S1 (00:09) ठीक है, final है" in mt.prompt and "Hindi" in mt.prompt


def test_parse_maps_lines_and_speakers_and_drops_invented_refs():
    mt = build_prompt(UTTS, EN, "hi")
    raw = {
        "decisions": [{"text": "Finalised", "lines": [3], "supporting_speakers": ["S1", "S9"]}],
        "action_items": [
            {
                "owner": "S2",
                "action": "Send report",
                "deadline": "tomorrow",
                "strength": "Committed",
                "lines": [2],
            },
            {
                "owner": "S1",
                "action": "Finish by Friday",
                "deadline": "Friday",
                "strength": "hedged",
                "lines": [1, 1, 99],
            },
            {"owner": "S1", "action": "Ghost task", "strength": "committed", "lines": [42]},
            {"owner": "S1", "action": "Bad strength", "strength": "very sure", "lines": [1]},
        ],
        "questions": [{"speaker": "S7", "text": "Who?", "lines": [1]}],
        "disagreements": [
            {
                "topic": "x",
                "stances": {"S1": "for", "S2": "against"},
                "consensus": False,
                "lines": [1, 2],
            }
        ],
    }
    p = parse_response(raw, mt)
    assert p.decisions[0].utt_ids == ["m_2"] and p.decisions[0].supporting_speakers == [
        "SPEAKER_07"
    ]
    a1, a2 = p.action_items
    assert (a1.owner, a1.strength, a1.utt_ids) == ("Speaker D", "committed", ["m_1"])
    assert (a2.strength, a2.utt_ids, a2.deadline) == (
        "hedged",
        ["m_0"],
        "Friday",
    )  # dedup + drop 99
    assert p.questions == []  # S7 does not exist
    assert p.disagreements[0].stances == {"SPEAKER_07": "for", "Speaker D": "against"}
    assert p.dropped["unknown line"] == 2  # 99 and 42
    assert p.dropped["action_items: no valid lines"] == 1
    assert p.dropped["action_items: invalid fields"] == 1  # "very sure"
    assert p.dropped["unknown speaker"] == 2  # S9, S7


@pytest.mark.parametrize(
    "text",
    [
        '{"decisions": []}',
        'Sure!\n```json\n{"decisions": []}\n```',
        '<think>x</think> {"decisions": []} trailing',
    ],
)
def test_extract_json_tolerates_wrappers(text):
    assert extract_json(text) == {"decisions": []}


def test_extract_json_rejects_non_json():
    with pytest.raises(ValueError):
        extract_json("no json here")


class FakeLLM:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def generate(self, prompt):
        self.calls += 1
        return self.replies.pop(0), {"prompt_tokens": 10, "output_tokens": 5}


def test_runner_retries_once_on_bad_json_and_stores_doc(tmp_path):
    store = RunStore(tmp_path, "cfg")
    good = json.dumps(
        {
            "action_items": [
                {"owner": "S2", "action": "Send report", "strength": "committed", "lines": [2]}
            ]
        }
    )
    llm = FakeLLM(["not json", good])
    info = extract_meetings(
        llm, [{"sample_id": "m", "lang": "hi"}], lambda s: UTTS, lambda s: EN, store
    )
    doc = store.read("m", MeetingIntelDoc)
    assert llm.calls == 2 and info["json_failures"] == 0 and info["clips_done"] == 1
    assert doc.action_items[0].owner == "Speaker D"
    log = json.loads((tmp_path / "cfg" / "m" / "meeting_intel_log.json").read_text())
    assert log["prompt_tokens"] == 20  # both attempts counted


def test_v2_prompt_renders_and_parses_summary():
    from bhashameet.meeting_intelligence.llm import LLM_VARIANTS

    mt = build_prompt(UTTS, EN, "kn", version="extract.v2")
    assert (
        "Kannada" in mt.prompt and "[1] S1" in mt.prompt and "{" not in mt.prompt.split("JSON")[0]
    )
    raw = {"summary": ["Talk about a report", " ", "Deadline Friday", 7], "action_items": []}
    assert parse_response(raw, mt).summary == ["Talk about a report", "Deadline Friday", "7"]
    assert LLM_VARIANTS["qwen3.8-27b"] == ("qwen3.8-27b", "extract.v1", False)  # v1 hash unchanged
    assert LLM_VARIANTS["qwen3.8-27b-v2-think"][1:] == ("extract.v2", True)


def test_guard_parse_maps_lines_and_drops_bad_entries():
    from bhashameet.meeting_intelligence.guard_llm import parse_guard

    mt = build_prompt(UTTS, EN, "hi", version="guard.v3")
    assert "Kannada" not in mt.prompt and "negation" in mt.prompt and "[2] S2" in mt.prompt
    raw = {
        "warnings": [
            {
                "line": 1,
                "kind": "Hedge",
                "original_says": "maybe by Friday",
                "english_says": "by Friday",
            },
            {"line": 1, "kind": "hedge", "original_says": "dup", "english_says": "dup"},
            {"line": 99, "kind": "number"},
            {"line": 2, "kind": "style"},
            "junk",
        ]
    }
    warnings, dropped = parse_guard(raw, mt)
    assert [(w.utt_id, w.kind) for w in warnings] == [("m_0", "hedge")]
    assert warnings[0].message == "Original: maybe by Friday — English: by Friday"
    assert dropped == {"unknown line": 1, "unknown kind": 1, "not an object": 1}


def test_guard_invalid_json_is_a_failure_not_an_empty_result(tmp_path):
    from bhashameet.meeting_intelligence.guard_llm import guard_meetings
    from bhashameet.schemas import GuardDoc

    store = RunStore(tmp_path, "cfg")
    row = [{"sample_id": "m", "lang": "hi"}]
    # the real v1 failure: commentary inside JSON strings
    bad = '{"warnings": [{"line": 2, "original_says": "x" (note: fine), "english_says": "y"}]}'
    llm = FakeLLM([bad, bad])
    info = guard_meetings(llm, row, lambda s: UTTS, lambda s: EN, store)
    assert llm.calls == 2 and info["json_failures"] == 1 and info["clips_done"] == 0
    assert not store.exists("m", GuardDoc.stage)
    assert (tmp_path / "cfg" / "m" / "guard_log.json").exists()

    good = json.dumps(
        {
            "warnings": [
                {"line": 2, "kind": "negation", "original_says": "no", "english_says": "yes"}
            ]
        }
    )
    info = guard_meetings(FakeLLM([bad, good]), row, lambda s: UTTS, lambda s: EN, store)
    assert info["clips_done"] == 1 and info["warnings"] == 1
    assert store.read("m", GuardDoc).warnings[0].kind == "negation"


def test_guard_salvages_truncated_output_and_drops_unchanged_lines(tmp_path):
    from bhashameet.meeting_intelligence.guard_llm import guard_meetings
    from bhashameet.schemas import GuardDoc

    store = RunStore(tmp_path, "cfg")
    w = '{"line": %d, "kind": "%s", "original_says": "%s", "english_says": "%s"}'
    cut = '{"warnings": [' + w % (2, "negation", "no need", "I will") + ", "
    cut += w % (1, "person", "No, no", "No, no") + ', {"line": 3, "kind": "per'  # max tokens
    info = guard_meetings(
        FakeLLM([cut, cut]), [{"sample_id": "m", "lang": "hi"}], lambda s: UTTS, lambda s: EN, store
    )
    assert info["clips_done"] == 1 and info["json_failures"] == 0
    assert [x.kind for x in store.read("m", GuardDoc).warnings] == ["negation"]
    log = json.loads((tmp_path / "cfg" / "m" / "guard_log.json").read_text())
    assert log["salvaged"] and log["dropped"] == {"original equals English": 1}
