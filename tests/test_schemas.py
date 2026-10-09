import pytest
from pydantic import ValidationError

from bhashameet.schemas import (
    STAGE_DOCS,
    ActionItem,
    CommitmentStrength,
    MeaningUnit,
    TranscriptDoc,
    Utterance,
)


def utt(utt_id="u1", **kw):
    base = dict(utt_id=utt_id, speaker="S1", start=0.0, end=1.5, lang="hi", text="हम कर सकते हैं")
    return Utterance(**(base | kw))


def test_utterance_accepts_code_mixed_lang():
    assert utt(lang="hi-en").lang == "hi-en"


@pytest.mark.parametrize("lang", ["Hindi", "HI", "hi_en", ""])
def test_utterance_rejects_bad_lang(lang):
    with pytest.raises(ValidationError):
        utt(lang=lang)


def test_timespan_must_be_ordered():
    with pytest.raises(ValidationError):
        utt(start=2.0, end=1.0)


def test_transcript_rejects_duplicate_utt_ids():
    with pytest.raises(ValidationError, match="duplicate utt_id"):
        TranscriptDoc(meeting_id="m1", config_hash="abc", utterances=[utt("u1"), utt("u1")])


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        Utterance(utt_id="u1", speaker="S1", start=0, end=1, lang="kn", text="x", typo_field=1)


def test_meaning_unit_needs_source_utterance():
    with pytest.raises(ValidationError):
        MeaningUnit(unit_id="m1", type="hedge", utt_ids=[], text="शायद")


def test_action_item_requires_commitment_strength():
    item = ActionItem(owner="S2", action="finish testing", utt_ids=["u3"], strength="hedged")
    assert item.strength is CommitmentStrength.HEDGED


def test_json_roundtrip():
    doc = TranscriptDoc(meeting_id="m1", config_hash="abc", utterances=[utt()])
    assert TranscriptDoc.model_validate_json(doc.model_dump_json()) == doc


def test_stage_registry():
    expected = {"diarization", "asr", "translation", "meaning_units", "meeting_intel", "guard"}
    assert set(STAGE_DOCS) == expected
