"""Data contracts shared by all pipeline stages.

Every stage writes one JSON document per meeting that validates against a model here.
IDs are stable across stages, so a meaning unit can be traced from the source audio
through ASR, translation and summary (the stage-wise analysis in the research plan).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

SCHEMA_VERSION = "0.1"

# ISO 639-1 code ("hi"), a code-mixed pair joined by "-" ("hi-en"), or "unk".
LangCode = Annotated[str, StringConstraints(pattern=r"^([a-z]{2,3}(-[a-z]{2,3})*|unk)$")]
Seconds = Annotated[float, Field(ge=0.0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TimeSpan(Record):
    start: Seconds
    end: Seconds

    @model_validator(mode="after")
    def _ordered(self) -> TimeSpan:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) < start ({self.start})")
        return self


# --- Stage records -------------------------------------------------------------------


class SpeakerTurn(TimeSpan):
    """Diarization output: who spoke when."""

    speaker: str


class Utterance(TimeSpan):
    """ASR output for one speaker turn."""

    utt_id: str
    speaker: str
    lang: LangCode
    text: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class Translation(Record):
    utt_id: str
    src_lang: LangCode
    tgt_lang: LangCode
    source: str  # original text is always kept next to the translation
    text: str


class UnitType(StrEnum):
    ENTITY = "entity"
    NUMBER = "number"
    DATE = "date"
    NEGATION = "negation"
    HEDGE = "hedge"
    COMMITMENT = "commitment"
    DECISION = "decision"
    STANCE = "stance"


class CommitmentStrength(StrEnum):
    HEDGED = "hedged"  # "maybe we can..."
    INTENDED = "intended"  # "I plan to..."
    COMMITTED = "committed"  # "I will..."
    DECIDED = "decided"  # "we have decided..."


Stance = Literal["for", "against", "neutral"]


class MeaningUnit(Record):
    """A meeting-critical piece of meaning, anchored to source utterances."""

    unit_id: str
    type: UnitType
    utt_ids: list[str] = Field(min_length=1)
    text: str
    speaker: str | None = None
    strength: CommitmentStrength | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class Decision(Record):
    text: str
    utt_ids: list[str] = Field(min_length=1)
    supporting_speakers: list[str] = Field(default_factory=list)
    opposing_speakers: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ActionItem(Record):
    owner: str | None
    action: str
    utt_ids: list[str] = Field(min_length=1)
    deadline: str | None = None
    strength: CommitmentStrength


class Question(Record):
    speaker: str
    text: str
    utt_ids: list[str] = Field(min_length=1)


class Disagreement(Record):
    topic: str
    stances: dict[str, Stance]  # speaker -> stance
    consensus: bool
    utt_ids: list[str] = Field(min_length=1)


class GuardWarning(Record):
    """A turn whose English translation may change the meaning (Misinterpretation Guard)."""

    utt_id: str
    kind: Literal["negation", "hedge", "number", "date", "person"]
    message: str


# --- Stage documents (one JSON file per meeting per stage) -----------------------------


class StageDoc(Record):
    stage: ClassVar[str]
    schema_version: str = SCHEMA_VERSION
    meeting_id: str
    config_hash: str


def _unique(ids: list[str], what: str) -> None:
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate {what}: {sorted(dupes)}")


class DiarizationDoc(StageDoc):
    stage: ClassVar[str] = "diarization"
    turns: list[SpeakerTurn]


class TranscriptDoc(StageDoc):
    stage: ClassVar[str] = "asr"
    utterances: list[Utterance]

    @model_validator(mode="after")
    def _ids(self) -> TranscriptDoc:
        _unique([u.utt_id for u in self.utterances], "utt_id")
        return self


class TranslationDoc(StageDoc):
    stage: ClassVar[str] = "translation"
    translations: list[Translation]

    @model_validator(mode="after")
    def _ids(self) -> TranslationDoc:
        _unique([t.utt_id for t in self.translations], "utt_id")
        return self


class MeaningUnitDoc(StageDoc):
    stage: ClassVar[str] = "meaning_units"
    units: list[MeaningUnit]

    @model_validator(mode="after")
    def _ids(self) -> MeaningUnitDoc:
        _unique([u.unit_id for u in self.units], "unit_id")
        return self


class MeetingIntelDoc(StageDoc):
    stage: ClassVar[str] = "meeting_intel"
    decisions: list[Decision] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)
    disagreements: list[Disagreement] = Field(default_factory=list)
    summary: list[str] = Field(default_factory=list)  # short English bullets (prompt v2+)


class GuardDoc(StageDoc):
    stage: ClassVar[str] = "guard"
    warnings: list[GuardWarning] = Field(default_factory=list)


STAGE_DOCS: dict[str, type[StageDoc]] = {
    cls.stage: cls
    for cls in (
        DiarizationDoc,
        TranscriptDoc,
        TranslationDoc,
        MeaningUnitDoc,
        MeetingIntelDoc,
        GuardDoc,
    )
}
