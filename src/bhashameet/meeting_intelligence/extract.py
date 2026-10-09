"""LLM extraction of decisions, action items, questions and disagreements from one meeting.

The whole meeting goes into one prompt (the LLM has a 262k-token context). Each turn is a
numbered line; the model cites line numbers, which are mapped back to utt_ids here. Speakers
are shown as S1, S2, ... and mapped back to the stored speaker ids. References to lines or
speakers that do not exist are dropped and counted, never guessed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from bhashameet.schemas import (
    ActionItem,
    CommitmentStrength,
    Decision,
    Disagreement,
    Question,
    Utterance,
)

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_PROMPT = "extract.v1"


def load_prompt(version: str) -> str:
    return (PROMPT_DIR / f"{version}.txt").read_text(encoding="utf-8")


LANGUAGE = {"hi": "Hindi", "kn": "Kannada"}


def _fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


@dataclass
class MeetingText:
    """Numbered transcript plus the maps from prompt labels back to stored ids."""

    prompt: str
    line_to_utt: dict[int, str]
    label_to_speaker: dict[str, str]


def build_prompt(
    utterances: list[Utterance], english: dict[str, str], lang: str, version: str = DEFAULT_PROMPT
) -> MeetingText:
    utts = sorted((u for u in utterances if u.text.strip()), key=lambda u: (u.start, u.end))
    labels: dict[str, str] = {}
    lines, line_to_utt = [], {}
    for i, u in enumerate(utts, start=1):
        s = labels.setdefault(u.speaker, f"S{len(labels) + 1}")
        en = english.get(u.utt_id, "").strip()
        lines.append(
            f"[{i}] {s} ({_fmt(u.start)}) {u.text.strip()}" + (f" ‖ EN: {en}" if en else "")
        )
        line_to_utt[i] = u.utt_id
    template = load_prompt(version)
    prompt = template.format(language=LANGUAGE.get(lang, lang), transcript="\n".join(lines))
    return MeetingText(prompt, line_to_utt, {v: k for k, v in labels.items()})


@dataclass
class Parsed:
    decisions: list[Decision] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    disagreements: list[Disagreement] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)  # reason -> count


def extract_json(text: str) -> dict:
    """The first top-level JSON object in the model output (tolerates code fences / prose)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in model output")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("model output JSON is not an object")
    return obj


def parse_response(raw: dict, mt: MeetingText) -> Parsed:
    out = Parsed()

    def drop(reason: str) -> None:
        out.dropped[reason] = out.dropped.get(reason, 0) + 1

    def utt_ids(item: dict) -> list[str]:
        ids = []
        for n in item.get("lines") or []:
            if isinstance(n, int) and n in mt.line_to_utt:
                ids.append(mt.line_to_utt[n])
            else:
                drop("unknown line")
        return list(dict.fromkeys(ids))

    def speaker(label) -> str | None:
        if label is None:
            return None
        if isinstance(label, str) and label.strip() in mt.label_to_speaker:
            return mt.label_to_speaker[label.strip()]
        drop("unknown speaker")
        return None

    def speakers(labels) -> list[str]:
        return [s for s in (speaker(x) for x in labels or []) if s]

    def add(kind: str, build) -> None:
        for item in raw.get(kind) or []:
            if not isinstance(item, dict):
                drop(f"{kind}: not an object")
                continue
            ids = utt_ids(item)
            if not ids:
                drop(f"{kind}: no valid lines")
                continue
            try:
                getattr(out, kind).append(build(item, ids))
            except (ValidationError, ValueError, TypeError, KeyError):
                drop(f"{kind}: invalid fields")

    add(
        "decisions",
        lambda d, ids: Decision(
            text=str(d["text"]),
            utt_ids=ids,
            supporting_speakers=speakers(d.get("supporting_speakers")),
            opposing_speakers=speakers(d.get("opposing_speakers")),
        ),
    )
    add(
        "action_items",
        lambda a, ids: ActionItem(
            owner=speaker(a.get("owner")),
            action=str(a["action"]),
            utt_ids=ids,
            deadline=(str(a["deadline"]) if a.get("deadline") else None),
            strength=CommitmentStrength(str(a.get("strength", "")).strip().lower()),
        ),
    )

    def question(q, ids):
        s = speaker(q.get("speaker"))
        if s is None:
            raise ValueError("question without a valid speaker")
        return Question(speaker=s, text=str(q["text"]), utt_ids=ids)

    add("questions", question)

    def disagreement(d, ids):
        stances = {}
        for label, stance in (d.get("stances") or {}).items():
            s = speaker(label)
            if s and str(stance).lower() in ("for", "against", "neutral"):
                stances[s] = str(stance).lower()
        return Disagreement(
            topic=str(d["topic"]),
            stances=stances,
            consensus=bool(d.get("consensus", False)),
            utt_ids=ids,
        )

    add("disagreements", disagreement)
    summary = raw.get("summary") or []
    if isinstance(summary, list):
        out.summary = [str(s).strip() for s in summary if str(s).strip()][:6]
    return out
