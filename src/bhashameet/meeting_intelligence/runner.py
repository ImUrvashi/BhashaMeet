"""Run meeting-intelligence extraction over clips and store MeetingIntelDocs."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from bhashameet.meeting_intelligence.extract import (
    build_prompt,
    extract_json,
    parse_response,
)
from bhashameet.schemas import MeetingIntelDoc, Utterance
from bhashameet.store import RunStore

RETRY_NOTE = "\n\nYour previous answer was not valid JSON. Return ONLY the JSON object."


def extract_meetings(
    llm,
    rows: list[dict],
    utterances_for: Callable[[str], list[Utterance]],
    english_for: Callable[[str], dict[str, str]],
    store: RunStore,
    force: bool = False,
) -> dict:
    done = cached = failed = 0
    totals = {"prompt_tokens": 0, "output_tokens": 0, "seconds": 0.0}
    for row in rows:
        sid = row["sample_id"]
        if store.exists(sid, MeetingIntelDoc.stage) and not force:
            cached += 1
            continue
        version = getattr(llm, "prompt_version", "extract.v1")
        mt = build_prompt(utterances_for(sid), english_for(sid), row["lang"], version)
        t0 = time.perf_counter()
        raw_text, stats = llm.generate(mt.prompt)
        try:
            raw = extract_json(raw_text)
        except ValueError:
            raw_text, stats2 = llm.generate(mt.prompt + RETRY_NOTE)
            stats = {k: stats[k] + stats2[k] for k in stats}
            try:
                raw = extract_json(raw_text)
            except ValueError:
                raw = {}
                failed += 1
        seconds = time.perf_counter() - t0
        parsed = parse_response(raw, mt)
        doc = MeetingIntelDoc(
            meeting_id=sid,
            config_hash=store.config_hash,
            decisions=parsed.decisions,
            action_items=parsed.action_items,
            questions=parsed.questions,
            disagreements=parsed.disagreements,
            summary=parsed.summary,
        )
        store.write(doc)
        log = {
            "raw_output": raw_text,
            "dropped": parsed.dropped,
            "seconds": round(seconds, 1),
        } | stats
        (store.root / sid / "meeting_intel_log.json").write_text(
            json.dumps(log, ensure_ascii=False, indent=1)
        )
        totals["seconds"] += seconds
        for k in ("prompt_tokens", "output_tokens"):
            totals[k] += stats[k]
        done += 1
    return {
        "model": llm.name,
        "prompt": getattr(llm, "prompt_version", "extract.v1"),
        "thinking": getattr(llm, "thinking", False),
        "clips_done": done,
        "clips_cached": cached,
        "json_failures": failed,
        **{k: round(v, 1) for k, v in totals.items()},
    }
