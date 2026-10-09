"""Misinterpretation Guard (LLM): find turns whose English translation changes the meaning.

Same numbered-transcript format as the extraction prompt; the model lists lines where the
English changes a negation, hedge, number, date or who-does-what. Lines are mapped back to
utt_ids; unknown lines and kinds are dropped and counted.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

from bhashameet.meeting_intelligence.extract import MeetingText, build_prompt, extract_json
from bhashameet.schemas import GuardDoc, GuardWarning, Utterance
from bhashameet.store import RunStore

# v1: reasoning written inside JSON strings (invalid JSON); v2: on a 352-line meeting it looped,
# listing unchanged lines until the token limit; v3 caps the list at 15
GUARD_PROMPT = "guard.v3"
MAX_WARNINGS = 15
KINDS = {"negation", "hedge", "number", "date", "person"}


def salvage(text: str) -> dict | None:
    """Complete warning objects from truncated or malformed output (e.g. cut off by max tokens)."""
    found = []
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(obj, dict) and "line" in obj:
            found.append(obj)
    return {"warnings": found} if found else None


def parse_guard(raw: dict, mt: MeetingText) -> tuple[list[GuardWarning], dict[str, int]]:
    out, dropped, seen = [], {}, set()
    for w in raw.get("warnings") or []:
        if not isinstance(w, dict):
            dropped["not an object"] = dropped.get("not an object", 0) + 1
            continue
        line, kind = w.get("line"), str(w.get("kind", "")).strip().lower()
        if not isinstance(line, int) or line not in mt.line_to_utt:
            dropped["unknown line"] = dropped.get("unknown line", 0) + 1
            continue
        if kind not in KINDS:
            dropped["unknown kind"] = dropped.get("unknown kind", 0) + 1
            continue
        key = (line, kind)
        if key in seen:
            continue
        if len(out) >= MAX_WARNINGS:
            dropped["over limit"] = dropped.get("over limit", 0) + 1
            continue
        seen.add(key)
        said, got = str(w.get("original_says", "")).strip(), str(w.get("english_says", "")).strip()
        if said and said.casefold() == got.casefold():  # no change claimed
            dropped["original equals English"] = dropped.get("original equals English", 0) + 1
            continue
        message = f"Original: {said} — English: {got}" if said and got else (said or got)
        out.append(GuardWarning(utt_id=mt.line_to_utt[line], kind=kind, message=message))
    return out, dropped


def guard_meetings(
    llm,
    rows: list[dict],
    utterances_for: Callable[[str], list[Utterance]],
    english_for: Callable[[str], dict[str, str]],
    store: RunStore,
    force: bool = False,
) -> dict:
    done = cached = failed = n_warn = 0
    seconds = 0.0
    for row in rows:
        sid = row["sample_id"]
        if store.exists(sid, GuardDoc.stage) and not force:
            cached += 1
            continue
        mt = build_prompt(utterances_for(sid), english_for(sid), row["lang"], GUARD_PROMPT)
        t0 = time.perf_counter()
        raw, outputs = None, []
        for _ in range(2):  # one retry on invalid JSON
            text, stats = llm.generate(mt.prompt)
            outputs.append(text)
            try:
                raw = extract_json(text)
                break
            except ValueError:
                continue
        seconds += time.perf_counter() - t0
        (store.root / sid).mkdir(parents=True, exist_ok=True)
        log = {"prompt": GUARD_PROMPT, "raw_outputs": outputs} | stats
        if raw is None and (raw := salvage(outputs[-1])) is not None:
            log["salvaged"] = True
        if raw is None:  # no GuardDoc: "not checked" must not look like "no warnings"
            failed += 1
            (store.root / sid / "guard_log.json").write_text(
                json.dumps(log | {"error": "invalid JSON"}, ensure_ascii=False, indent=1)
            )
            continue
        warnings, dropped = parse_guard(raw, mt)
        store.write(GuardDoc(meeting_id=sid, config_hash=store.config_hash, warnings=warnings))
        (store.root / sid / "guard_log.json").write_text(
            json.dumps(log | {"dropped": dropped}, ensure_ascii=False, indent=1)
        )
        done, n_warn = done + 1, n_warn + len(warnings)
    return {
        "model": llm.name,
        "prompt": GUARD_PROMPT,
        "clips_done": done,
        "clips_cached": cached,
        "json_failures": failed,
        "warnings": n_warn,
        "seconds": round(seconds, 1),
    }
