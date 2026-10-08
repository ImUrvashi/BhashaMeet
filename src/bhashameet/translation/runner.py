"""Translate stored transcripts (system ASR output or gold) into TranslationDocs."""

from __future__ import annotations

import time
from collections.abc import Callable

from bhashameet.schemas import Translation, TranslationDoc, Utterance
from bhashameet.store import RunStore
from bhashameet.translation.models import Translator


def translate_clips(
    translator: Translator,
    rows: list[dict],
    utterances_for: Callable[[str], list[Utterance]],
    source_text: Callable[[Utterance], str],
    store: RunStore,
    force: bool = False,
) -> dict:
    """Translate all utterances of the given clips; one translator call per language."""
    todo = [r for r in rows if force or not store.exists(r["sample_id"], TranslationDoc.stage)]
    utts = {r["sample_id"]: utterances_for(r["sample_id"]) for r in todo}
    texts = {(sid, u.utt_id): source_text(u).strip() for sid, us in utts.items() for u in us}
    lang_of = {r["sample_id"]: r["lang"] for r in todo}
    by_lang: dict[str, list[tuple[str, str]]] = {}
    for key, text in texts.items():
        if text:  # empty source -> empty translation
            by_lang.setdefault(lang_of[key[0]], []).append(key)
    out: dict[tuple[str, str], str] = {}
    t0 = time.perf_counter()
    if hasattr(translator, "translate_meeting"):  # context model: one call per meeting, in order
        for sid, us in utts.items():
            keys = [(sid, u.utt_id) for u in us if texts[(sid, u.utt_id)]]
            turns = [(u.speaker, texts[(sid, u.utt_id)]) for u in us if texts[(sid, u.utt_id)]]
            translated = translator.translate_meeting(turns, lang_of[sid])
            out |= dict(zip(keys, translated, strict=True))
    else:
        for lang, keys in sorted(by_lang.items()):
            translated = translator.translate([texts[k] for k in keys], lang)
            out |= dict(zip(keys, translated, strict=True))
    proc_s = time.perf_counter() - t0
    for r in todo:
        sid = r["sample_id"]
        translations = [
            Translation(
                utt_id=u.utt_id,
                src_lang=u.lang,
                tgt_lang="en",
                source=texts[(sid, u.utt_id)],
                text=out.get((sid, u.utt_id), ""),
            )
            for u in utts[sid]
        ]
        store.write(
            TranslationDoc(meeting_id=sid, config_hash=store.config_hash, translations=translations)
        )
    n = sum(1 for k in texts if texts[k])
    return {
        "model": translator.name,
        "clips_done": len(todo),
        "clips_cached": len(rows) - len(todo),
        "utterances": n,
        "proc_s": round(proc_s, 1),
        "s_per_utt": round(proc_s / n, 4) if n else None,
    } | getattr(translator, "stats", {})
