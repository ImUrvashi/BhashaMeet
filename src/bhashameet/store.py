"""On-disk store for stage outputs: <runs_dir>/<config_hash>/<meeting_id>/<stage>.json."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TypeVar

from bhashameet.schemas import StageDoc

Doc = TypeVar("Doc", bound=StageDoc)


class RunStore:
    def __init__(self, runs_dir: Path, config_hash: str):
        self.root = Path(runs_dir) / config_hash
        self.config_hash = config_hash

    def path(self, meeting_id: str, stage: str) -> Path:
        return self.root / meeting_id / f"{stage}.json"

    def exists(self, meeting_id: str, stage: str) -> bool:
        return self.path(meeting_id, stage).is_file()

    def write(self, doc: StageDoc) -> Path:
        if doc.config_hash != self.config_hash:
            raise ValueError(f"doc hash {doc.config_hash} != store hash {self.config_hash}")
        target = self.path(doc.meeting_id, doc.stage)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file and rename, so a crash never leaves a half-written JSON.
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(doc.model_dump_json(indent=2))
        os.replace(tmp, target)
        return target

    def read(self, meeting_id: str, doc_type: type[Doc]) -> Doc:
        path = self.path(meeting_id, doc_type.stage)
        return doc_type.model_validate_json(path.read_text(encoding="utf-8"))
