"""Experiment configuration: YAML file + dotted overrides, validated with pydantic.

The config hash identifies an experiment. It covers everything except `paths`, so moving
data to another disk does not invalidate cached stage outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

DEFAULT_CONFIG = Path("configs/default.yaml")
_ENV_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(Section):
    data_root: Path
    runs_dir: Path


class Models(Section):
    vad: str | None = None
    diarization: str | None = None
    asr: str | None = None
    translation: str | None = None
    llm: str | None = None


class Config(Section):
    seed: int = 42
    languages: list[str]
    paths: Paths
    models: Models = Models()

    def hash(self) -> str:
        identity = self.model_dump(mode="json", exclude={"paths"})
        blob = json.dumps(identity, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def upstream(self, *unset: str) -> Config:
        """This config with the given model slots unset: the cache key of an earlier stage."""
        models = self.models.model_copy(update=dict.fromkeys(unset))
        return self.model_copy(update={"models": models})


def _expand_env(value: Any) -> Any:
    """Expand ${VAR} and ${VAR:-default} in string values."""
    if isinstance(value, str):
        return _ENV_VAR.sub(lambda m: os.environ.get(m[1], m[2] or ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _apply_override(data: dict[str, Any], override: str) -> None:
    key, sep, raw = override.partition("=")
    if not sep or not key:
        raise ValueError(f"override must look like a.b=value, got {override!r}")
    *parents, leaf = key.split(".")
    node = data
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(raw)


def load_config(path: Path = DEFAULT_CONFIG, overrides: list[str] | None = None) -> Config:
    data = yaml.safe_load(Path(path).read_text()) or {}
    for override in overrides or []:
        _apply_override(data, override)
    return Config.model_validate(_expand_env(data))
