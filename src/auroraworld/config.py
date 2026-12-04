"""Strict path expansion for public AuroraWorld YAML/JSON configs."""

from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import yaml


ROOT_ENVIRONMENT = {
    "data_root": "AURORAWORLD_DATA_ROOT",
    "weights_root": "AURORAWORLD_WEIGHTS_ROOT",
    "run_root": "AURORAWORLD_RUN_ROOT",
}
_UNRESOLVED = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


def expand_config_text(text: str, *, source: str = "config") -> str:
    expanded = os.path.expandvars(text)
    unresolved = sorted(set(_UNRESOLVED.findall(expanded)))
    if unresolved:
        raise ValueError(
            f"{source} contains unresolved environment variables: "
            + ", ".join(unresolved)
        )
    return expanded


def load_expanded_config(path: str | os.PathLike[str]) -> dict:
    config_path = Path(path).expanduser().resolve()
    text = expand_config_text(config_path.read_text(encoding="utf-8"), source=str(config_path))
    if config_path.suffix.lower() == ".json":
        value = json.loads(text)
    elif config_path.suffix.lower() in (".yaml", ".yml"):
        value = yaml.safe_load(text)
    else:
        raise ValueError(f"Config must be JSON or YAML: {config_path}")
    if not isinstance(value, dict):
        raise TypeError(f"Config root must be a mapping: {config_path}")
    return value


@contextmanager
def resolved_config_path(path: str | os.PathLike[str]) -> Iterator[str]:
    source = Path(path).expanduser().resolve()
    text = expand_config_text(source.read_text(encoding="utf-8"), source=str(source))
    suffix = source.suffix if source.suffix.lower() in (".json", ".yaml", ".yml") else ".yaml"
    handle = tempfile.NamedTemporaryFile(
        mode="w", suffix=suffix, prefix="auroraworld-config-", delete=False, encoding="utf-8"
    )
    try:
        with handle:
            handle.write(text)
        yield handle.name
    finally:
        Path(handle.name).unlink(missing_ok=True)
