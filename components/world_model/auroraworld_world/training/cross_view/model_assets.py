from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping


MODEL_ASSET_KEYS = ("vae_sha256", "clip_sha256")
_MODULE_TO_CONFIG_KEY = {
    "vae": "vae_sha256",
    "image": "clip_sha256",
}
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


@lru_cache(maxsize=None)
def _sha256_for_stat(
    resolved_path: str,
    size: int,
    mtime_ns: int,
) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with open(resolved_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    resolved = Path(path).expanduser().resolve()
    try:
        stat = resolved.stat()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Model asset not found: {resolved}") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"Model asset is not a regular file: {resolved}")
    return _sha256_for_stat(str(resolved), int(stat.st_size), int(stat.st_mtime_ns))


def wan_model_asset_sha256(runtime: Mapping[str, Any]) -> dict[str, str]:
    paths = runtime.get("model_path_by_module")
    if not isinstance(paths, Mapping):
        raise KeyError("WAN runtime is missing `model_path_by_module`.")

    missing = [module for module in _MODULE_TO_CONFIG_KEY if not paths.get(module)]
    if missing:
        raise KeyError(
            "WAN runtime must resolve model files for: " + ", ".join(missing)
        )
    return {
        config_key: file_sha256(paths[module])
        for module, config_key in _MODULE_TO_CONFIG_KEY.items()
    }


def require_model_asset_sha256(
    config: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, str]:
    values: dict[str, str] = {}
    for key in MODEL_ASSET_KEYS:
        value = config.get(key)
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise ValueError(f"{context} must contain a 64-character `{key}`.")
        values[key] = value.lower()
    return values


def validate_model_asset_sha256(
    config: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    context: str,
) -> None:
    expected = require_model_asset_sha256(config, context=context)
    current = require_model_asset_sha256(actual, context="Current WAN runtime")
    for key in MODEL_ASSET_KEYS:
        if expected[key] != current[key]:
            raise ValueError(
                f"{context} model asset mismatch for `{key}`: "
                f"expected {expected[key]}, got {current[key]}."
            )
