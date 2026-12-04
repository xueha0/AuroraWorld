"""Canonical clip and sparse-anchor contract for the AuroraWorld pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "auroraworld.clip.v1"
MODEL_FRAMES = 81
PAPER_ANCHOR_SLOTS = (0, 20, 40, 60, 80)
ANCHOR_METHOD = "view_delta_v1"

_CLIP_ID = re.compile(
    r"^droid/(?P<split>[a-z0-9_-]+)/(?P<episode>\d{6})/"
    r"(?P<start>\d{6})-(?P<end>\d{6})$"
)
_SPLIT = re.compile(r"^[a-z0-9_-]+$")


def _split_name(row: Mapping[str, Any], explicit: str | None) -> str:
    candidates = [explicit, row.get("split"), row.get("data_type")]
    split = next((str(value).lower() for value in candidates if value is not None), None)
    if not split:
        raise ValueError("DROID clip identity requires split or row['data_type']")
    if not _SPLIT.fullmatch(split):
        raise ValueError(f"Invalid split name {split!r}")
    return split


def ensure_clip_identity(
    row: Mapping[str, Any],
    split: str | None = None,
    *,
    model_frames: int = MODEL_FRAMES,
) -> dict[str, Any]:
    """Return a copy with a stable DROID clip ID and canonical schema fields."""

    output = dict(row)
    schema = output.get("schema_version", SCHEMA_VERSION)
    if schema != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {schema!r}")

    if "episode_index" not in output:
        raise KeyError("DROID clip row is missing 'episode_index'")
    episode = int(output["episode_index"])
    if episode < 0:
        raise ValueError("episode_index must be non-negative")

    length = int(output.get("length", model_frames))
    valid_frames = int(output.get("valid_frames", length))
    start = int(output.get("start_frame", 0))
    end = int(output.get("end_frame", start + valid_frames - 1))
    if start < 0 or end < start:
        raise ValueError(f"Invalid clip range {start}-{end}")
    if end - start + 1 != valid_frames:
        raise ValueError(
            "Clip range must contain exactly valid_frames physical frames: "
            f"{start}-{end} contains {end - start + 1}, got valid_frames={valid_frames}"
        )

    split_name = _split_name(output, split)
    expected_id = f"droid/{split_name}/{episode:06d}/{start:06d}-{end:06d}"
    existing_id = output.get("clip_id")
    if existing_id is not None and str(existing_id) != expected_id:
        raise ValueError(
            f"clip_id {existing_id!r} does not match row identity {expected_id!r}"
        )

    output["schema_version"] = SCHEMA_VERSION
    output["clip_id"] = expected_id
    output["length"] = length
    output["valid_frames"] = valid_frames
    output["start_frame"] = start
    output["end_frame"] = end
    return output


def validate_anchor_frames(
    frames: Sequence[int],
    *,
    model_frames: int = MODEL_FRAMES,
    paper_profile: bool = False,
) -> tuple[int, ...]:
    """Validate generic anchors, optionally enforcing the five-anchor paper profile."""

    if isinstance(frames, (str, bytes)):
        raise TypeError("anchor_frames must be a sequence of integer frame indices")
    anchors = tuple(frames)
    if any(isinstance(frame, bool) or not isinstance(frame, int) for frame in anchors):
        raise TypeError("anchor_frames must contain only integers")
    if tuple(sorted(anchors)) != anchors:
        raise ValueError("anchor_frames must be strictly increasing")
    if len(set(anchors)) != len(anchors):
        raise ValueError("anchor_frames must not contain duplicates")
    if anchors and (anchors[0] < 0 or anchors[-1] >= int(model_frames)):
        raise ValueError(f"anchor_frames must lie in [0, {int(model_frames) - 1}]")
    if paper_profile:
        if len(anchors) != 5:
            raise ValueError("paper profile requires exactly five anchor frames")
        if anchors[0] != 0 or anchors[-1] != int(model_frames) - 1:
            raise ValueError("paper profile requires model slots 0 and 80")
    return anchors


def _validate_state_reference(
    row: Mapping[str, Any], field: str, *, normalized: bool
) -> None:
    if field not in row:
        return
    reference = row[field]
    if not isinstance(reference, Mapping) or not reference.get("data"):
        raise ValueError(f"{field} must be an object containing a data path")
    if reference.get("format") != "xyz_rpy_gripper":
        raise ValueError(f"{field}.format must be 'xyz_rpy_gripper'")
    if reference.get("normalized") is not normalized:
        raise ValueError(f"{field}.normalized must be {normalized}")


def validate_clip_row(
    row: Mapping[str, Any],
    *,
    require_anchors: bool = False,
    paper_profile: bool = False,
    model_frames: int = MODEL_FRAMES,
) -> None:
    """Validate one canonical manifest row without reading referenced payloads."""

    if row.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    match = _CLIP_ID.fullmatch(str(row.get("clip_id", "")))
    if match is None:
        raise ValueError("clip_id must use droid/{split}/{episode}/{start}-{end}")

    required = ("episode_index", "start_frame", "end_frame", "length", "valid_frames")
    missing = [field for field in required if field not in row]
    if missing:
        raise KeyError(f"Clip row is missing fields: {missing}")
    if int(row["length"]) != int(model_frames):
        raise ValueError(f"length must be the {int(model_frames)}-slot model timeline")
    valid_frames = int(row["valid_frames"])
    if not 1 <= valid_frames <= int(model_frames):
        raise ValueError(f"valid_frames must lie in [1, {int(model_frames)}]")

    expected = ensure_clip_identity(row, split=match.group("split"), model_frames=model_frames)
    if expected["clip_id"] != row["clip_id"]:
        raise ValueError("clip_id is inconsistent with the clip fields")
    _validate_state_reference(row, "pred_state", normalized=True)
    _validate_state_reference(row, "pred_state_raw", normalized=False)

    anchors = row.get("anchor_frames")
    if require_anchors and anchors is None:
        raise KeyError("Clip row is missing 'anchor_frames'")
    if anchors is not None:
        validate_anchor_frames(
            anchors, model_frames=model_frames, paper_profile=paper_profile
        )
        method = row.get("anchor_method")
        if not isinstance(method, str) or not method:
            raise ValueError("Rows with anchor_frames require anchor_method")
        if paper_profile and method != ANCHOR_METHOD:
            raise ValueError(f"paper profile requires anchor_method={ANCHOR_METHOD!r}")


def resolve_manifest_path(
    reference: str | os.PathLike[str] | Mapping[str, Any],
    *,
    manifest_path: str | os.PathLike[str] | None = None,
    root: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve a data reference against a manifest parent or an explicit root."""

    if (manifest_path is None) == (root is None):
        raise ValueError("Provide exactly one of manifest_path or root")
    value = reference.get("data") if isinstance(reference, Mapping) else reference
    if value is None:
        raise KeyError(f"Missing data path in {reference!r}")
    path = Path(os.fspath(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    base = Path(manifest_path).expanduser().resolve().parent if manifest_path else Path(root).expanduser().resolve()
    return (base / path).resolve()


def manifest_relative_path(
    path: str | os.PathLike[str], manifest_path: str | os.PathLike[str]
) -> str:
    """Encode a filesystem path as a portable reference relative to a manifest."""

    target = Path(path).expanduser().resolve()
    parent = Path(manifest_path).expanduser().resolve().parent
    return Path(os.path.relpath(target, parent)).as_posix()


def effective_source_frame(frame: int, valid_frames: int) -> int:
    """Map a model-timeline anchor slot to the final available physical frame."""

    frame = int(frame)
    valid_frames = int(valid_frames)
    if frame < 0:
        raise ValueError("frame must be non-negative")
    if valid_frames < 1:
        raise ValueError("valid_frames must be positive")
    return min(frame, valid_frames - 1)


def anchor_signature(frames: Sequence[int]) -> str:
    """Return a short stable signature for an ordered anchor selection."""

    anchors = validate_anchor_frames(frames)
    payload = json.dumps(anchors, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:16]


def clip_cache_relative_path(
    clip_id: str, *, suffix: str = ".safetensors"
) -> Path:
    """Map a canonical clip ID to its profile-local cache path."""

    match = _CLIP_ID.fullmatch(str(clip_id))
    if match is None:
        raise ValueError(f"Invalid canonical clip_id {clip_id!r}")
    if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
        raise ValueError(f"Invalid cache suffix {suffix!r}")
    return (
        Path(match.group("split"))
        / match.group("episode")
        / f"{match.group('start')}-{match.group('end')}{suffix}"
    )
