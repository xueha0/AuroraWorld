"""Incremental, per-clip LagerNVS anchor banks.

This module deliberately contains no model or dataset imports.  The storage and
request-planning code can therefore be tested without a checkpoint or a GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Protocol, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file as _save_safetensors

from auroraworld.contracts.anchors import (
    SCHEMA_VERSION as CLIP_SCHEMA_VERSION,
    clip_cache_relative_path,
    effective_source_frame,
    ensure_clip_identity,
    validate_anchor_frames,
    validate_clip_row,
)


BANK_SCHEMA_VERSION = "auroraworld.anchor_bank.v1"
BANK_CONFIG_NAME = "anchor_bank_config.json"
CAMERA_MODE = "pred_state_hybrid"
RENDER_IMPLEMENTATION_VERSION = "droid_pred_state_hybrid.v1"


@dataclass(frozen=True, slots=True)
class AnchorRequest:
    """One model-timeline anchor requested by a canonical clip row."""

    row_index: int
    clip_id: str
    frame_index: int
    source_frame: int


@dataclass(frozen=True, slots=True)
class BankContents:
    frame_indices: torch.Tensor
    rgb: torch.Tensor
    metadata: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class UpdateStats:
    clips: int
    requested_slots: int
    cached_slots: int
    rendered_slots: int
    created_banks: int
    updated_banks: int
    unchanged_banks: int


class AnchorRenderer(Protocol):
    """Renderer boundary used by both the CUDA implementation and unit tests."""

    def render(
        self, requests: Sequence[AnchorRequest]
    ) -> Iterator[tuple[Sequence[AnchorRequest], torch.Tensor]]:
        """Yield request batches and uint8 RGB tensors with shape [B,3,H,W]."""


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_render_profile(
    *,
    checkpoint_path: Path,
    calibration_path: Path,
    state_stats_path: Path,
    resolution: tuple[int, int],
    render_config: Mapping[str, object],
    checkpoint_sha256: str | None = None,
) -> tuple[str, dict[str, object]]:
    """Return a content-addressed render profile and its full provenance."""

    files = {
        "checkpoint": checkpoint_path,
        "calibration": calibration_path,
        "state_stats": state_stats_path,
    }
    for label, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label} file not found: {path}")

    checkpoint_digest = checkpoint_sha256 or sha256_file(checkpoint_path)
    if len(checkpoint_digest) != 64 or any(
        char not in "0123456789abcdefABCDEF" for char in checkpoint_digest
    ):
        raise ValueError("checkpoint_sha256 must be a 64-character hexadecimal digest")

    provenance: dict[str, object] = {
        "bank_schema": BANK_SCHEMA_VERSION,
        "clip_schema": CLIP_SCHEMA_VERSION,
        "camera_mode": CAMERA_MODE,
        "implementation_version": RENDER_IMPLEMENTATION_VERSION,
        "resolution": [int(resolution[0]), int(resolution[1])],
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": checkpoint_digest.lower(),
        },
        "calibration": {
            "path": str(calibration_path.resolve()),
            "sha256": sha256_file(calibration_path),
        },
        "state_stats": {
            "path": str(state_stats_path.resolve()),
            "sha256": sha256_file(state_stats_path),
        },
        "render_config": dict(render_config),
    }
    # Paths are provenance only.  Moving identical assets must not create a new
    # profile, so the profile identity includes content digests instead.
    profile_identity = {
        "bank_schema": BANK_SCHEMA_VERSION,
        "clip_schema": CLIP_SCHEMA_VERSION,
        "camera_mode": CAMERA_MODE,
        "implementation_version": RENDER_IMPLEMENTATION_VERSION,
        "resolution": provenance["resolution"],
        "checkpoint_sha256": provenance["checkpoint"]["sha256"],
        "calibration_sha256": provenance["calibration"]["sha256"],
        "state_stats_sha256": provenance["state_stats"]["sha256"],
        "render_config": provenance["render_config"],
    }
    digest = hashlib.sha256(
        _canonical_json(profile_identity).encode("utf-8")
    ).hexdigest()
    return f"lagernvs_{digest[:20]}", provenance


def flatten_anchor_requests(
    rows: Iterable[Mapping[str, object]],
    *,
    split: str | None = None,
    model_frames: int = 81,
) -> tuple[list[dict], list[AnchorRequest]]:
    """Validate clip rows and flatten their requested model slots."""

    normalized_rows: list[dict] = []
    requests: list[AnchorRequest] = []
    seen_clips: dict[str, tuple[int, ...]] = {}
    for input_index, input_row in enumerate(rows):
        row = ensure_clip_identity(
            dict(input_row), split=split, model_frames=model_frames
        )
        validate_clip_row(row, require_anchors=True, model_frames=model_frames)
        frames = validate_anchor_frames(row["anchor_frames"], model_frames=model_frames)
        clip_id = str(row["clip_id"])
        previous = seen_clips.get(clip_id)
        if previous is not None:
            if previous != frames:
                raise ValueError(
                    f"Duplicate clip_id {clip_id!r} has conflicting anchor frames: "
                    f"{previous} vs {frames}"
                )
            raise ValueError(f"Duplicate clip_id in manifest: {clip_id!r}")
        seen_clips[clip_id] = frames

        row_index = len(normalized_rows)
        normalized_rows.append(row)
        valid_frames = int(row["valid_frames"])
        requests.extend(
            AnchorRequest(
                row_index=row_index,
                clip_id=clip_id,
                frame_index=int(frame),
                source_frame=effective_source_frame(frame, valid_frames),
            )
            for frame in frames
        )
    return normalized_rows, requests


def bank_path(bank_root: Path, clip_id: str) -> Path:
    """Resolve a clip pack under a bank root dedicated to one render profile."""

    return bank_root / clip_cache_relative_path(clip_id)


def _bank_config_payload(
    render_profile: str, provenance: Mapping[str, object]
) -> dict[str, object]:
    return {
        "format_version": BANK_SCHEMA_VERSION,
        "render_profile": render_profile,
        "provenance": dict(provenance),
    }


def validate_bank_root(bank_root: Path, render_profile: str) -> dict | None:
    config_path = bank_root / BANK_CONFIG_NAME
    if not config_path.exists():
        return None
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format_version") != BANK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported anchor bank format in {config_path}: "
            f"{payload.get('format_version')!r}"
        )
    if payload.get("render_profile") != render_profile:
        raise ValueError(
            f"Anchor bank root render profile mismatch in {config_path}: "
            f"{payload.get('render_profile')!r} != {render_profile!r}"
        )
    return payload


def ensure_bank_root(
    bank_root: Path,
    render_profile: str,
    provenance: Mapping[str, object],
) -> None:
    existing = validate_bank_root(bank_root, render_profile)
    if existing is not None:
        return
    bank_root.mkdir(parents=True, exist_ok=True)
    path = bank_root / BANK_CONFIG_NAME
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                _bank_config_payload(render_profile, provenance),
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_bank_tensors(path: Path, frames: torch.Tensor, rgb: torch.Tensor) -> None:
    if frames.ndim != 1 or frames.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError(
            f"Invalid frame_indices in {path}: {frames.shape}, {frames.dtype}"
        )
    if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.dtype != torch.uint8:
        raise ValueError(f"Invalid rgb tensor in {path}: {rgb.shape}, {rgb.dtype}")
    if frames.shape[0] != rgb.shape[0]:
        raise ValueError(
            f"frame_indices/rgb length mismatch in {path}: "
            f"{frames.shape[0]} != {rgb.shape[0]}"
        )
    frame_values = [int(value) for value in frames.tolist()]
    if frame_values != sorted(set(frame_values)):
        raise ValueError(f"frame_indices must be sorted and unique in {path}")


def load_bank(
    path: Path,
    *,
    expected_clip_id: str | None = None,
    expected_render_profile: str | None = None,
) -> BankContents | None:
    if not path.exists():
        return None
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        frame_indices = handle.get_tensor("frame_indices")
        rgb = handle.get_tensor("rgb")
    if metadata.get("format_version") != BANK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported anchor bank schema in {path}: "
            f"{metadata.get('format_version')!r}"
        )
    if expected_clip_id is not None and metadata.get("clip_id") != expected_clip_id:
        raise ValueError(
            f"Anchor bank clip_id mismatch in {path}: "
            f"{metadata.get('clip_id')!r} != {expected_clip_id!r}"
        )
    if (
        expected_render_profile is not None
        and metadata.get("render_profile") != expected_render_profile
    ):
        raise ValueError(
            f"Anchor bank render profile mismatch in {path}: "
            f"{metadata.get('render_profile')!r} != {expected_render_profile!r}"
        )
    _validate_bank_tensors(path, frame_indices, rgb)
    return BankContents(frame_indices=frame_indices, rgb=rgb, metadata=metadata)


def _atomic_save(
    tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, str], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.safetensors")
    try:
        _save_safetensors(dict(tensors), str(temporary), metadata=dict(metadata))
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def append_bank(
    path: Path,
    *,
    clip_id: str,
    render_profile: str,
    provenance: Mapping[str, object],
    frame_indices: Sequence[int],
    rgb: torch.Tensor,
) -> tuple[int, int]:
    """Append slots to a bank and return (old_count, new_count)."""

    new_frames = torch.as_tensor(frame_indices, dtype=torch.int16, device="cpu")
    new_rgb = rgb.detach().to(device="cpu")
    _validate_bank_tensors(path, new_frames, new_rgb)

    existing = load_bank(
        path,
        expected_clip_id=clip_id,
        expected_render_profile=render_profile,
    )
    if existing is None:
        old_count = 0
        all_frames = new_frames
        all_rgb = new_rgb
    else:
        old_count = int(existing.frame_indices.shape[0])
        existing_map = {
            int(frame): existing.rgb[index]
            for index, frame in enumerate(existing.frame_indices.tolist())
        }
        for index, frame in enumerate(new_frames.tolist()):
            frame = int(frame)
            if frame in existing_map:
                if not torch.equal(existing_map[frame], new_rgb[index]):
                    raise ValueError(
                        f"Refusing to replace cached frame {frame} with different pixels "
                        f"in {path}"
                    )
            else:
                existing_map[frame] = new_rgb[index]
        ordered = sorted(existing_map)
        all_frames = torch.tensor(ordered, dtype=torch.int16)
        all_rgb = torch.stack([existing_map[frame] for frame in ordered])

    metadata = {
        "format_version": BANK_SCHEMA_VERSION,
        "clip_schema_version": CLIP_SCHEMA_VERSION,
        "clip_id": clip_id,
        "render_profile": render_profile,
        "provenance": _canonical_json(provenance),
    }
    _atomic_save(
        {"frame_indices": all_frames.contiguous(), "rgb": all_rgb.contiguous()},
        metadata,
        path,
    )
    return old_count, int(all_frames.shape[0])


def update_anchor_banks(
    *,
    rows: Sequence[Mapping[str, object]],
    bank_root: Path,
    render_profile: str,
    provenance: Mapping[str, object],
    renderer: AnchorRenderer | None,
    split: str | None = None,
    model_frames: int = 81,
    dry_run: bool = False,
) -> tuple[list[dict], UpdateStats]:
    """Render only missing slots and atomically extend the affected clip banks."""

    normalized_rows, requests = flatten_anchor_requests(
        rows, split=split, model_frames=model_frames
    )
    validate_bank_root(bank_root, render_profile)
    existing_by_clip: dict[str, BankContents | None] = {}
    missing: list[AnchorRequest] = []
    for request in requests:
        if request.clip_id not in existing_by_clip:
            path = bank_path(bank_root, request.clip_id)
            existing_by_clip[request.clip_id] = load_bank(
                path,
                expected_clip_id=request.clip_id,
                expected_render_profile=render_profile,
            )
        bank = existing_by_clip[request.clip_id]
        cached = (
            set() if bank is None else set(int(v) for v in bank.frame_indices.tolist())
        )
        if request.frame_index not in cached:
            missing.append(request)

    cached_slots = len(requests) - len(missing)
    if dry_run:
        stats = UpdateStats(
            clips=len(normalized_rows),
            requested_slots=len(requests),
            cached_slots=cached_slots,
            rendered_slots=0,
            created_banks=0,
            updated_banks=0,
            unchanged_banks=len(normalized_rows),
        )
        return normalized_rows, stats
    if not missing:
        # DiffSynth validates the profile-level config before looking at clip
        # rows, including for the zero-anchor ablation.  Materialize that config
        # without creating any per-clip pack or invoking the renderer.
        ensure_bank_root(bank_root, render_profile, provenance)
        stats = UpdateStats(
            clips=len(normalized_rows),
            requested_slots=len(requests),
            cached_slots=cached_slots,
            rendered_slots=0,
            created_banks=0,
            updated_banks=0,
            unchanged_banks=len(normalized_rows),
        )
        return normalized_rows, stats
    if renderer is None:
        raise ValueError("renderer is required when anchor slots are missing")
    ensure_bank_root(bank_root, render_profile, provenance)

    missing_keys = {
        (request.clip_id, request.frame_index): request for request in missing
    }
    seen_keys: set[tuple[str, int]] = set()
    buffered: dict[str, list[tuple[int, torch.Tensor]]] = {}
    expected_by_clip: dict[str, int] = {}
    for request in missing:
        expected_by_clip[request.clip_id] = expected_by_clip.get(request.clip_id, 0) + 1

    created = 0
    updated = 0
    rendered = 0
    for request_batch, rgb_batch in renderer.render(missing):
        request_batch = list(request_batch)
        if rgb_batch.ndim != 4 or rgb_batch.shape[0] != len(request_batch):
            raise ValueError(
                "Renderer output must have shape [len(request_batch),3,H,W], got "
                f"{tuple(rgb_batch.shape)} for {len(request_batch)} requests"
            )
        if rgb_batch.dtype != torch.uint8 or rgb_batch.shape[1] != 3:
            raise ValueError(
                f"Renderer output must be uint8 RGB [B,3,H,W], got "
                f"{rgb_batch.dtype} {tuple(rgb_batch.shape)}"
            )
        for index, request in enumerate(request_batch):
            key = (request.clip_id, request.frame_index)
            if key not in missing_keys:
                raise ValueError(f"Renderer returned an unrequested anchor: {key}")
            if key in seen_keys:
                raise ValueError(f"Renderer returned anchor more than once: {key}")
            if request != missing_keys[key]:
                raise ValueError(
                    f"Renderer changed request metadata for anchor {key}: "
                    f"{request} != {missing_keys[key]}"
                )
            seen_keys.add(key)
            buffered.setdefault(request.clip_id, []).append(
                (request.frame_index, rgb_batch[index].cpu())
            )
            rendered += 1

            values = buffered[request.clip_id]
            if len(values) == expected_by_clip[request.clip_id]:
                values.sort(key=lambda item: item[0])
                path = bank_path(bank_root, request.clip_id)
                old_count, _new_count = append_bank(
                    path,
                    clip_id=request.clip_id,
                    render_profile=render_profile,
                    provenance=provenance,
                    frame_indices=[item[0] for item in values],
                    rgb=torch.stack([item[1] for item in values]),
                )
                if old_count == 0:
                    created += 1
                else:
                    updated += 1
                del buffered[request.clip_id]

    if seen_keys != set(missing_keys):
        absent = sorted(set(missing_keys) - seen_keys)
        raise RuntimeError(
            f"Renderer did not return all requested anchors; missing {len(absent)}: "
            f"{absent[:5]}"
        )
    if buffered:
        raise RuntimeError(
            f"Internal error: unflushed anchor buffers: {sorted(buffered)}"
        )

    changed = created + updated
    stats = UpdateStats(
        clips=len(normalized_rows),
        requested_slots=len(requests),
        cached_slots=cached_slots,
        rendered_slots=rendered,
        created_banks=created,
        updated_banks=updated,
        unchanged_banks=len(normalized_rows) - changed,
    )
    return normalized_rows, stats
