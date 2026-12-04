from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from auroraworld.contracts.anchors import (
    MODEL_FRAMES,
    anchor_signature,
    clip_cache_relative_path,
    ensure_clip_identity,
    validate_anchor_frames,
    validate_clip_row,
)
from .model_assets import require_model_asset_sha256


ANCHOR_BANK_FORMAT = "auroraworld.anchor_bank.v1"
ANCHOR_CONDITION_FORMAT = "auroraworld.anchor_condition.v1"
BASE_CACHE_FORMAT_VERSION = 2
MASK_VERSION = "wan.sparse_full_video.v1"


def _json_digest(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def cache_config_digest(value: Mapping[str, Any]) -> str:
    return _json_digest(dict(value))


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required cache config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def _metadata(path: Path) -> dict[str, str]:
    with safe_open(path, framework="pt", device="cpu") as handle:
        return dict(handle.metadata() or {})


def _canonical_row(row: Mapping[str, Any], *, require_anchors: bool) -> dict[str, Any]:
    metadata_row = row.get("__metadata_row__") if isinstance(row, Mapping) else None
    source = metadata_row if isinstance(metadata_row, Mapping) else row
    canonical = ensure_clip_identity(dict(source))
    if "anchor_frames" not in canonical and isinstance(row, Mapping):
        anchors = row.get("anchor_frames")
        if isinstance(anchors, torch.Tensor):
            anchors = anchors.detach().cpu().flatten().tolist()
        if anchors is not None:
            canonical["anchor_frames"] = anchors
    validate_clip_row(canonical, require_anchors=require_anchors)
    return canonical


def load_anchor_manifest(path: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Anchor manifest not found: {manifest_path}")
    rows: dict[str, dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {manifest_path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise TypeError(
                    f"Manifest row must be an object at {manifest_path}:{line_number}."
                )
            row = _canonical_row(value, require_anchors=True)
            clip_id = str(row["clip_id"])
            if clip_id in rows:
                raise ValueError(
                    f"Duplicate clip_id {clip_id!r} at {manifest_path}:{line_number}."
                )
            rows[clip_id] = row
    if not rows:
        raise ValueError(f"Anchor manifest is empty: {manifest_path}")
    return rows


def resolve_anchor_row(
    data: Mapping[str, Any],
) -> dict[str, Any]:
    return _canonical_row(data, require_anchors=True)


class AnchorBank:
    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        expected_render_profile: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = _read_json_object(self.root / "anchor_bank_config.json")
        if self.config.get("format_version") != ANCHOR_BANK_FORMAT:
            raise ValueError(
                "Unsupported anchor bank format: "
                f"{self.config.get('format_version')!r}; expected {ANCHOR_BANK_FORMAT!r}."
            )
        render_profile = self.config.get("render_profile")
        if not isinstance(render_profile, str) or not render_profile:
            raise ValueError("anchor_bank_config.json must define a non-empty render_profile.")
        if expected_render_profile is not None and render_profile != expected_render_profile:
            raise ValueError(
                f"Anchor render profile mismatch: expected {expected_render_profile!r}, "
                f"got {render_profile!r}."
            )
        self.render_profile = render_profile

    def path_for_clip(self, clip_id: str) -> Path:
        return self.root / clip_cache_relative_path(clip_id)

    def load(
        self,
        row: Mapping[str, Any],
        *,
        height: int,
        width: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> tuple[tuple[int, ...], torch.Tensor]:
        canonical = _canonical_row(row, require_anchors=True)
        clip_id = str(canonical["clip_id"])
        requested = validate_anchor_frames(canonical["anchor_frames"])
        if not requested:
            return requested, torch.empty(
                (0, 3, int(height), int(width)), device=device, dtype=dtype
            )
        path = self.path_for_clip(clip_id)
        if not path.is_file():
            raise FileNotFoundError(f"Anchor bank entry not found for {clip_id!r}: {path}")

        metadata = _metadata(path)
        expected_metadata = {
            "format_version": ANCHOR_BANK_FORMAT,
            "clip_id": clip_id,
            "render_profile": self.render_profile,
        }
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise ValueError(
                    f"Anchor bank metadata mismatch for {path}: {key}="
                    f"{metadata.get(key)!r}, expected {expected!r}."
                )

        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if keys != {"frame_indices", "rgb"}:
                raise KeyError(
                    f"Anchor bank entry {path} must contain exactly frame_indices and rgb; "
                    f"got {sorted(keys)}."
                )
            frame_indices = handle.get_tensor("frame_indices")
            rgb = handle.get_tensor("rgb")
        if frame_indices.ndim != 1 or frame_indices.dtype not in (torch.int16, torch.int32, torch.int64):
            raise ValueError(f"Invalid frame_indices tensor in {path}: {frame_indices.shape}, {frame_indices.dtype}")
        if rgb.ndim != 4 or rgb.dtype != torch.uint8 or int(rgb.shape[1]) != 3:
            raise ValueError(f"Invalid rgb tensor in {path}: {rgb.shape}, {rgb.dtype}")
        if int(rgb.shape[0]) != int(frame_indices.numel()):
            raise ValueError(f"frame_indices/rgb length mismatch in {path}.")
        if tuple(rgb.shape[-2:]) != (int(height), int(width)):
            raise ValueError(
                f"Anchor resolution mismatch in {path}: got {tuple(rgb.shape[-2:])}, "
                f"expected {(int(height), int(width))}."
            )
        stored = [int(item) for item in frame_indices.tolist()]
        if len(stored) != len(set(stored)):
            raise ValueError(f"Duplicate frame_indices in anchor bank entry: {path}")
        by_frame = {frame: index for index, frame in enumerate(stored)}
        missing = [frame for frame in requested if frame not in by_frame]
        if missing:
            raise KeyError(f"Anchor bank entry {path} is missing requested frames {missing}.")
        ordered = rgb[[by_frame[frame] for frame in requested]]
        ordered = ordered.to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)
        return requested, ordered.to(dtype=dtype)


def condition_profile(config: Mapping[str, Any], anchor_frames: Iterable[int]) -> str:
    anchors = validate_anchor_frames(anchor_frames)
    asset_sha256 = require_model_asset_sha256(
        config,
        context="Anchor condition cache config",
    )
    payload = {
        "render_profile": config["render_profile"],
        **asset_sha256,
        "height": int(config["height"]),
        "width": int(config["width"]),
        "num_frames": int(config.get("num_frames", MODEL_FRAMES)),
        "mask_version": config.get("mask_version", MASK_VERSION),
        "base_cache_digest": config["base_cache_digest"],
        "anchor_frames": list(anchors),
    }
    return _json_digest(payload)


class AnchorConditionCache:
    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        expected_render_profile: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = _read_json_object(self.root / "cache_config.json")
        if self.config.get("format_version") != ANCHOR_CONDITION_FORMAT:
            raise ValueError(
                "Unsupported anchor condition cache format: "
                f"{self.config.get('format_version')!r}; expected {ANCHOR_CONDITION_FORMAT!r}."
            )
        required = (
            "render_profile",
            "vae_sha256",
            "clip_sha256",
            "height",
            "width",
            "num_frames",
            "mask_version",
            "base_cache_digest",
        )
        missing = [key for key in required if self.config.get(key) in (None, "")]
        if missing:
            raise KeyError(f"Anchor condition cache config is missing: {', '.join(missing)}")
        require_model_asset_sha256(
            self.config,
            context="Anchor condition cache config",
        )
        if expected_render_profile is not None and self.config["render_profile"] != expected_render_profile:
            raise ValueError(
                f"Condition render profile mismatch: expected {expected_render_profile!r}, "
                f"got {self.config['render_profile']!r}."
            )

    def profile_for(self, anchor_frames: Iterable[int]) -> str:
        return condition_profile(self.config, anchor_frames)

    def path_for(self, clip_id: str, anchor_frames: Iterable[int]) -> Path:
        profile = self.profile_for(anchor_frames)
        return self.root / profile / clip_cache_relative_path(clip_id)

    def load(self, row: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        canonical = _canonical_row(row, require_anchors=True)
        clip_id = str(canonical["clip_id"])
        anchors = validate_anchor_frames(canonical["anchor_frames"])
        profile = self.profile_for(anchors)
        path = self.path_for(clip_id, anchors)
        if not path.is_file():
            raise FileNotFoundError(
                f"Anchor condition sidecar not found for {clip_id!r}, profile {profile}: {path}"
            )
        metadata = _metadata(path)
        expected_metadata = {
            "format_version": ANCHOR_CONDITION_FORMAT,
            "clip_id": clip_id,
            "render_profile": str(self.config["render_profile"]),
            "condition_profile": profile,
            "anchor_signature": anchor_signature(anchors),
        }
        for key, expected in expected_metadata.items():
            if metadata.get(key) != expected:
                raise ValueError(
                    f"Anchor condition metadata mismatch for {path}: {key}="
                    f"{metadata.get(key)!r}, expected {expected!r}."
                )
        with safe_open(path, framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if keys != {"anchor_frames", "clip_feature", "y"}:
                raise KeyError(
                    f"Condition sidecar {path} must contain exactly anchor_frames, "
                    f"clip_feature and y; got {sorted(keys)}."
                )
            tensors = {key: handle.get_tensor(key) for key in keys}
        stored_anchors = tuple(int(item) for item in tensors["anchor_frames"].tolist())
        if stored_anchors != anchors:
            raise ValueError(
                f"Condition sidecar anchor mismatch for {path}: "
                f"stored {stored_anchors}, expected {anchors}."
            )
        y = tensors["y"]
        clip_feature = tensors["clip_feature"]
        expected_t = ((int(self.config["num_frames"]) - 1) // 4) + 1
        if y.ndim != 5 or tuple(y.shape[:3]) != (1, 20, expected_t):
            raise ValueError(f"Invalid target-only y shape in {path}: {tuple(y.shape)}")
        condition_height = int(self.config["height"])
        condition_width = int(self.config["width"])
        if condition_height % 8 == 0 and condition_width % 8 == 0:
            expected_spatial = (condition_height // 8, condition_width // 8)
            if tuple(y.shape[-2:]) != expected_spatial:
                raise ValueError(
                    f"Condition y resolution mismatch in {path}: "
                    f"{tuple(y.shape[-2:])} != {expected_spatial}."
                )
        if y.dtype != torch.bfloat16:
            raise ValueError(f"Condition y must be bfloat16 in {path}, got {y.dtype}.")
        if tuple(clip_feature.shape) != (1, 257, 1280):
            raise ValueError(f"Invalid clip_feature shape in {path}: {tuple(clip_feature.shape)}")
        if clip_feature.dtype != torch.bfloat16:
            raise ValueError(
                f"Condition clip_feature must be bfloat16 in {path}, got {clip_feature.dtype}."
            )
        return tensors

    def save(
        self,
        row: Mapping[str, Any],
        *,
        y: torch.Tensor,
        clip_feature: torch.Tensor,
    ) -> Path:
        canonical = _canonical_row(row, require_anchors=True)
        clip_id = str(canonical["clip_id"])
        anchors = validate_anchor_frames(canonical["anchor_frames"])
        profile = self.profile_for(anchors)
        path = self.path_for(clip_id, anchors)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "y": y.detach().cpu().to(torch.bfloat16).contiguous(),
            "clip_feature": clip_feature.detach().cpu().to(torch.bfloat16).contiguous(),
            "anchor_frames": torch.tensor(anchors, dtype=torch.int16),
        }
        metadata = {
            "format_version": ANCHOR_CONDITION_FORMAT,
            "clip_id": clip_id,
            "render_profile": str(self.config["render_profile"]),
            "condition_profile": profile,
            "anchor_signature": anchor_signature(anchors),
        }
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        save_file(tensors, str(temporary), metadata=metadata)
        os.replace(temporary, path)
        return path


def write_condition_cache_config(
    root: str | os.PathLike[str],
    *,
    render_profile: str,
    vae_sha256: str,
    clip_sha256: str,
    base_cache_digest: str,
    height: int,
    width: int,
    num_frames: int = MODEL_FRAMES,
    mask_version: str = MASK_VERSION,
) -> Path:
    output_root = Path(root)
    output_root.mkdir(parents=True, exist_ok=True)
    value = {
        "format_version": ANCHOR_CONDITION_FORMAT,
        "render_profile": str(render_profile),
        "vae_sha256": str(vae_sha256).lower(),
        "clip_sha256": str(clip_sha256).lower(),
        "base_cache_digest": str(base_cache_digest),
        "height": int(height),
        "width": int(width),
        "num_frames": int(num_frames),
        "mask_version": str(mask_version),
    }
    require_model_asset_sha256(value, context="Anchor condition cache config")
    path = output_root / "cache_config.json"
    if path.is_file():
        existing = _read_json_object(path)
        if existing != value:
            raise ValueError(
                f"Refusing to reuse anchor condition cache with a different profile: {path}"
            )
        return path
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)
    return path
