#!/usr/bin/env python3
"""Render canonical DROID anchors into incremental per-clip Safetensors banks."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[4]

from lagernvs.anchor_bank import (
    CAMERA_MODE,
    AnchorRequest,
    build_render_profile,
    flatten_anchor_requests,
    update_anchor_banks,
)
from auroraworld.contracts.anchors import resolve_manifest_path
from auroraworld.config import expand_config_text
from lagernvs.data.sources.droid_anchor_render_dataset import (
    DroidAnchorRenderDataset,
)
from lagernvs.models.encoder_decoder import EncDec_VitB8
from lagernvs.utils.checkpoint import resolve_checkpoint_path
from lagernvs.utils.io import recursive_merge_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--bank-root",
        type=Path,
        required=True,
        help="Output root dedicated to this renderer profile.",
    )
    parser.add_argument(
        "--config-file",
        default="configs/droid/view_inference.yaml",
        help="LagerNVS model/data config; relative paths first resolve from the current directory.",
    )
    parser.add_argument("--checkpoint", help="Override checkpoint path from config.")
    parser.add_argument(
        "--checkpoint-sha256",
        help="Known checkpoint SHA256; avoids hashing a large checkpoint locally.",
    )
    parser.add_argument("--state-stats", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc
    return rows


def _resolved_config_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    cwd_path = Path.cwd() / path
    return cwd_path if cwd_path.is_file() else PROJECT_ROOT / path


def _required_path(cli_value: Path | None, config_value, name: str) -> Path:
    value = cli_value if cli_value is not None else config_value
    if value is None:
        raise ValueError(f"{name} must be provided by CLI or data.pred_state config")
    return Path(str(value)).expanduser().resolve()


def _apply_path_remap(
    value: str | os.PathLike[str], path_remap: Mapping[str, object] | None
) -> str:
    path = os.fspath(value)
    if not path_remap:
        return path
    source = path_remap.get("src_prefix")
    destination = path_remap.get("dst_prefix")
    if source is None or destination is None or not path.startswith(str(source)):
        return path
    return str(destination) + path[len(str(source)) :]


def _resolve_source_path(
    reference,
    *,
    manifest_path: Path,
    data_root: Path | None,
    path_remap: Mapping[str, object] | None,
) -> Path:
    value = reference.get("data") if isinstance(reference, Mapping) else reference
    if value is None:
        raise KeyError("Missing data path")
    remapped = _apply_path_remap(value, path_remap)
    if data_root is not None:
        return resolve_manifest_path(remapped, root=data_root)
    return resolve_manifest_path(remapped, manifest_path=manifest_path)


def _resolve_pred_state_path(
    reference,
    *,
    manifest_path: Path,
) -> Path:
    # Canonical exporters encode pred-state paths relative to the enriched
    # manifest, independently of the original DROID dataset root.
    return resolve_manifest_path(reference, manifest_path=manifest_path)


def _validate_temporal_source_spec(
    spec,
    *,
    label: str,
    valid_frames: int,
    manifest_path: Path,
    data_root: Path | None,
    path_remap: Mapping[str, object] | None,
    require_parquet: bool = False,
) -> Path:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} must be an object")
    missing = [key for key in ("data", "start_frame", "end_frame") if key not in spec]
    if missing:
        raise KeyError(f"{label} is missing fields: {missing}")
    start = spec["start_frame"]
    end = spec["end_frame"]
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
    ):
        raise TypeError(f"{label} start_frame/end_frame must be integers")
    if start < 0 or end < start:
        raise ValueError(f"{label} has invalid frame range {start}-{end}")
    if end - start + 1 < valid_frames:
        raise ValueError(
            f"{label} provides {end - start + 1} frames, "
            f"but valid_frames={valid_frames}"
        )
    path = _resolve_source_path(
        spec,
        manifest_path=manifest_path,
        data_root=data_root,
        path_remap=path_remap,
    )
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"{label} file is empty: {path}")
    if require_parquet and path.suffix.lower() != ".parquet":
        raise ValueError(f"{label} must reference a .parquet file: {path}")
    return path


def validate_render_inputs(
    rows: Sequence[Mapping[str, object]],
    *,
    manifest_path: Path,
    data_root: Path | None,
    path_remap: Mapping[str, object] | None,
) -> int:
    """Validate files needed for real anchor rendering without decoding media."""

    validated = 0
    for row_index, row in enumerate(rows):
        anchors = row.get("anchor_frames", ())
        if not anchors:
            continue
        clip_id = str(row.get("clip_id", f"row {row_index}"))
        if row.get("source_views") != [0, 1]:
            raise ValueError(
                f"{clip_id} source_views must be exactly [0, 1], "
                f"got {row.get('source_views')!r}"
            )
        target_view = row.get("target_view")
        if isinstance(target_view, bool) or target_view != 2:
            raise ValueError(
                f"{clip_id} target_view must be exactly 2, got {target_view!r}"
            )
        videos = row.get("video")
        if not isinstance(videos, list) or len(videos) < 2:
            raise ValueError(f"{clip_id} video must contain exo view specs 0 and 1")

        valid_frames = int(row["valid_frames"])
        for view_index in (0, 1):
            _validate_temporal_source_spec(
                videos[view_index],
                label=f"{clip_id} video[{view_index}]",
                valid_frames=valid_frames,
                manifest_path=manifest_path,
                data_root=data_root,
                path_remap=path_remap,
            )
        _validate_temporal_source_spec(
            row.get("state"),
            label=f"{clip_id} state",
            valid_frames=valid_frames,
            manifest_path=manifest_path,
            data_root=data_root,
            path_remap=path_remap,
            require_parquet=True,
        )

        pred_ref = row.get("pred_state")
        if not isinstance(pred_ref, Mapping):
            raise ValueError(f"{clip_id} pred_state must be an object")
        if pred_ref.get("normalized") is not True:
            raise ValueError(f"{clip_id} pred_state.normalized must be true")
        pred_path = _resolve_pred_state_path(
            pred_ref,
            manifest_path=manifest_path,
        )
        if not pred_path.is_file():
            raise FileNotFoundError(f"{clip_id} pred_state file not found: {pred_path}")
        if pred_path.suffix.lower() != ".npy":
            raise ValueError(f"{clip_id} pred_state must reference a .npy file")
        try:
            prediction = np.load(pred_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"{clip_id} cannot load pred_state {pred_path}: {exc}"
            ) from exc
        expected_lengths = {valid_frames, int(row["length"])}
        if prediction.ndim != 2 or prediction.shape[1] != 7:
            raise ValueError(
                f"{clip_id} pred_state must have shape [T,7], got {prediction.shape}"
            )
        if prediction.shape[0] not in expected_lengths:
            raise ValueError(
                f"{clip_id} pred_state length must equal valid_frames or model length "
                f"{sorted(expected_lengths)}, got {prediction.shape[0]}"
            )
        if not np.issubdtype(prediction.dtype, np.floating):
            raise ValueError(
                f"{clip_id} pred_state must use a floating dtype, got {prediction.dtype}"
            )
        if not np.isfinite(prediction).all():
            raise ValueError(f"{clip_id} pred_state contains NaN or infinity")
        validated += 1
    return validated


def build_model(cfg, checkpoint_path: Path, device: torch.device):
    model = EncDec_VitB8(
        pretrained_vggt=False,
        pretrained_patch_embed=False,
        attention_to_features_type=cfg.model.attention_to_features_type,
        ray_field_adapter_cfg=cfg.model.get("ray_field_adapter", None),
        state_camera_adapter_cfg=cfg.model.get("state_camera_adapter", None),
        antiblock_refiner_cfg=cfg.model.get("antiblock_refiner", None),
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


class LagerNVSRenderer:
    def __init__(
        self,
        *,
        model,
        rows: Sequence[dict],
        manifest_path: Path,
        image_hw: tuple[int, int],
        pred_state_cfg: dict,
        path_remap,
        frame_cache,
        data_root: Path | None,
        device: torch.device,
        batch_size: int,
        num_workers: int,
    ) -> None:
        self.model = model
        self.rows = rows
        self.manifest_path = manifest_path
        self.image_hw = image_hw
        self.pred_state_cfg = pred_state_cfg
        self.path_remap = path_remap
        self.frame_cache = frame_cache
        self.data_root = data_root
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers

    def render(self, requests: Sequence[AnchorRequest]):
        dataset = DroidAnchorRenderDataset(
            rows=self.rows,
            requests=requests,
            manifest_path=self.manifest_path,
            im_size_hw=self.image_hw,
            pred_state=self.pred_state_cfg,
            path_remap=self.path_remap,
            frame_cache=self.frame_cache,
            data_root=self.data_root,
        )
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )
        offset = 0
        with torch.inference_mode():
            for batch in loader:
                images, rays, _image_ids, camera_tokens, is_valid, ray_meta = batch
                if not bool(torch.all(is_valid)):
                    raise ValueError(
                        "Invalid exo camera baseline in anchor render batch"
                    )
                images = images.to(self.device, non_blocking=True)
                rays = rays.to(self.device, non_blocking=True)
                camera_tokens = camera_tokens.to(self.device, non_blocking=True)
                ray_meta = {
                    key: (
                        value.to(self.device, non_blocking=True)
                        if torch.is_tensor(value)
                        else value
                    )
                    for key, value in ray_meta.items()
                }
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.device.type == "cuda",
                ):
                    output = self.model(
                        images,
                        rays,
                        camera_tokens,
                        num_cond_views=2,
                        ray_meta=ray_meta,
                        camera_mode=CAMERA_MODE,
                    )
                target = output[:, 2, :3].float().clamp(0.0, 1.0)
                target_u8 = (target.mul(255.0).round()).to(torch.uint8).cpu()
                request_batch = requests[offset : offset + target_u8.shape[0]]
                offset += target_u8.shape[0]
                yield request_batch, target_u8
        if offset != len(requests):
            raise RuntimeError(f"Rendered {offset} requests, expected {len(requests)}")


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("--batch-size must be positive and --num-workers non-negative")
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be non-negative")

    manifest_path = args.manifest.expanduser().resolve()
    rows = load_jsonl(manifest_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    config_path = _resolved_config_path(args.config_file).resolve()
    config_text = expand_config_text(
        config_path.read_text(encoding="utf-8"), source=str(config_path)
    )
    cfg = recursive_merge_configs(
        OmegaConf.create(config_text), root_path=str(PROJECT_ROOT)
    )
    pred_cfg = OmegaConf.to_container(cfg.data.pred_state, resolve=True)
    if not pred_cfg.get("enabled", False):
        raise ValueError("Anchor rendering requires data.pred_state.enabled=true")
    if pred_cfg.get("state_type", "state_pose_7d") != "state_pose_7d":
        raise ValueError("Canonical anchor rendering requires 7D RPY predicted state")

    path_remap_node = cfg.data.get("path_remap", None)
    path_remap_config = (
        None
        if path_remap_node is None
        else OmegaConf.to_container(path_remap_node, resolve=True)
    )
    data_root = (
        None if args.data_root is None else args.data_root.expanduser().resolve()
    )
    rows, _requests = flatten_anchor_requests(rows, split=args.split)

    state_stats = _required_path(
        args.state_stats, pred_cfg.get("state_stats_path"), "state statistics"
    )
    calibration = _required_path(
        args.calibration, pred_cfg.get("calibration_path"), "virtual wrist calibration"
    )
    pred_cfg["state_stats_path"] = str(state_stats)
    pred_cfg["calibration_path"] = str(calibration)
    pred_cfg["filter_calibration_outliers"] = False

    checkpoint_ref = args.checkpoint or cfg.get("checkpoint_path", None)
    if checkpoint_ref is None:
        raise ValueError("Checkpoint must be provided by --checkpoint or config")
    resolved_checkpoint = Path(resolve_checkpoint_path(str(checkpoint_ref)))
    if not resolved_checkpoint.is_absolute():
        resolved_checkpoint = PROJECT_ROOT / resolved_checkpoint
    checkpoint_path = resolved_checkpoint.resolve()
    image_hw = tuple(int(value) for value in cfg.data.im_size_hw)
    model_config = OmegaConf.to_container(cfg.model, resolve=True)
    frame_cache_node = cfg.data.get("frame_cache", None)
    frame_cache_config = (
        None
        if frame_cache_node is None
        else OmegaConf.to_container(frame_cache_node, resolve=True)
    )
    render_config = {
        "model": model_config,
        "source_preprocessing": {
            "frame_cache_enabled": bool(
                frame_cache_config and frame_cache_config.get("enabled", False)
            ),
            "frame_cache_image_ext": (
                frame_cache_config.get("image_ext") if frame_cache_config else None
            ),
            "resize": "center_crop_constant_aspect_then_bilinear",
        },
    }
    render_profile, provenance = build_render_profile(
        checkpoint_path=checkpoint_path,
        calibration_path=calibration,
        state_stats_path=state_stats,
        resolution=image_hw,
        render_config=render_config,
        checkpoint_sha256=args.checkpoint_sha256,
    )

    # Preflight and dry-run do not initialize CUDA or deserialize the checkpoint.
    _rows, preflight = update_anchor_banks(
        rows=rows,
        bank_root=args.bank_root.expanduser().resolve(),
        render_profile=render_profile,
        provenance=provenance,
        renderer=None,
        split=args.split,
        dry_run=True,
    )
    if preflight.cached_slots != preflight.requested_slots:
        validate_render_inputs(
            _rows,
            manifest_path=manifest_path,
            data_root=data_root,
            path_remap=path_remap_config,
        )
    if args.dry_run:
        print(
            json.dumps(
                {**asdict(preflight), "render_profile": render_profile}, indent=2
            )
        )
        return
    if preflight.cached_slots == preflight.requested_slots:
        _rows, stats = update_anchor_banks(
            rows=_rows,
            bank_root=args.bank_root.expanduser().resolve(),
            render_profile=render_profile,
            provenance=provenance,
            renderer=None,
            split=args.split,
        )
        print(json.dumps({**asdict(stats), "render_profile": render_profile}, indent=2))
        return

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = build_model(cfg, checkpoint_path, device)
    renderer = LagerNVSRenderer(
        model=model,
        rows=_rows,
        manifest_path=manifest_path,
        image_hw=image_hw,
        pred_state_cfg=pred_cfg,
        path_remap=path_remap_config,
        frame_cache=frame_cache_config,
        data_root=data_root,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    _rows, stats = update_anchor_banks(
        rows=_rows,
        bank_root=args.bank_root.expanduser().resolve(),
        render_profile=render_profile,
        provenance=provenance,
        renderer=renderer,
        split=args.split,
    )
    print(json.dumps({**asdict(stats), "render_profile": render_profile}, indent=2))


if __name__ == "__main__":
    main()
