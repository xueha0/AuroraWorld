#!/usr/bin/env python3
"""Build selection-dependent Stage2 y/CLIP sidecars from an AnchorBank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from auroraworld.contracts.anchors import validate_anchor_frames
from diffsynth.diffusion.parsers import prepare_wan_runtime
from diffsynth.pipelines.wan_video import (
    WanVideoUnit_ImageEmbedderCLIP,
    WanVideoUnit_ImageEmbedderVAE,
)
from auroraworld_world.training.cross_view.anchors import (
    BASE_CACHE_FORMAT_VERSION,
    AnchorBank,
    AnchorConditionCache,
    cache_config_digest,
    load_anchor_manifest,
    write_condition_cache_config,
)
from auroraworld_world.training.cross_view.model_assets import (
    validate_model_asset_sha256,
    wan_model_asset_sha256,
)
from auroraworld_world.training.wan_training_module import WanTrainingModule


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--anchor_bank_root", default=None)
    parser.add_argument("--base_cache_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--model_paths", required=True)
    parser.add_argument(
        "--load_modules", default="dit,vae,image", help="Must include dit, vae and image."
    )
    parser.add_argument("--model_id_with_origin_paths", default=None)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--vae_tiled", action="store_true")
    parser.add_argument("--vae_tile_size", default="34,34")
    parser.add_argument("--vae_tile_stride", default="18,16")
    return parser


def _pair(value: str, name: str) -> tuple[int, int]:
    parts = str(value).replace("x", ",").split(",")
    if len(parts) != 2:
        raise ValueError(f"{name} must be H,W, got {value!r}.")
    pair = tuple(int(item.strip()) for item in parts)
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{name} must contain positive values, got {value!r}.")
    return pair


def index_base_cache(
    root: Path,
    runtime_asset_sha256: dict[str, str],
) -> tuple[dict[str, Path], dict, tuple[int, int]]:
    config_path = root / "cache_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Base cache config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("cache_format_version") != BASE_CACHE_FORMAT_VERSION:
        raise ValueError(
            f"Expected base cache format {BASE_CACHE_FORMAT_VERSION}, got "
            f"{config.get('cache_format_version')!r}."
        )
    if config.get("selection_independent") is not True:
        raise ValueError("Base cache must declare selection_independent=true.")
    validate_model_asset_sha256(
        config,
        runtime_asset_sha256,
        context="Base cache config",
    )

    index: dict[str, Path] = {}
    actual_resolution: tuple[int, int] | None = None
    for path in sorted(root.glob("*/*.pth")):
        sample = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(sample, dict) or not sample.get("clip_id"):
            raise ValueError(f"Base cache entry has no clip_id: {path}")
        clip_id = str(sample["clip_id"])
        if clip_id in index:
            raise ValueError(
                f"Duplicate base cache clip_id {clip_id!r}: {index[clip_id]} and {path}"
            )
        try:
            sample_resolution = (int(sample["height"]), int(sample["width"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Base cache entry has invalid height/width: {path}"
            ) from exc
        if min(sample_resolution) <= 0:
            raise ValueError(
                f"Base cache entry has invalid resolution {sample_resolution}: {path}"
            )
        source_first = sample.get("source_first_frames")
        if not isinstance(source_first, torch.Tensor) or source_first.ndim != 4:
            raise ValueError(
                f"Base cache entry must contain source_first_frames (V,3,H,W): {path}"
            )
        if tuple(source_first.shape[-2:]) != sample_resolution:
            raise ValueError(
                f"Base cache source_first_frames resolution mismatch at {path}: "
                f"{tuple(source_first.shape[-2:])} != {sample_resolution}."
            )
        if actual_resolution is None:
            actual_resolution = sample_resolution
        elif sample_resolution != actual_resolution:
            raise ValueError(
                "Base cache entries must share one resolved video size; "
                f"got {sample_resolution} at {path}, expected {actual_resolution}."
            )
        index[clip_id] = path
    if not index:
        raise ValueError(f"No base cache entries found under {root}")
    assert actual_resolution is not None
    return index, config, actual_resolution


def anchor_bank_resolution(bank: AnchorBank) -> tuple[int, int]:
    provenance = bank.config.get("provenance")
    resolution = provenance.get("resolution") if isinstance(provenance, dict) else None
    if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
        raise ValueError(
            "AnchorBank provenance must define its native resolution as [height, width]."
        )
    try:
        native_resolution = tuple(int(item) for item in resolution)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid AnchorBank provenance resolution: {resolution!r}."
        ) from exc
    if min(native_resolution) <= 0:
        raise ValueError(
            f"Invalid AnchorBank provenance resolution: {resolution!r}."
        )
    return native_resolution


def build_model(args, runtime) -> WanTrainingModule:
    model = WanTrainingModule(
        model_paths=json.dumps(runtime["model_paths"]),
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=runtime["tokenizer_path"],
        trainable_models=None,
        modules=runtime["modules"],
        device=args.device,
        task="cross_view_stage1",
        num_history_frames=1,
    )
    model.eval()
    model.requires_grad_(False)
    model.pipe.eval()
    return model


@torch.no_grad()
def build_in_memory_anchor_condition(
    model: WanTrainingModule,
    source_first: torch.Tensor,
    anchor_frames,
    anchor_rgb: torch.Tensor,
    *,
    height: int,
    width: int,
    num_frames: int,
    tiled: bool = False,
    tile_size: tuple[int, int] = (34, 34),
    tile_stride: tuple[int, int] = (18, 16),
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(source_first, torch.Tensor) or source_first.ndim != 4:
        raise ValueError("source_first must have shape (V,3,H,W)")
    anchors = validate_anchor_frames(anchor_frames)
    if anchor_rgb.shape != (len(anchors), 3, height, width):
        raise ValueError(
            "anchor_rgb must have shape "
            f"({len(anchors)},3,{height},{width}), got {tuple(anchor_rgb.shape)}"
        )
    anchor_rgb = anchor_rgb.to(
        device=model.pipe.device, dtype=model.pipe.torch_dtype
    )
    source_first = source_first.to(
        device=model.pipe.device, dtype=model.pipe.torch_dtype
    )
    target = torch.zeros(
        1,
        3,
        num_frames,
        height,
        width,
        device=model.pipe.device,
        dtype=model.pipe.torch_dtype,
    )
    for frame_index, image in zip(anchors, anchor_rgb, strict=True):
        target[0, :, frame_index] = image

    y = WanVideoUnit_ImageEmbedderVAE().process(
        model.pipe,
        input_video=target,
        num_frames=num_frames,
        num_history_frames=1,
        num_tail_frames=0,
        anchor_frame_indices=list(anchors),
        height=height,
        width=width,
        tiled=tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )["y"]

    clip_video = torch.zeros(
        int(source_first.shape[0]) + 1,
        3,
        1,
        height,
        width,
        device=model.pipe.device,
        dtype=model.pipe.torch_dtype,
    )
    clip_video[:-1, :, 0] = source_first
    clip_video[-1, :, 0] = target[0, :, 0]
    clip_feature = WanVideoUnit_ImageEmbedderCLIP().process(
        model.pipe,
        input_video=clip_video,
        height=height,
        width=width,
        num_history_frames=1,
    )["clip_feature"]
    return y, clip_feature


@torch.no_grad()
def build_one(
    model: WanTrainingModule,
    bank: AnchorBank | None,
    row: dict,
    base_sample: dict,
    *,
    height: int,
    width: int,
    num_frames: int,
    tiled: bool,
    tile_size: tuple[int, int],
    tile_stride: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    source_first = base_sample.get("source_first_frames")
    if not isinstance(source_first, torch.Tensor) or source_first.ndim != 4:
        raise ValueError(
            f"Base cache {row['clip_id']!r} must contain source_first_frames (V,3,H,W)."
        )
    if tuple(source_first.shape[-2:]) != (height, width):
        raise ValueError(
            f"Source frame resolution mismatch for {row['clip_id']!r}: "
            f"{tuple(source_first.shape[-2:])} != {(height, width)}."
        )
    anchors = validate_anchor_frames(row["anchor_frames"])
    if anchors:
        if bank is None:
            raise ValueError("Non-empty anchor_frames require --anchor_bank_root.")
        native_height, native_width = anchor_bank_resolution(bank)
        anchors, anchor_rgb = bank.load(
            row,
            height=native_height,
            width=native_width,
            device=model.pipe.device,
            dtype=torch.float32,
        )
        if (native_height, native_width) != (height, width):
            anchor_rgb = F.interpolate(
                anchor_rgb,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        anchor_rgb = anchor_rgb.to(dtype=model.pipe.torch_dtype)
    else:
        anchor_rgb = torch.empty(
            0, 3, height, width, device=model.pipe.device, dtype=model.pipe.torch_dtype
        )
    return build_in_memory_anchor_condition(
        model,
        source_first,
        anchors,
        anchor_rgb,
        height=height,
        width=width,
        num_frames=num_frames,
        tiled=tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must lie in [0, num_shards).")
    if args.num_frames != 81:
        raise ValueError("The paper Stage2 condition cache requires num_frames=81.")
    tile_size = _pair(args.vae_tile_size, "vae_tile_size")
    tile_stride = _pair(args.vae_tile_stride, "vae_tile_stride")
    runtime = prepare_wan_runtime(
        args.model_paths,
        args.load_modules,
        ["video"],
    )
    bases = {str(item).partition(":")[0].strip().lower() for item in runtime["modules"]}
    missing = {"dit", "vae", "image"} - bases
    if missing:
        raise ValueError(f"Condition caching requires modules: {sorted(missing)}")
    model_asset_sha256 = wan_model_asset_sha256(runtime)
    rows = list(load_anchor_manifest(args.manifest_path).values())
    base_index, base_config, actual_resolution = index_base_cache(
        Path(args.base_cache_root),
        model_asset_sha256,
    )
    for key, expected in (
        ("height", args.height),
        ("width", args.width),
        ("num_frames", args.num_frames),
    ):
        if int(base_config.get(key, -1)) != int(expected):
            raise ValueError(
                f"Base cache {key}={base_config.get(key)!r} does not match "
                f"condition builder value {expected!r}."
            )
    needs_bank = any(bool(row["anchor_frames"]) for row in rows)
    if needs_bank and not args.anchor_bank_root:
        raise ValueError("The manifest has non-empty anchors; pass --anchor_bank_root.")
    bank = AnchorBank(args.anchor_bank_root) if args.anchor_bank_root else None
    render_profile = bank.render_profile if bank is not None else "no-render"
    actual_height, actual_width = actual_resolution
    write_condition_cache_config(
        args.output_root,
        render_profile=render_profile,
        vae_sha256=model_asset_sha256["vae_sha256"],
        clip_sha256=model_asset_sha256["clip_sha256"],
        base_cache_digest=cache_config_digest(base_config),
        height=actual_height,
        width=actual_width,
        num_frames=args.num_frames,
    )
    cache = AnchorConditionCache(
        args.output_root, expected_render_profile=render_profile
    )
    selected = rows[args.shard_index :: args.num_shards]
    model = build_model(args, runtime)
    for row in tqdm(selected, desc=f"anchor-condition:{args.shard_index}"):
        existing = cache.path_for(row["clip_id"], row["anchor_frames"])
        if args.skip_existing and existing.is_file():
            cache.load(row)
            continue
        base_path = base_index.get(row["clip_id"])
        if base_path is None:
            raise KeyError(f"No base cache entry for clip_id {row['clip_id']!r}.")
        base_sample = torch.load(base_path, map_location="cpu", weights_only=False)
        y, clip_feature = build_one(
            model,
            bank,
            row,
            base_sample,
            height=actual_height,
            width=actual_width,
            num_frames=args.num_frames,
            tiled=args.vae_tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        cache.save(row, y=y, clip_feature=clip_feature)


if __name__ == "__main__":
    main()
