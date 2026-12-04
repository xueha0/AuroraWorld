from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from auroraworld.config import expand_config_text, resolved_config_path
from auroraworld.contracts import resolve_manifest_path
from auroraworld_world.inference.world_runtime import (
    build_config,
    parse_args as parse_stage2_args,
)
from auroraworld_world.inference.source_only import (
    generate_source_only,
    initialize_model,
    source_only_config,
)
from auroraworld_world.inference.video_io import save_video_tensor
from auroraworld_world.tools.build_anchor_condition_cache import (
    build_in_memory_anchor_condition,
)
from auroraworld_world.tools.build_cross_view_geometry_sidecar_cache import (
    build_lagernvs_source_camera_context,
)
from diffsynth.core import UnifiedDataset
from lagernvs.anchor_bank import flatten_anchor_requests
from lagernvs.commands.render_droid_anchor_bank import (
    LagerNVSRenderer,
    build_model as build_lagernvs_model,
)
from lagernvs.utils.checkpoint import resolve_checkpoint_path
from lagernvs.utils.io import recursive_merge_configs


PROJECT_ROOT = Path(__file__).resolve().parents[4]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run source-only LagerNVS-to-Wan inference without anchor files."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--view-config", required=True, type=Path)
    parser.add_argument("--world-config", required=True, type=Path)
    parser.add_argument("--lagernvs-checkpoint", required=True)
    parser.add_argument("--stage2-checkpoint", required=True)
    parser.add_argument("--wan-model", required=True)
    parser.add_argument("--state-stats", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--quality", type=int, default=9)
    return parser


def load_single_row(path: Path) -> dict:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 1:
        raise ValueError(f"Source-only inference expects one manifest row, got {len(rows)}")
    return rows[0]


def load_view_config(path: Path):
    text = expand_config_text(path.read_text(encoding="utf-8"), source=str(path))
    return recursive_merge_configs(
        OmegaConf.create(text),
        root_path=str(PROJECT_ROOT),
    )


def collect_rendered_anchors(renderer, requests) -> torch.Tensor:
    batches = [rgb for _request_batch, rgb in renderer.render(requests)]
    if not batches:
        return torch.empty(0, 3, *renderer.image_hw, dtype=torch.uint8)
    return torch.cat(batches, dim=0)


def render_anchors_in_memory(
    args: argparse.Namespace,
    row: dict,
) -> tuple[dict, torch.Tensor, tuple[int, int]]:
    manifest_path = args.manifest.expanduser().resolve()
    rows, requests = flatten_anchor_requests([row])
    cfg = load_view_config(args.view_config.expanduser().resolve())
    pred_cfg = OmegaConf.to_container(cfg.data.pred_state, resolve=True)
    pred_cfg["state_stats_path"] = str(args.state_stats.expanduser().resolve())
    pred_cfg["calibration_path"] = str(args.calibration.expanduser().resolve())
    pred_cfg["filter_calibration_outliers"] = False
    checkpoint = Path(resolve_checkpoint_path(args.lagernvs_checkpoint)).expanduser().resolve()
    image_hw = tuple(int(value) for value in cfg.data.im_size_hw)
    device = torch.device(args.device)
    model = build_lagernvs_model(cfg, checkpoint, device)
    renderer = LagerNVSRenderer(
        model=model,
        rows=rows,
        manifest_path=manifest_path,
        image_hw=image_hw,
        pred_state_cfg=pred_cfg,
        path_remap=None,
        frame_cache=None,
        data_root=None,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        anchor_rgb = collect_rendered_anchors(renderer, requests)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if os.environ.get("AURORAWORLD_BENCHMARK") == "1":
            print(json.dumps({"benchmark_stage": "lagernvs_render", "seconds": time.perf_counter() - started, "anchors": len(requests)}), flush=True)
    finally:
        del renderer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows[0], anchor_rgb, image_hw


def build_runtime_config(args: argparse.Namespace, manifest_path: Path):
    with resolved_config_path(args.world_config) as config_path:
        base_args = parse_stage2_args(
            [
                "--ckpt_path",
                args.stage2_checkpoint,
                "--config",
                config_path,
                "--dataset_base_path",
                str(manifest_path.parent),
                "--dataset_metadata_path",
                str(manifest_path),
                "--anchor_bank_root",
                str(manifest_path.parent),
                "--output_dir",
                str(args.output.parent),
                "--seed",
                str(args.seed),
                "--num_inference_steps",
                str(args.num_inference_steps),
                "--cfg_scale",
                str(args.cfg_scale),
                "--fps",
                str(args.fps),
            ]
        )
        base = build_config(base_args)
    return source_only_config(
        base,
        checkpoint_path=args.stage2_checkpoint,
        model_paths=args.wan_model,
        scene_token_checkpoint=args.lagernvs_checkpoint,
        output_dir=str(args.output.parent),
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        cfg_scale=args.cfg_scale,
    )


def load_source_video(row: dict, manifest_path: Path, config) -> torch.Tensor:
    operator = UnifiedDataset.default_video_operator(
        base_path=str(manifest_path.parent),
        height=config.height,
        width=config.width,
        num_frames=config.num_frames,
        resize_mode=config.resize_mode,
    )
    return operator(row["video"])


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.lagernvs_checkpoint = str(
        Path(resolve_checkpoint_path(args.lagernvs_checkpoint)).expanduser().resolve()
    )
    os.environ.setdefault("AURORAWORLD_DATA_ROOT", str(manifest_path.parent))
    os.environ.setdefault("AURORAWORLD_RUN_ROOT", str(args.output.parent))
    os.environ.setdefault(
        "AURORAWORLD_WEIGHTS_ROOT",
        str(Path(args.lagernvs_checkpoint).parent),
    )

    row = load_single_row(manifest_path)
    row, anchor_u8, anchor_hw = render_anchors_in_memory(args, row)
    config = build_runtime_config(args, manifest_path)
    source_video = load_source_video(row, manifest_path, config)
    height, width = (int(value) for value in source_video.shape[-2:])
    pred_state_path = resolve_manifest_path(
        row["pred_state"],
        manifest_path=manifest_path,
    )
    pred_state = torch.from_numpy(np.load(pred_state_path).astype(np.float32))
    camera_context = build_lagernvs_source_camera_context(
        str(manifest_path.parent),
        row,
        tuple(int(value) for value in row["source_views"]),
        (height, width),
    )

    anchor_rgb = anchor_u8.float().div(127.5).sub(1.0)
    if anchor_hw != (height, width):
        anchor_rgb = F.interpolate(
            anchor_rgb,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    model = initialize_model(config)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    y, clip_feature = build_in_memory_anchor_condition(
        model,
        source_video[:, :, 0],
        row["anchor_frames"],
        anchor_rgb,
        height=height,
        width=width,
        num_frames=config.num_frames,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if os.environ.get("AURORAWORLD_BENCHMARK") == "1":
        print(json.dumps({"benchmark_stage": "anchor_condition", "seconds": time.perf_counter() - started}), flush=True)
    started = time.perf_counter()
    video = generate_source_only(
        model,
        source_video,
        pred_state,
        row,
        y=y,
        clip_feature=clip_feature,
        source_camera_tokens=camera_context["source_cam_tokens"],
        prompt=str(row.get("prompt", "Perform the task.")),
        config=config,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if os.environ.get("AURORAWORLD_BENCHMARK") == "1":
        print(json.dumps({"benchmark_stage": "world_generate", "seconds": time.perf_counter() - started}), flush=True)
    output = save_video_tensor(
        video,
        args.output,
        fps=args.fps,
        quality=args.quality,
    )
    print(
        json.dumps(
            {
                "video": str(output),
                "anchor_frames": row["anchor_frames"],
                "anchors_written_to_disk": False,
            }
        )
    )


if __name__ == "__main__":
    main()
