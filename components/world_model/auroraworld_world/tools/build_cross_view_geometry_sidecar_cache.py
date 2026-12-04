#!/usr/bin/env python3
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from tqdm import tqdm

from auroraworld.contracts.anchors import (
    clip_cache_relative_path,
    ensure_clip_identity,
    resolve_manifest_path,
)
from diffsynth.models.scene_token_extractor import SceneTokenExtractor


VIEW_CAMERA_PREFIX = {
    0: "left_external",
    1: "right_external",
    2: "wrist",
}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Build camera-aware geometry sidecar caches for cross-view WAN training."
    )
    parser.add_argument("--dataset_base_path", type=str, required=True)
    parser.add_argument("--main_cache_path", type=str, required=True)
    parser.add_argument("--train_metadata_path", type=str, required=True)
    parser.add_argument("--val_metadata_path", type=str, default=None)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--scene_token_checkpoint", type=str, default=None)
    parser.add_argument(
        "--target_camera_source",
        type=str,
        default="pred_state_hybrid",
        choices=("gt_pose", "pred_state_hybrid"),
        help=(
            "Source of target-camera tokens. pred_state_hybrid reuses source-only "
            "geometry and never reads wrist camera calibration from the dataset."
        ),
    )
    parser.add_argument(
        "--source_geometry_sidecar_path",
        type=str,
        default=None,
        help="Existing GT sidecar root from which source-only tokens are reused.",
    )
    parser.add_argument("--lagernvs_hybrid_checkpoint", type=str, default=None)
    parser.add_argument("--state_stat_path", type=str, default=None)
    parser.add_argument("--virtual_wrist_calibration_path", type=str, default=None)
    parser.add_argument("--cross_view_source_views", type=str, default="0,1")
    parser.add_argument("--cross_view_target_view", type=int, default=2)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--num_history_frames", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"]
    )
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def parse_views(value: str) -> tuple[int, ...]:
    items = [item.strip() for item in str(value).split(",") if item.strip()]
    if len(items) == 0:
        raise ValueError("Expected at least one source view.")
    return tuple(int(item) for item in items)


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@dataclass
class PredStateHybridContext:
    adapter: torch.nn.Module
    state_p01: np.ndarray
    state_p99: np.ndarray
    hand_eye_matrix: np.ndarray
    virtual_intrinsics_raw: np.ndarray
    virtual_intrinsics_image_hw: tuple[int, int]
    checkpoint_path: str
    calibration_path: str
    state_stat_path: str


def resolve_parquet_path(dataset_base_path: str, state_ref) -> str:
    if isinstance(state_ref, dict):
        path = state_ref.get("data")
    else:
        path = state_ref
    if not path:
        raise KeyError("Missing state parquet path in metadata row.")
    if os.path.isabs(path):
        return path
    return os.path.join(dataset_base_path, path)


def resolve_video_path(dataset_base_path: str, video_ref) -> str:
    if isinstance(video_ref, dict):
        path = video_ref.get("data")
    else:
        path = video_ref
    if not path:
        raise KeyError("Missing video path in metadata row.")
    if os.path.isabs(path):
        return path
    return os.path.join(dataset_base_path, path)


def resolve_state_slice(
    row: dict, num_frames: int
) -> tuple[int, int, int | None, str | None]:
    state_ref = row.get("state")
    if isinstance(state_ref, dict):
        start = int(state_ref.get("start_frame", row.get("start_frame", 0)))
        end = int(state_ref.get("end_frame", start + int(num_frames) - 1))
        pad_to_frames = state_ref.get("pad_to_frames")
        pad_mode = state_ref.get("pad_mode")
    else:
        start = int(row.get("start_frame", 0))
        end = int(row.get("end_frame", start + int(num_frames) - 1))
        pad_to_frames = row.get("pad_to_frames")
        pad_mode = row.get("pad_mode")
    return (
        start,
        end,
        None if pad_to_frames is None else int(pad_to_frames),
        None if pad_mode is None else str(pad_mode),
    )


def camera_columns_for_view(view_index: int) -> tuple[str, str]:
    prefix = VIEW_CAMERA_PREFIX.get(int(view_index))
    if prefix is None:
        raise ValueError(f"No camera prefix mapping for view index {view_index}.")
    return f"{prefix}_camera_intrinsics", f"{prefix}_camera_to_robot_extrinsics"


@lru_cache(maxsize=1)
def load_lagernvs_camera_modules():
    from lagernvs.data import camera_utils, normalization
    from lagernvs.vggt.utils import pose_enc
    from lagernvs.vggt.utils.rotation import quat_to_mat

    return camera_utils, normalization, pose_enc, quat_to_mat


@lru_cache(maxsize=1)
def load_lagernvs_pred_state_modules():
    from lagernvs.data.sources.droid_crossview_clip_start_dataset import (
        state_pose_rpy_to_matrix,
        state_pose_to_condition,
        unnormalize_state_pose_7d,
    )
    from lagernvs.models.layers.state_camera_adapter import StateCameraAdapter

    return (
        StateCameraAdapter,
        state_pose_rpy_to_matrix,
        state_pose_to_condition,
        unnormalize_state_pose_7d,
    )


def _adapter_state_dict(model_state: dict) -> dict:
    prefixes = (
        "state_camera_adapter.",
        "module.state_camera_adapter.",
        "model.state_camera_adapter.",
        "module.model.state_camera_adapter.",
    )
    for prefix in prefixes:
        selected = {
            key[len(prefix) :]: value
            for key, value in model_state.items()
            if key.startswith(prefix)
        }
        if selected:
            return selected
    raise KeyError(
        "LagerNVS checkpoint contains no state_camera_adapter weights; "
        f"checked prefixes {prefixes}."
    )


def load_pred_state_hybrid_context(args) -> PredStateHybridContext:
    checkpoint_path = str(Path(args.lagernvs_hybrid_checkpoint).resolve())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = checkpoint.get("model", checkpoint)
    if not isinstance(model_state, dict):
        raise TypeError("LagerNVS checkpoint model state must be a mapping.")
    adapter_state = _adapter_state_dict(model_state)
    checkpoint_cfg = checkpoint.get("cfg", {})
    if not isinstance(checkpoint_cfg, dict):
        raise TypeError("LagerNVS checkpoint 'cfg' must be a mapping.")
    adapter_cfg = checkpoint_cfg.get("model", {}).get("state_camera_adapter")
    if not isinstance(adapter_cfg, dict) or not adapter_cfg.get("enabled", False):
        raise ValueError(
            "LagerNVS hybrid checkpoint must embed cfg.model.state_camera_adapter "
            "with enabled=true."
        )

    StateCameraAdapter, _, _, _ = load_lagernvs_pred_state_modules()
    reconstruction_dim = int(adapter_state["source_visual_encoder.1.weight"].shape[1])
    output_condition_dim = int(adapter_state["target_condition_head.2.weight"].shape[0])
    adapter = StateCameraAdapter(
        state_dim=adapter_cfg.get("state_dim", 10),
        cam_token_dim=11,
        reconstruction_dim=reconstruction_dim,
        output_condition_dim=output_condition_dim,
        hidden_dim=adapter_cfg.get("hidden_dim", 256),
        source_feature_dim=adapter_cfg.get("source_feature_dim", 128),
        view_embed_dim=adapter_cfg.get("view_embed_dim", 32),
        num_view_embeddings=adapter_cfg.get("num_view_embeddings", 4),
        uv_condition_dim=adapter_cfg.get("uv_condition_dim", 64),
        uv_lowres_hw=adapter_cfg.get("uv_lowres_hw", (45, 80)),
        max_rot_deg=adapter_cfg.get("max_rot_deg", 180.0),
        max_trans_norm=adapter_cfg.get("max_trans_norm", 0.75),
        max_uv_offset_px=adapter_cfg.get("max_uv_offset_px", 4.0),
        warm_start_rot_deg=adapter_cfg.get("warm_start_rot_deg", 15.0),
        warm_start_trans_norm=adapter_cfg.get("warm_start_trans_norm", 0.10),
        limit_warmup_steps=adapter_cfg.get("limit_warmup_steps", 10000),
        detach_reconstruction_features=adapter_cfg.get(
            "detach_reconstruction_features", True
        ),
    )
    adapter.load_state_dict(adapter_state, strict=True)
    adapter.eval()
    for parameter in adapter.parameters():
        parameter.requires_grad_(False)

    state_stat_path = str(Path(args.state_stat_path).resolve())
    with open(state_stat_path, "r", encoding="utf-8") as handle:
        state_stats = json.load(handle).get("state_pose_7d", {})
    p01 = np.asarray(state_stats.get("q01", state_stats.get("p01")), dtype=np.float32)
    p99 = np.asarray(state_stats.get("q99", state_stats.get("p99")), dtype=np.float32)
    if p01.shape != (7,) or p99.shape != (7,) or not np.all(np.isfinite([p01, p99])):
        raise ValueError("state_pose_7d q01/p01 and q99/p99 must be finite 7D arrays.")

    calibration_path = str(Path(args.virtual_wrist_calibration_path).resolve())
    with open(calibration_path, "r", encoding="utf-8") as handle:
        calibration = json.load(handle)
    hand_eye = np.asarray(
        calibration["hand_eye"]["matrix_ee_to_camera"], dtype=np.float32
    )
    virtual_camera = calibration["virtual_camera"]
    virtual_intrinsics = np.asarray(
        virtual_camera["intrinsics_fxfycxcy_raw"], dtype=np.float32
    )
    virtual_hw = tuple(int(value) for value in virtual_camera["image_hw"])
    if hand_eye.shape != (4, 4) or not np.all(np.isfinite(hand_eye)):
        raise ValueError("hand_eye.matrix_ee_to_camera must be a finite 4x4 matrix.")
    if virtual_intrinsics.shape != (4,) or not np.all(np.isfinite(virtual_intrinsics)):
        raise ValueError("virtual camera intrinsics must be a finite 4D array.")
    if len(virtual_hw) != 2 or min(virtual_hw) <= 0:
        raise ValueError("virtual camera image_hw must contain two positive integers.")

    # Drop the full checkpoint mapping before GPU transfer; only the adapter is
    # retained by this process.
    del checkpoint, model_state, adapter_state
    return PredStateHybridContext(
        adapter=adapter,
        state_p01=p01,
        state_p99=p99,
        hand_eye_matrix=hand_eye,
        virtual_intrinsics_raw=virtual_intrinsics,
        virtual_intrinsics_image_hw=virtual_hw,
        checkpoint_path=checkpoint_path,
        calibration_path=calibration_path,
        state_stat_path=state_stat_path,
    )


@lru_cache(maxsize=16)
def load_camera_column_pair(
    parquet_path: str, intr_col: str, extr_col: str
) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=[intr_col, extr_col])
    intr = np.asarray(table[intr_col].to_pylist(), dtype=np.float32)
    extr = np.asarray(table[extr_col].to_pylist(), dtype=np.float32)
    return intr, extr


@lru_cache(maxsize=512)
def read_video_hw(video_path: str) -> tuple[int, int]:
    import imageio

    reader = imageio.get_reader(video_path)
    try:
        meta = reader.get_meta_data()
        size = meta.get("size")
        if size is not None and len(size) == 2:
            width, height = int(size[0]), int(size[1])
            return height, width
        frame = reader.get_data(0)
        return int(frame.shape[0]), int(frame.shape[1])
    finally:
        reader.close()


def video_hw_for_view(
    dataset_base_path: str, row: dict, view_index: int
) -> tuple[int, int]:
    videos = row.get("video")
    if not isinstance(videos, (list, tuple)) or int(view_index) >= len(videos):
        raise KeyError(f"Metadata row is missing video entry for view {view_index}.")
    return read_video_hw(resolve_video_path(dataset_base_path, videos[int(view_index)]))


def read_camera_raw_sequence(
    dataset_base_path: str,
    row: dict,
    view_index: int,
    num_frames: int,
) -> np.ndarray:
    intr_col, extr_col = camera_columns_for_view(view_index)
    parquet_path = resolve_parquet_path(dataset_base_path, row.get("state"))
    start, row_end, pad_to_frames, pad_mode = resolve_state_slice(row, num_frames)
    read_length = min(int(num_frames), max(1, row_end - start + 1))
    end = start + read_length
    intr, extr = load_camera_column_pair(parquet_path, intr_col, extr_col)
    if end > intr.shape[0] or end > extr.shape[0]:
        end = min(intr.shape[0], extr.shape[0])
    intr = intr[start:end]
    extr = extr[start:end]
    if intr.shape[0] == 0:
        raise ValueError(f"Empty camera slice for {parquet_path}, start={start}.")
    if intr.shape[0] < num_frames:
        if pad_mode not in (None, "repeat_last"):
            raise ValueError(
                f"Unsupported camera pad_mode={pad_mode!r} for {parquet_path}."
            )
        pad = num_frames - intr.shape[0]
        intr = np.concatenate([intr, np.repeat(intr[-1:], pad, axis=0)], axis=0)
        extr = np.concatenate([extr, np.repeat(extr[-1:], pad, axis=0)], axis=0)
    return intr[:num_frames], extr[:num_frames]


def pose_to_c2w(pose_xyz_qwxyz: np.ndarray, quat_to_mat) -> torch.Tensor:
    pose = torch.as_tensor(pose_xyz_qwxyz, dtype=torch.float32)
    quat_xyzw = torch.stack([pose[4], pose[5], pose[6], pose[3]])
    rot = quat_to_mat(quat_xyzw.unsqueeze(0)).squeeze(0)
    c2w = torch.eye(4, dtype=torch.float32)
    c2w[:3, :3] = rot
    c2w[:3, 3] = pose[:3]
    return c2w


def intrinsics_to_lagernvs_fxfycxcy(
    intrinsics_raw: np.ndarray,
    orig_hw: tuple[int, int],
    tgt_hw: tuple[int, int],
    camera_utils,
) -> list[float]:
    # DROID stores [fx, cx, fy, cy]. LagerNVS expects [fx, fy, cx, cy]
    # after applying the same center-crop/resize intrinsics correction used
    # by its DROID dataset.
    fx_raw, cx_raw, fy_raw, cy_raw = np.asarray(
        intrinsics_raw, dtype=np.float32
    ).tolist()
    crop_hw_in_orig = camera_utils.get_full_res_crop_dims_constant_ar(orig_hw, tgt_hw)
    fx, fy, cx, cy = camera_utils.adjust_intrinsics_for_crop_and_resize(
        (fx_raw, fy_raw, cx_raw, cy_raw),
        orig_hw,
        crop_hw_in_orig,
        tgt_hw,
    )
    return [float(fx), float(fy), float(cx), float(cy)]


def resize_lagernvs_fxfycxcy(
    intrinsics_fxfycxcy: np.ndarray,
    orig_hw: tuple[int, int],
    tgt_hw: tuple[int, int],
    camera_utils,
) -> list[float]:
    crop_hw_in_orig = camera_utils.get_full_res_crop_dims_constant_ar(orig_hw, tgt_hw)
    fx, fy, cx, cy = camera_utils.adjust_intrinsics_for_crop_and_resize(
        tuple(float(value) for value in intrinsics_fxfycxcy),
        orig_hw,
        crop_hw_in_orig,
        tgt_hw,
    )
    return [float(fx), float(fy), float(cx), float(cy)]


def build_lagernvs_cam_cond_token(
    c2w_poses: torch.Tensor,
    intrinsics_fxfycxcy_px: torch.Tensor,
    num_cond_views: int,
    tgt_hw: tuple[int, int],
    camera_scale,
    pose_enc,
) -> torch.Tensor:
    # Mirrors LagerNVS data/normalization.py::build_cam_cond for the token
    # branch, without materializing Plucker ray maps that sidecar caching does
    # not need.
    cam_cond_token = pose_enc.extri_intri_to_pose_encoding(
        c2w_poses.unsqueeze(0),
        intrinsics_fxfycxcy_px.unsqueeze(0),
        image_size_hw=tgt_hw,
    ).squeeze(0)
    world_points_scale = torch.zeros(
        (),
        device=cam_cond_token.device,
        dtype=cam_cond_token.dtype,
    )
    camera_scale = torch.as_tensor(
        camera_scale,
        device=cam_cond_token.device,
        dtype=cam_cond_token.dtype,
    )
    scene_scale_tokens = torch.stack([camera_scale, world_points_scale]).unsqueeze(0)
    scene_scale_tokens = scene_scale_tokens.expand(cam_cond_token.shape[0], -1)
    return torch.cat([cam_cond_token, scene_scale_tokens], dim=-1)


def build_lagernvs_source_camera_context(
    dataset_base_path: str,
    row: dict,
    source_views: tuple[int, ...],
    tgt_hw: tuple[int, int],
) -> dict:
    """Build normalization exclusively from external source cameras."""
    camera_utils, normalization, pose_enc, quat_to_mat = load_lagernvs_camera_modules()
    intrinsics = []
    c2w_poses = []
    for view_index in source_views:
        # This is the only parquet camera read in pred_state_hybrid mode. The
        # target view is deliberately never passed to read_camera_raw_sequence.
        intr_raw, extr_raw = read_camera_raw_sequence(
            dataset_base_path,
            row,
            int(view_index),
            num_frames=1,
        )
        orig_hw = video_hw_for_view(dataset_base_path, row, int(view_index))
        intrinsics.append(
            intrinsics_to_lagernvs_fxfycxcy(intr_raw[0], orig_hw, tgt_hw, camera_utils)
        )
        c2w_poses.append(pose_to_c2w(extr_raw[0], quat_to_mat))

    intrinsics_tensor = torch.tensor(np.asarray(intrinsics, dtype=np.float32))
    c2w_raw = torch.stack(c2w_poses, dim=0)
    world_to_reference, scene_scale = normalization.get_extrinsics_normalization(
        c2w_raw, num_cond_views=len(source_views)
    )
    c2w_norm = normalization.apply_extrinsics_normalization(
        c2w_raw, world_to_reference, scene_scale
    )
    camera_scale = torch.max(torch.linalg.norm(c2w_norm[:, :3, 3], dim=-1))
    source_cam_tokens = build_lagernvs_cam_cond_token(
        c2w_norm,
        intrinsics_tensor,
        num_cond_views=len(source_views),
        tgt_hw=tgt_hw,
        camera_scale=camera_scale,
        pose_enc=pose_enc,
    ).unsqueeze(0)
    return {
        "source_cam_tokens": source_cam_tokens,
        "source_c2w_norm": c2w_norm,
        "world_to_reference": world_to_reference,
        "scene_scale": scene_scale,
        "camera_scale": camera_scale,
    }


def build_lagernvs_camera_tokens(
    dataset_base_path: str,
    row: dict,
    source_views: tuple[int, ...],
    target_view: int,
    num_frames: int,
    tgt_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    camera_utils, normalization, pose_enc, quat_to_mat = load_lagernvs_camera_modules()
    intrinsics = []
    c2w_poses = []

    for view_index in source_views:
        intr_raw, extr_raw = read_camera_raw_sequence(
            dataset_base_path,
            row,
            int(view_index),
            num_frames=1,
        )
        orig_hw = video_hw_for_view(dataset_base_path, row, int(view_index))
        intrinsics.append(
            intrinsics_to_lagernvs_fxfycxcy(
                intr_raw[0],
                orig_hw,
                tgt_hw,
                camera_utils,
            )
        )
        c2w_poses.append(pose_to_c2w(extr_raw[0], quat_to_mat))

    target_intr_raw, target_extr_raw = read_camera_raw_sequence(
        dataset_base_path,
        row,
        int(target_view),
        num_frames=int(num_frames),
    )
    target_orig_hw = video_hw_for_view(dataset_base_path, row, int(target_view))
    for frame_id in range(int(num_frames)):
        intrinsics.append(
            intrinsics_to_lagernvs_fxfycxcy(
                target_intr_raw[frame_id],
                target_orig_hw,
                tgt_hw,
                camera_utils,
            )
        )
        c2w_poses.append(pose_to_c2w(target_extr_raw[frame_id], quat_to_mat))

    intrinsics_tensor = torch.tensor(np.asarray(intrinsics, dtype=np.float32))
    c2w_tensor = torch.stack(c2w_poses, dim=0)
    c2w_norm, camera_scale, _ = normalization.normalize_extrinsics(
        c2w_tensor,
        num_cond_views=len(source_views),
    )
    cam_tokens = build_lagernvs_cam_cond_token(
        c2w_norm,
        intrinsics_tensor,
        num_cond_views=len(source_views),
        tgt_hw=tgt_hw,
        camera_scale=camera_scale,
        pose_enc=pose_enc,
    )
    source_cam_tokens = cam_tokens[: len(source_views)].unsqueeze(0)
    target_cam_tokens = cam_tokens[len(source_views) :].unsqueeze(0)
    return source_cam_tokens, target_cam_tokens


def resolve_pred_state_path(
    row: dict,
    manifest_path: str,
) -> Path:
    pred_ref = row.get("pred_state")
    if not isinstance(pred_ref, dict) or pred_ref.get("normalized") is not True:
        raise ValueError(
            "pred_state_hybrid requires canonical normalized row['pred_state']."
        )
    path = resolve_manifest_path(pred_ref, manifest_path=manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Pred-state trajectory not found: {path}")
    return path


def load_pred_state_trajectory(
    pred_state_path: Path,
    num_frames: int,
    context: PredStateHybridContext,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, state_pose_rpy_to_matrix, state_pose_to_condition, unnormalize = (
        load_lagernvs_pred_state_modules()
    )
    stored = np.load(pred_state_path, mmap_mode="r")
    if stored.ndim != 2 or stored.shape[1] != 7:
        raise ValueError(
            f"Expected normalized pred state with shape [T,7], got "
            f"{stored.shape}: {pred_state_path}"
        )
    if stored.shape[0] < int(num_frames):
        raise ValueError(
            f"Pred-state trajectory has {stored.shape[0]} frames, but "
            f"{num_frames} are required: {pred_state_path}"
        )
    state_normalized = np.asarray(stored[: int(num_frames)], dtype=np.float32)
    if not np.all(np.isfinite(state_normalized)):
        raise ValueError(f"Non-finite pred state in {pred_state_path}")
    state_raw = unnormalize(state_normalized, context.state_p01, context.state_p99)
    coarse_c2w_raw = np.stack(
        [
            state_pose_rpy_to_matrix(state) @ context.hand_eye_matrix
            for state in state_raw
        ],
        axis=0,
    ).astype(np.float32)
    state_condition = np.stack(
        [
            state_pose_to_condition(raw, normalized)
            for raw, normalized in zip(state_raw, state_normalized)
        ],
        axis=0,
    ).astype(np.float32)
    return coarse_c2w_raw, state_condition, state_normalized


def validate_reused_source_geometry(
    reused_source_tokens: torch.Tensor,
    recomputed_source_tokens: torch.Tensor,
    source_views: tuple[int, ...],
    source_sidecar_file: Path,
) -> None:
    expected_shape = (1, len(source_views), 11)
    if tuple(reused_source_tokens.shape) != expected_shape:
        raise ValueError(
            f"Unexpected source_cam_tokens shape in {source_sidecar_file}: "
            f"{tuple(reused_source_tokens.shape)} != {expected_shape}"
        )
    recomputed = recomputed_source_tokens.detach().cpu().float()
    reused = reused_source_tokens.detach().cpu().float()
    if not torch.allclose(reused, recomputed, rtol=2e-2, atol=2e-2):
        max_abs_error = float((reused - recomputed).abs().max())
        raise ValueError(
            "Reused source geometry does not match this metadata row "
            f"({source_sidecar_file}, max_abs_error={max_abs_error:.6g}). "
            "Check sidecar provenance and sample ordering."
        )


def validate_sidecar_clip_id(
    sidecar: dict,
    expected_clip_id: str,
    sidecar_file: Path,
) -> None:
    actual_clip_id = sidecar.get("clip_id") if isinstance(sidecar, dict) else None
    if actual_clip_id != expected_clip_id:
        raise ValueError(
            f"Geometry sidecar clip_id mismatch at {sidecar_file}: "
            f"{actual_clip_id!r} != {expected_clip_id!r}."
        )


@torch.no_grad()
def build_pred_state_hybrid_camera_tokens(
    row: dict,
    split_name: str,
    manifest_path: str,
    source_sidecar_file: Path,
    args,
    context: PredStateHybridContext,
    source_views: tuple[int, ...],
    tgt_hw: tuple[int, int],
) -> tuple[dict, dict]:
    source_sidecar = torch.load(
        source_sidecar_file, map_location="cpu", weights_only=False
    )
    validate_sidecar_clip_id(source_sidecar, str(row["clip_id"]), source_sidecar_file)
    for key in ("source_cam_tokens", "scene_tokens_camera_aware"):
        if key not in source_sidecar:
            raise KeyError(f"{source_sidecar_file} is missing required key {key!r}.")

    source_context = build_lagernvs_source_camera_context(
        args.dataset_base_path,
        row,
        source_views,
        tgt_hw,
    )
    reused_source_tokens = source_sidecar["source_cam_tokens"]
    validate_reused_source_geometry(
        reused_source_tokens,
        source_context["source_cam_tokens"],
        source_views,
        source_sidecar_file,
    )

    scene_tokens_flat = source_sidecar["scene_tokens_camera_aware"]
    if scene_tokens_flat.ndim != 3 or scene_tokens_flat.shape[0] != 1:
        raise ValueError(
            f"scene_tokens_camera_aware must have shape [1,V*P,C], got "
            f"{tuple(scene_tokens_flat.shape)} in {source_sidecar_file}"
        )
    if scene_tokens_flat.shape[1] % len(source_views) != 0:
        raise ValueError(
            "Flattened scene-token count is not divisible by the number of "
            f"source views in {source_sidecar_file}."
        )
    patches_per_view = scene_tokens_flat.shape[1] // len(source_views)
    reconstruction_features = scene_tokens_flat.reshape(
        1, len(source_views), patches_per_view, scene_tokens_flat.shape[-1]
    )

    pred_state_path = resolve_pred_state_path(row, manifest_path)
    coarse_raw, state_condition, _ = load_pred_state_trajectory(
        pred_state_path,
        args.num_frames,
        context,
    )
    _, normalization, pose_enc, _ = load_lagernvs_camera_modules()
    coarse_norm = normalization.apply_extrinsics_normalization(
        torch.from_numpy(coarse_raw),
        source_context["world_to_reference"],
        source_context["scene_scale"],
    ).float()

    device = torch.device(args.device)
    dtype = dtype_from_arg(args.dtype)
    adapter = context.adapter.to(device=device, dtype=dtype)
    source_tokens_device = reused_source_tokens.to(device=device, dtype=dtype)
    reconstruction_features = reconstruction_features.to(device=device, dtype=dtype)
    state_condition_tensor = (
        torch.from_numpy(state_condition).unsqueeze(0).to(device=device)
    )
    target_view_ids = torch.full(
        (1, int(args.num_frames)),
        int(args.cross_view_target_view),
        dtype=torch.long,
        device=device,
    )
    corrected_c2w, _target_condition, _pose_outputs = adapter.predict_pose(
        coarse_c2w=coarse_norm.unsqueeze(0).to(device=device),
        state_condition=state_condition_tensor,
        source_cam_token=source_tokens_device,
        reconstruction_features=reconstruction_features,
        target_view_ids=target_view_ids,
        iter_idx=None,
    )
    corrected_c2w = corrected_c2w.squeeze(0).float()
    if not torch.isfinite(corrected_c2w).all():
        raise ValueError(f"Adapter produced non-finite poses for {pred_state_path}.")

    camera_utils, _, _, _ = load_lagernvs_camera_modules()
    virtual_intrinsics = resize_lagernvs_fxfycxcy(
        context.virtual_intrinsics_raw,
        context.virtual_intrinsics_image_hw,
        tgt_hw,
        camera_utils,
    )
    target_intrinsics = (
        torch.tensor(
            virtual_intrinsics,
            device=device,
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .expand(int(args.num_frames), -1)
    )
    target_cam_tokens = build_lagernvs_cam_cond_token(
        corrected_c2w,
        target_intrinsics,
        num_cond_views=len(source_views),
        tgt_hw=tgt_hw,
        camera_scale=source_context["camera_scale"].to(device=device),
        pose_enc=pose_enc,
    ).unsqueeze(0)

    generated = {
        "source_cam_tokens": source_tokens_device.detach().cpu(),
        "target_cam_tokens": target_cam_tokens.to(dtype=dtype).detach().cpu(),
        "scene_tokens_camera_aware": scene_tokens_flat.detach().cpu(),
        "target_c2w_coarse_norm": coarse_norm.detach().cpu().float(),
        "target_c2w_corrected_norm": corrected_c2w.detach().cpu().float(),
    }
    provenance = {
        "target_camera_source": "pred_state_hybrid",
        "uses_gt_target_pose": False,
        "lagernvs_hybrid_checkpoint": context.checkpoint_path,
        "virtual_wrist_calibration_path": context.calibration_path,
        "state_stat_path": context.state_stat_path,
        "split": str(split_name),
        "clip_id": row["clip_id"],
        "episode_index": int(row.get("episode_index", -1)),
        "clip_start_frame": int(row.get("start_frame", 0)),
        "clip_end_frame": int(
            row.get("end_frame", row.get("start_frame", 0) + args.num_frames - 1)
        ),
        "pred_state_path": str(pred_state_path),
        "source_geometry_sidecar": str(source_sidecar_file.resolve()),
    }
    return generated, provenance


def downsample_camera_sequence(
    camera_tokens: torch.Tensor, latent_length: int
) -> torch.Tensor:
    if camera_tokens.shape[1] == latent_length:
        return camera_tokens
    target_length = int(latent_length) * 4
    tokens = torch.cat(
        [
            torch.repeat_interleave(camera_tokens[:, 0:1], repeats=4, dim=1),
            camera_tokens[:, 1:],
        ],
        dim=1,
    )
    if tokens.shape[1] < target_length:
        tokens = torch.cat(
            [tokens, tokens[:, -1:].repeat(1, target_length - tokens.shape[1], 1)],
            dim=1,
        )
    else:
        tokens = tokens[:, :target_length]
    return tokens.reshape(tokens.shape[0], latent_length, 4, tokens.shape[-1]).mean(
        dim=2
    )


def dtype_from_arg(value: str):
    if value == "bf16":
        return torch.bfloat16
    if value == "fp16":
        return torch.float16
    return torch.float32


def validate_cache_metadata_alignment(
    cached: dict,
    row: dict,
    cache_file: Path,
) -> None:
    cached_episode = int(cached.get("episode_index", row.get("episode_index", -1)))
    metadata_episode = int(row.get("episode_index", -1))
    if cached_episode != metadata_episode:
        raise ValueError(
            f"Cache/metadata episode mismatch at {cache_file}: "
            f"cache={cached_episode}, metadata={metadata_episode}"
        )
    for key in ("start_frame", "end_frame"):
        if key in cached and key in row and int(cached[key]) != int(row[key]):
            raise ValueError(
                f"Cache/metadata {key} mismatch at {cache_file}: "
                f"cache={cached[key]}, metadata={row[key]}"
            )


def validate_skipped_output(out_file: Path, args, expected_clip_id: str) -> None:
    existing = torch.load(out_file, map_location="cpu", weights_only=False)
    validate_sidecar_clip_id(existing, expected_clip_id, out_file)
    if args.target_camera_source != "pred_state_hybrid":
        return
    if (
        existing.get("target_camera_source") != "pred_state_hybrid"
        or existing.get("uses_gt_target_pose") is not False
    ):
        raise ValueError(
            f"Refusing to --skip-existing incompatible/oracle sidecar {out_file}."
        )
    expected_checkpoint = str(Path(args.lagernvs_hybrid_checkpoint).resolve())
    if existing.get("lagernvs_hybrid_checkpoint") != expected_checkpoint:
        raise ValueError(
            f"Refusing to reuse {out_file}: LagerNVS hybrid checkpoint provenance "
            "does not match this run."
        )


def index_base_cache(split_root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for cache_file in sorted(split_root.glob("*.pth")):
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        clip_id = cached.get("clip_id") if isinstance(cached, dict) else None
        if not clip_id:
            raise ValueError(f"Base cache entry is missing clip_id: {cache_file}")
        if clip_id in index:
            raise ValueError(
                f"Duplicate base-cache clip_id {clip_id!r}: "
                f"{index[clip_id]} and {cache_file}"
            )
        index[str(clip_id)] = cache_file
    return index


def build_split(
    split_name: str,
    rows: list[dict],
    manifest_path: str,
    args,
    extractor: SceneTokenExtractor | None,
    source_views: tuple[int, ...],
    hybrid_context: PredStateHybridContext | None = None,
) -> None:
    main_split = Path(args.main_cache_path) / split_name
    base_index = index_base_cache(main_split)
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    dtype = dtype_from_arg(args.dtype)
    device = torch.device(args.device)
    indices = list(range(len(rows)))
    if int(args.num_shards) > 1:
        indices = indices[int(args.shard_index) :: int(args.num_shards)]

    for global_idx in tqdm(indices, desc=f"geometry:{split_name}"):
        row = ensure_clip_identity(rows[global_idx], split=split_name)
        cache_file = base_index.get(row["clip_id"])
        if cache_file is None:
            raise KeyError(f"No base cache entry for clip_id {row['clip_id']!r}.")
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        validate_cache_metadata_alignment(cached, row, cache_file)
        if cached.get("clip_id") != row["clip_id"]:
            raise ValueError(
                f"Base cache clip_id mismatch at {cache_file}: "
                f"{cached.get('clip_id')!r} != {row['clip_id']!r}."
            )
        out_file = Path(args.output_root) / clip_cache_relative_path(
            row["clip_id"], suffix=".pth"
        )
        if args.skip_existing and out_file.is_file():
            validate_skipped_output(out_file, args, str(row["clip_id"]))
            continue
        out_file.parent.mkdir(parents=True, exist_ok=True)
        tgt_hw = (int(cached["height"]), int(cached["width"]))
        if args.target_camera_source == "gt_pose":
            if extractor is None:
                raise RuntimeError("GT target-camera mode requires a scene extractor.")
            source_first_frames = (
                cached["source_first_frames"]
                .unsqueeze(0)
                .to(device=device, dtype=dtype)
            )
            source_cam_tokens, target_cam_tokens = build_lagernvs_camera_tokens(
                args.dataset_base_path,
                row,
                source_views,
                int(args.cross_view_target_view),
                int(args.num_frames),
                tgt_hw,
            )
            source_cam_tokens = source_cam_tokens.to(device=device, dtype=dtype)
            target_cam_tokens = target_cam_tokens.to(device=device, dtype=dtype)
            scene_tokens = (
                extractor(source_first_frames, source_cam_tokens).detach().cpu()
            )
            generated = {
                "source_cam_tokens": source_cam_tokens.detach().cpu(),
                "target_cam_tokens": target_cam_tokens.detach().cpu(),
                "scene_tokens_camera_aware": scene_tokens,
            }
            provenance = {
                "target_camera_source": "gt_pose",
                "uses_gt_target_pose": True,
            }
            geometry_cache_version = 5
        else:
            if hybrid_context is None:
                raise RuntimeError(
                    "pred_state_hybrid target-camera mode requires hybrid context."
                )
            source_sidecar_file = (
                Path(args.source_geometry_sidecar_path)
                / clip_cache_relative_path(row["clip_id"], suffix=".pth")
            )
            if not source_sidecar_file.is_file():
                raise FileNotFoundError(
                    f"Source geometry sidecar not found: {source_sidecar_file}"
                )
            generated, provenance = build_pred_state_hybrid_camera_tokens(
                row=row,
                split_name=split_name,
                manifest_path=manifest_path,
                source_sidecar_file=source_sidecar_file,
                args=args,
                context=hybrid_context,
                source_views=source_views,
                tgt_hw=tgt_hw,
            )
            target_cam_tokens = generated["target_cam_tokens"]
            geometry_cache_version = 5

        latent_length = int(cached["latent_views_gt"].shape[2])
        target_cam_tokens_latent = downsample_camera_sequence(
            target_cam_tokens, latent_length
        )
        sidecar = {
            "geometry_cache_version": geometry_cache_version,
            "clip_id": row["clip_id"],
            **generated,
            "target_cam_tokens_latent": target_cam_tokens_latent.detach().cpu(),
            **provenance,
        }
        temp_file = out_file.with_suffix(".pth.tmp")
        torch.save(sidecar, temp_file)
        os.replace(temp_file, out_file)


def main():
    parser = build_parser()
    args = parser.parse_args()
    if int(args.num_shards) < 1:
        raise ValueError("--num_shards must be >= 1")
    if int(args.shard_index) < 0 or int(args.shard_index) >= int(args.num_shards):
        raise ValueError("--shard_index must be in [0, num_shards)")
    if args.target_camera_source == "gt_pose":
        if not args.scene_token_checkpoint:
            raise ValueError("gt_pose mode requires --scene_token_checkpoint")
    else:
        required_hybrid_args = {
            "source_geometry_sidecar_path": args.source_geometry_sidecar_path,
            "lagernvs_hybrid_checkpoint": args.lagernvs_hybrid_checkpoint,
            "state_stat_path": args.state_stat_path,
            "virtual_wrist_calibration_path": args.virtual_wrist_calibration_path,
        }
        missing = [name for name, value in required_hybrid_args.items() if not value]
        if missing:
            raise ValueError(
                "pred_state_hybrid mode is missing required arguments: "
                + ", ".join(f"--{name}" for name in missing)
            )
        if (
            Path(args.output_root).resolve()
            == Path(args.source_geometry_sidecar_path).resolve()
        ):
            raise ValueError(
                "--output_root must differ from --source_geometry_sidecar_path; "
                "refusing to overwrite the GT/oracle sidecar."
            )
    source_views = parse_views(args.cross_view_source_views)
    device = torch.device(args.device)
    dtype = dtype_from_arg(args.dtype)
    extractor = None
    hybrid_context = None
    if args.target_camera_source == "gt_pose":
        extractor = (
            SceneTokenExtractor(
                checkpoint_path=args.scene_token_checkpoint,
                freeze=True,
                input_value_range="minus1_1",
            )
            .to(device=device, dtype=dtype)
            .eval()
        )
    else:
        hybrid_context = load_pred_state_hybrid_context(args)
    train_rows = load_jsonl(args.train_metadata_path)
    build_split(
        "train",
        train_rows,
        args.train_metadata_path,
        args,
        extractor,
        source_views,
        hybrid_context,
    )
    if args.val_metadata_path:
        val_rows = load_jsonl(args.val_metadata_path)
        build_split(
            "val",
            val_rows,
            args.val_metadata_path,
            args,
            extractor,
            source_views,
            hybrid_context,
        )
    config = {
        "geometry_cache_version": 5,
        "main_cache_path": str(Path(args.main_cache_path).resolve()),
        "source_views": list(source_views),
        "target_view": int(args.cross_view_target_view),
        "num_frames": int(args.num_frames),
        "num_history_frames": int(args.num_history_frames),
        "camera_token_layout": "lagernvs_absT_quatxyzw_fovh_fovw_camera_scale_world_points_scale",
        "camera_token_normalization": "LagerNVS normalize_extrinsics with source first-frame cameras as conditioning views",
        "target_camera_source": args.target_camera_source,
        "uses_gt_target_pose": args.target_camera_source == "gt_pose",
        "join_key": "clip_id",
    }
    if args.target_camera_source == "pred_state_hybrid":
        config.update(
            {
                "source_geometry_sidecar_path": str(
                    Path(args.source_geometry_sidecar_path).resolve()
                ),
                "lagernvs_hybrid_checkpoint": hybrid_context.checkpoint_path,
                "state_stat_path": hybrid_context.state_stat_path,
                "virtual_wrist_calibration_path": hybrid_context.calibration_path,
                "adapter_pose_limit_schedule": "inference_hard_limits(iter_idx=None)",
            }
        )
    with open(
        Path(args.output_root) / "geometry_cache_config.json", "w", encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
