import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from auroraworld.contracts import (
    ensure_clip_identity,
    manifest_relative_path,
    validate_clip_row,
)
from gr00t.data.droid_idm_cached_dataset import DroidStatePoseIDMCachedDataset
from gr00t.data.droid_idm_dataset import DroidStatePoseIDMDataset, make_chunk_starts
from gr00t.data.idm_state import (
    STATE_POSE_7D,
    STATE_POSE_QUAT_8D,
    action_key,
    load_state_stats,
    make_quaternions_continuous,
    normalize_q99,
    normalize_quaternions,
    q01_q99,
    state_dim,
    unnormalize_q99,
)
from gr00t.experiment.data_config_idm import (
    DATA_CONFIG_MAP,
    IDM_STATE_TYPE_BY_DATA_CONFIG,
    resolve_idm_video_metadata,
    state_pose_idm_metadata,
)
from gr00t.model.idm import IDM
from gr00t.model.transforms_idm import DefaultDataCollatorGR00TIDM


def parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in str(value).split(",") if item.strip())


def move_batch_to_device(batch: dict, device: torch.device, dtype: torch.dtype) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            if torch.is_floating_point(value):
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def count_manifest_samples(manifest_path: str | os.PathLike, max_samples: int | None = None) -> int:
    with open(manifest_path, "r", encoding="utf-8") as f:
        count = sum(1 for line in f if line.strip())
    if max_samples is not None:
        count = min(count, int(max_samples))
    return count


def validate_shard_args(num_shards: int, shard_index: int) -> None:
    if int(num_shards) <= 0:
        raise ValueError(f"--num_shards must be positive, got {num_shards}.")
    if int(shard_index) < 0 or int(shard_index) >= int(num_shards):
        raise ValueError(
            f"--shard_index must be in [0, {int(num_shards) - 1}], got {shard_index}."
        )


def select_sample_indices(num_samples: int, num_shards: int, shard_index: int) -> list[int]:
    validate_shard_args(num_shards, shard_index)
    return [
        sample_idx
        for sample_idx in range(int(num_samples))
        if sample_idx % int(num_shards) == int(shard_index)
    ]


def prediction_file_is_valid(path: Path, expected_shape: tuple[int, int]) -> bool:
    if not path.is_file():
        return False
    try:
        return tuple(np.load(path, mmap_mode="r").shape) == expected_shape
    except (OSError, ValueError):
        return False


def chunk_prediction_file_is_valid(
    path: Path,
    expected_chunks: int,
    expected_dim: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as payload:
            predictions = payload["chunk_predictions"]
            starts = payload["chunk_starts"]
            return (
                predictions.ndim == 3
                and predictions.shape[0] == int(expected_chunks)
                and predictions.shape[-1] == int(expected_dim)
                and starts.shape == (int(expected_chunks),)
            )
    except (KeyError, OSError, ValueError):
        return False


def filter_completed_sample_indices(
    args,
    sample_indices: list[int],
    starts: list[int],
) -> list[int]:
    if not args.resume_existing:
        return sample_indices
    expected_shape = (int(args.clip_length), state_dim(args.state_type))
    output_dir = Path(args.output_dir)
    raw_output_dir = (
        Path(args.raw_output_dir)
        if args.raw_output_dir
        else output_dir / "raw"
    )
    require_raw = args.state_type == STATE_POSE_QUAT_8D or args.write_raw
    chunk_predictions_dir = (
        None
        if args.save_chunk_predictions_dir in (None, "")
        else Path(args.save_chunk_predictions_dir)
    )
    pending = []
    for sample_index in sample_indices:
        filename = f"{sample_index:07d}.npy"
        normalized_valid = prediction_file_is_valid(
            output_dir / filename,
            expected_shape,
        )
        raw_valid = not require_raw or prediction_file_is_valid(
            raw_output_dir / filename,
            expected_shape,
        )
        chunk_valid = chunk_predictions_dir is None or chunk_prediction_file_is_valid(
            chunk_predictions_dir / f"{sample_index:07d}.npz",
            expected_chunks=len(starts),
            expected_dim=state_dim(args.state_type),
        )
        if not (normalized_valid and raw_valid and chunk_valid):
            pending.append(sample_index)
    return pending


def build_dataset(args):
    if args.idm_cache_path is not None:
        dataset = DroidStatePoseIDMCachedDataset(
            cache_path=args.idm_cache_path,
            cache_lru_size=args.cache_lru_size,
        )
        cache_config = dataset.cache_config
        starts = [int(value) for value in cache_config["chunk_starts"]]
        cache_num_samples = int(cache_config["num_chunks"]) // len(starts)
        manifest_num_samples = count_manifest_samples(args.manifest_path, args.max_samples)
        num_samples = min(cache_num_samples, manifest_num_samples)
        selected_sample_indices = select_sample_indices(
            num_samples,
            args.num_shards,
            args.shard_index,
        )
        selected_sample_indices = filter_completed_sample_indices(
            args,
            selected_sample_indices,
            starts,
        )
        flat_indices = [
            sample_idx * len(starts) + chunk_idx
            for sample_idx in selected_sample_indices
            for chunk_idx in range(len(starts))
        ]
        args.chunk_horizon = int(cache_config["chunk_horizon"])
        args.chunk_stride = int(cache_config["chunk_stride"])
        args.clip_length = int(cache_config["clip_length"])
        args.data_config = str(cache_config.get("data_config", args.data_config))
        args.state_type = str(
            cache_config.get("state_type", IDM_STATE_TYPE_BY_DATA_CONFIG[args.data_config])
        )
        return Subset(dataset, flat_indices), starts, selected_sample_indices, num_samples

    data_config = DATA_CONFIG_MAP[args.data_config]
    transforms = data_config.transform()
    transforms.eval()
    source_views = parse_int_tuple(args.source_views)
    metadata = state_pose_idm_metadata(
        args.state_stat_path,
        state_type=args.state_type,
        fps=args.fps,
        video_width=args.video_width,
        video_height=args.video_height,
        num_source_views=len(source_views),
    )
    starts = make_chunk_starts(args.clip_length, args.chunk_horizon, args.chunk_stride)
    num_samples = count_manifest_samples(args.manifest_path, args.max_samples)
    selected_sample_indices = select_sample_indices(
        num_samples,
        args.num_shards,
        args.shard_index,
    )
    selected_sample_indices = filter_completed_sample_indices(
        args,
        selected_sample_indices,
        starts,
    )
    explicit_chunks = [
        (sample_idx, chunk_start)
        for sample_idx in selected_sample_indices
        for chunk_start in starts
    ]
    return DroidStatePoseIDMDataset(
        manifest_path=args.manifest_path,
        transforms=transforms,
        metadata=metadata,
        source_views=source_views,
        frame_indices=parse_int_tuple(args.idm_frame_indices),
        chunk_horizon=args.chunk_horizon,
        chunk_stride=args.chunk_stride,
        clip_length=args.clip_length,
        action_key=action_key(args.state_type),
        state_type=args.state_type,
        include_action=False,
        explicit_chunks=explicit_chunks,
        max_samples=args.max_samples,
        dataset_base_path=args.dataset_base_path,
    ), starts, selected_sample_indices, num_samples


def triangle_weights(length: int) -> np.ndarray:
    if length <= 1:
        return np.ones((length,), dtype=np.float32)
    center = (length - 1) / 2.0
    positions = np.arange(length, dtype=np.float32)
    weights = 1.0 - np.abs(positions - center) / (center + 1.0)
    return np.maximum(weights, 1e-3).astype(np.float32)


def fuse_chunk_predictions(
    chunk_preds: list[np.ndarray],
    starts: list[int],
    clip_length: int,
) -> np.ndarray:
    if len(chunk_preds) != len(starts):
        raise ValueError(f"{len(chunk_preds)=} does not match {len(starts)=}")
    state_dim = int(chunk_preds[0].shape[-1])
    accum = np.zeros((clip_length, state_dim), dtype=np.float32)
    weight_sum = np.zeros((clip_length, 1), dtype=np.float32)
    for pred, start in zip(chunk_preds, starts):
        pred = np.asarray(pred, dtype=np.float32)
        if pred.ndim != 2:
            raise ValueError(f"Expected chunk pred with shape (T,D), got {pred.shape}")
        length = min(pred.shape[0], clip_length - int(start))
        if length <= 0:
            continue
        weights = triangle_weights(pred.shape[0])[:length, None]
        accum[start : start + length] += pred[:length] * weights
        weight_sum[start : start + length] += weights
    missing = weight_sum[:, 0] <= 0
    if missing.any():
        valid = np.where(~missing)[0]
        if valid.size == 0:
            raise ValueError("No valid chunk predictions to fuse.")
        for idx in np.where(missing)[0]:
            nearest = valid[np.argmin(np.abs(valid - idx))]
            accum[idx] = accum[nearest]
            weight_sum[idx] = 1.0
    return accum / np.maximum(weight_sum, 1e-8)


def fuse_state_chunks(
    chunk_preds: list[np.ndarray],
    starts: list[int],
    clip_length: int,
    state_type: str,
    q01: np.ndarray,
    q99: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if state_type != STATE_POSE_QUAT_8D:
        fused_norm = np.clip(
            fuse_chunk_predictions(chunk_preds, starts, clip_length),
            -1.0,
            1.0,
        ).astype(np.float32)
        return fused_norm, unnormalize_q99(fused_norm, q01, q99)

    if len(chunk_preds) != len(starts):
        raise ValueError(f"{len(chunk_preds)=} does not match {len(starts)=}")
    raw_chunks = []
    for pred in chunk_preds:
        raw = unnormalize_q99(pred, q01, q99)
        raw[:, 3:7] = make_quaternions_continuous(raw[:, 3:7])
        raw_chunks.append(raw)
    linear_accum = np.zeros((clip_length, 8), dtype=np.float32)
    weight_sum = np.zeros((clip_length,), dtype=np.float32)
    quat_accum = np.zeros((clip_length, 4), dtype=np.float32)

    for raw, start in zip(raw_chunks, starts):
        length = min(raw.shape[0], clip_length - int(start))
        if length <= 0:
            continue
        weights = triangle_weights(raw.shape[0])[:length]
        for offset in range(length):
            frame = int(start) + offset
            weight = float(weights[offset])
            linear_accum[frame, :3] += raw[offset, :3] * weight
            linear_accum[frame, 7] += raw[offset, 7] * weight
            quaternion = normalize_quaternions(raw[offset : offset + 1, 3:7])[0]
            if np.linalg.norm(quat_accum[frame]) > 1e-8 and np.dot(
                quat_accum[frame], quaternion
            ) < 0:
                quaternion = -quaternion
            quat_accum[frame] += quaternion * weight
            weight_sum[frame] += weight

    missing = weight_sum <= 0
    if np.any(missing):
        valid = np.where(~missing)[0]
        if valid.size == 0:
            raise ValueError("No valid chunk predictions to fuse.")
        for frame in np.where(missing)[0]:
            nearest = valid[np.argmin(np.abs(valid - frame))]
            linear_accum[frame] = linear_accum[nearest]
            quat_accum[frame] = quat_accum[nearest]
            weight_sum[frame] = weight_sum[nearest]

    fused_raw = np.zeros((clip_length, 8), dtype=np.float32)
    fused_raw[:, :3] = linear_accum[:, :3] / weight_sum[:, None]
    fused_raw[:, 7] = linear_accum[:, 7] / weight_sum
    fused_raw[:, 3:7] = make_quaternions_continuous(quat_accum)
    fused_norm = normalize_q99(fused_raw, q01, q99)
    fused_norm[:, 3:7] = fused_raw[:, 3:7]
    return fused_norm.astype(np.float32), fused_raw.astype(np.float32)


def write_pred_manifest(
    manifest_path: str | os.PathLike,
    output_dir: Path,
    write_manifest_path: str | os.PathLike,
    num_samples: int,
    allow_missing: bool = False,
    raw_output_dir: Path | None = None,
    state_type: str = STATE_POSE_7D,
    split: str | None = None,
) -> None:
    missing_paths = []
    output_paths = []
    for sample_index in range(int(num_samples)):
        save_path = output_dir / f"{sample_index:07d}.npy"
        output_paths.append(save_path)
        if not save_path.is_file():
            missing_paths.append(save_path)

    if missing_paths and not allow_missing:
        preview = "\n".join(str(path) for path in missing_paths[:10])
        raise FileNotFoundError(
            f"Missing {len(missing_paths)} pred_state files under {output_dir}. "
            f"First missing paths:\n{preview}"
        )

    write_manifest_path = Path(write_manifest_path)
    write_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = write_manifest_path.with_suffix(write_manifest_path.suffix + ".tmp")
    if state_type == STATE_POSE_7D:
        normalized_field = "pred_state"
        raw_field = "pred_state_raw"
        state_format = "xyz_rpy_gripper"
    elif state_type == STATE_POSE_QUAT_8D:
        normalized_field = "pred_state_quat8"
        raw_field = "pred_state_quat8_raw"
        state_format = "xyz_quaternion_xyzw_gripper"
    else:
        raise ValueError(f"Unsupported state_type {state_type!r}")

    with open(manifest_path, "r", encoding="utf-8") as src, temporary.open(
        "w", encoding="utf-8"
    ) as dst:
        written = 0
        for raw_line in src:
            if not raw_line.strip():
                continue
            if written >= int(num_samples):
                break
            sample = ensure_clip_identity(json.loads(raw_line), split=split)
            sample[normalized_field] = {
                "data": manifest_relative_path(
                    output_paths[written], write_manifest_path
                ),
                "format": state_format,
                "normalized": True,
            }
            if raw_output_dir is not None:
                raw_path = raw_output_dir / f"{written:07d}.npy"
                if raw_path.is_file() or allow_missing:
                    sample[raw_field] = {
                        "data": manifest_relative_path(raw_path, write_manifest_path),
                        "format": state_format,
                        "normalized": False,
                    }
            validate_clip_row(sample)
            dst.write(json.dumps(sample, ensure_ascii=False) + "\n")
            written += 1

    if written != int(num_samples):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Wrote {written} manifest rows, expected {num_samples}.")
    os.replace(temporary, write_manifest_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", default=None)
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--state_stat_path", required=True)
    parser.add_argument(
        "--data_config",
        choices=sorted(IDM_STATE_TYPE_BY_DATA_CONFIG),
        default="droid_state_pose_7d",
    )
    parser.add_argument("--state_type", choices=[STATE_POSE_7D, STATE_POSE_QUAT_8D], default=None)
    parser.add_argument("--dataset_base_path", default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--video_width", type=int, default=None)
    parser.add_argument("--video_height", type=int, default=None)
    parser.add_argument("--idm_cache_path", default=None)
    parser.add_argument("--cache_lru_size", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source_views", default="0,1")
    parser.add_argument("--idm_frame_indices", default="0,8,15")
    parser.add_argument("--chunk_horizon", type=int, default=16)
    parser.add_argument("--chunk_stride", type=int, default=8)
    parser.add_argument("--clip_length", type=int, default=81)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--write_manifest", default=None)
    parser.add_argument(
        "--split",
        help="DROID split if source rows do not contain split or data_type",
    )
    parser.add_argument("--raw_output_dir", default=None)
    parser.add_argument("--write_raw", action="store_true")
    parser.add_argument(
        "--save_chunk_predictions_dir",
        default=None,
        help=(
            "Optional directory for the normalized per-chunk predictions used "
            "before trajectory fusion. Each sample is stored as a compressed "
            "NPZ with chunk_predictions [K,H,D] and chunk_starts [K]."
        ),
    )
    parser.add_argument(
        "--resume_existing",
        action="store_true",
        help="Skip samples that already have complete normalized and raw prediction files.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument(
        "--manifest_only",
        action="store_true",
        help="Only write the pred_state manifest from existing .npy files.",
    )
    parser.add_argument(
        "--allow_missing_pred_state",
        action="store_true",
        help="Allow manifest rows to reference missing .npy files.",
    )
    args = parser.parse_args()
    if args.state_type is None:
        args.state_type = IDM_STATE_TYPE_BY_DATA_CONFIG[args.data_config]
    if args.idm_cache_path:
        cache_config_path = Path(args.idm_cache_path) / "cache_config.json"
        with cache_config_path.open("r", encoding="utf-8") as f:
            cache_config = json.load(f)
        args.data_config = str(cache_config.get("data_config", args.data_config))
        args.state_type = str(
            cache_config.get("state_type", IDM_STATE_TYPE_BY_DATA_CONFIG[args.data_config])
        )
    args.fps, args.video_width, args.video_height = resolve_idm_video_metadata(
        args.data_config,
        args.fps,
        args.video_width,
        args.video_height,
    )
    validate_shard_args(args.num_shards, args.shard_index)

    np.random.seed(int(args.seed) + int(args.shard_index))
    torch.manual_seed(int(args.seed) + int(args.shard_index))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_output_dir = (
        Path(args.raw_output_dir)
        if args.raw_output_dir
        else output_dir / "raw"
    )
    write_raw = bool(args.write_raw or args.state_type == STATE_POSE_QUAT_8D)
    if write_raw:
        raw_output_dir.mkdir(parents=True, exist_ok=True)
    chunk_predictions_dir = (
        None
        if args.save_chunk_predictions_dir in (None, "")
        else Path(args.save_chunk_predictions_dir)
    )
    if chunk_predictions_dir is not None:
        chunk_predictions_dir.mkdir(parents=True, exist_ok=True)

    if args.manifest_only:
        if not args.write_manifest:
            raise ValueError("--manifest_only requires --write_manifest.")
        num_manifest_samples = count_manifest_samples(args.manifest_path, args.max_samples)
        write_pred_manifest(
            args.manifest_path,
            output_dir,
            args.write_manifest,
            num_manifest_samples,
            allow_missing=args.allow_missing_pred_state,
            raw_output_dir=raw_output_dir if write_raw else None,
            state_type=args.state_type,
            split=args.split,
        )
        config = {
            "checkpoint_path": args.checkpoint_path,
            "manifest_path": args.manifest_path,
            "state_stat_path": args.state_stat_path,
            "output_dir": str(output_dir),
            "num_samples": int(num_manifest_samples),
            "state_type": args.state_type,
            "shape": [args.clip_length, state_dim(args.state_type)],
            "normalized": True,
            "manifest_only": True,
        }
        with (output_dir / "pred_state_config.json").open("w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return

    if args.checkpoint_path is None:
        raise ValueError("--checkpoint_path is required unless --manifest_only is set.")

    dataset, chunk_starts, selected_sample_indices, num_manifest_samples = build_dataset(args)
    if not selected_sample_indices:
        print(
            f"Shard {args.shard_index}/{args.num_shards} has no pending samples; "
            "all prediction files are complete."
        )
        return
    stats = load_state_stats(args.state_stat_path, args.state_type)
    q01, q99 = q01_q99(stats, args.state_type)
    output_dim = state_dim(args.state_type)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=DefaultDataCollatorGR00TIDM(),
    )

    model = IDM.from_pretrained(args.checkpoint_path)
    model.requires_grad_(False)
    model.eval()
    model.to(device)
    model.action_horizon = args.chunk_horizon
    model.config.action_horizon = args.chunk_horizon
    model.action_head.action_horizon = args.chunk_horizon
    model.action_head.config.action_horizon = args.chunk_horizon
    model.action_dim = 32
    model.config.action_dim = 32
    model.action_head.action_dim = 32
    model.action_head.config.action_dim = 32

    chunks_per_sample = len(chunk_starts)
    chunk_predictions: list[list[np.ndarray]] = [
        [] for _ in range(len(selected_sample_indices))
    ]
    flat_chunk_index = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prediction_start = time.perf_counter()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="predict:idm"):
            batch = move_batch_to_device(batch, device, model.action_head.dtype)
            pred = model.get_action(batch)["action_pred"].detach().float().cpu().numpy()
            pred = pred[..., :output_dim]
            pred = np.clip(pred, -1.0, 1.0).astype(np.float32)
            if args.state_type == STATE_POSE_QUAT_8D:
                pred[..., 3:7] = normalize_quaternions(pred[..., 3:7])
            for item in pred:
                local_sample_index = flat_chunk_index // chunks_per_sample
                chunk_predictions[local_sample_index].append(item)
                flat_chunk_index += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if os.environ.get("AURORAWORLD_BENCHMARK") == "1":
        print(json.dumps({"benchmark_stage": "idm_predict", "seconds": time.perf_counter() - prediction_start, "chunks": flat_chunk_index}), flush=True)
    expected_chunks = len(selected_sample_indices) * chunks_per_sample
    if flat_chunk_index != expected_chunks:
        raise RuntimeError(f"Predicted {flat_chunk_index} chunks, expected {expected_chunks}.")

    for global_sample_index, preds in tqdm(
        list(zip(selected_sample_indices, chunk_predictions)),
        desc="fuse:idm",
    ):
        if chunk_predictions_dir is not None:
            np.savez_compressed(
                chunk_predictions_dir / f"{global_sample_index:07d}.npz",
                chunk_predictions=np.stack(preds, axis=0).astype(np.float32),
                chunk_starts=np.asarray(chunk_starts, dtype=np.int64),
            )
        fused, fused_raw = fuse_state_chunks(
            preds,
            chunk_starts,
            args.clip_length,
            args.state_type,
            q01,
            q99,
        )
        save_rel = f"{global_sample_index:07d}.npy"
        save_path = output_dir / save_rel
        np.save(save_path, fused)
        if write_raw:
            np.save(raw_output_dir / save_rel, fused_raw)

    if args.write_manifest:
        if args.num_shards > 1:
            print(
                "Skipping --write_manifest during sharded inference. "
                "Run again with --manifest_only after all shards finish."
            )
        else:
            write_pred_manifest(
                args.manifest_path,
                output_dir,
                args.write_manifest,
                num_manifest_samples,
                allow_missing=args.allow_missing_pred_state,
                raw_output_dir=raw_output_dir if write_raw else None,
                state_type=args.state_type,
                split=args.split,
            )

    config = {
        "checkpoint_path": args.checkpoint_path,
        "manifest_path": args.manifest_path,
        "state_stat_path": args.state_stat_path,
        "data_config": args.data_config,
        "state_type": args.state_type,
        "dataset_base_path": args.dataset_base_path,
        "source_views": args.source_views,
        "idm_frame_indices": args.idm_frame_indices,
        "chunk_horizon": args.chunk_horizon,
        "chunk_stride": args.chunk_stride,
        "clip_length": args.clip_length,
        "chunk_starts": chunk_starts,
        "num_samples": int(num_manifest_samples),
        "num_shard_samples": len(selected_sample_indices),
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "selected_sample_indices": selected_sample_indices,
        "shape": [args.clip_length, output_dim],
        "normalized": True,
        "raw_output_dir": str(raw_output_dir) if write_raw else None,
        "chunk_predictions_dir": (
            str(chunk_predictions_dir) if chunk_predictions_dir is not None else None
        ),
        "quaternion_order": "xyzw" if args.state_type == STATE_POSE_QUAT_8D else None,
    }
    if args.num_shards == 1:
        config_path = output_dir / "pred_state_config.json"
    else:
        config_path = output_dir / (
            f"pred_state_config.shard_{args.shard_index:03d}_of_{args.num_shards:03d}.json"
        )
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
