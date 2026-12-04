#!/usr/bin/env python3
"""Export fused DROID quaternion IDM predictions as DiffSynth 7D state."""

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from auroraworld.contracts import (
    MODEL_FRAMES,
    ensure_clip_identity,
    manifest_relative_path,
    validate_clip_row,
)
from gr00t.data.idm_state import (
    STATE_POSE_7D,
    STATE_POSE_QUAT_8D,
    load_state_stats,
    normalize_q99,
    normalize_quaternions,
    pose_quat_8d_to_rpy_7d,
    q01_q99,
    quaternion_geodesic_error,
    unnormalize_q99,
)


def load_manifest(path: str | Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= int(max_samples):
                break
    if not rows:
        raise ValueError(f"No samples found in {path}")
    return rows


def prediction_file_is_valid(path: Path, expected_shape: tuple[int, int]) -> bool:
    if not path.is_file():
        return False
    try:
        return np.load(path, mmap_mode="r").shape == expected_shape
    except Exception:
        return False


def convert_quat8_prediction(
    quat_normalized: np.ndarray,
    quat_q01: np.ndarray,
    quat_q99: np.ndarray,
    rpy_q01: np.ndarray,
    rpy_q99: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    quat_normalized = np.asarray(quat_normalized, dtype=np.float32)
    if quat_normalized.ndim != 2 or quat_normalized.shape[1] != 8:
        raise ValueError(
            f"Expected quaternion prediction shape (T,8), got {quat_normalized.shape}"
        )
    if not np.isfinite(quat_normalized).all():
        raise ValueError("Quaternion prediction contains NaN or infinity.")

    quat_raw = unnormalize_q99(quat_normalized, quat_q01, quat_q99)
    quat_raw[:, 3:7] = normalize_quaternions(quat_raw[:, 3:7])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        rpy_raw = pose_quat_8d_to_rpy_7d(quat_raw)
    rpy_normalized = normalize_q99(rpy_raw, rpy_q01, rpy_q99)

    roundtrip_quaternion = Rotation.from_euler("xyz", rpy_raw[:, 3:6]).as_quat()
    roundtrip_error = quaternion_geodesic_error(
        quat_raw[:, 3:7], roundtrip_quaternion
    )
    return (
        rpy_normalized.astype(np.float32),
        rpy_raw.astype(np.float32),
        quat_raw.astype(np.float32),
        float(np.degrees(roundtrip_error).max(initial=0.0)),
    )


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


def build_export_manifest_row(
    source_row: dict[str, Any],
    *,
    output_manifest: str | Path,
    normalized_path: str | Path,
    raw_path: str | Path,
    quat_path: str | Path,
    quat_raw_path: str | Path | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    """Build one canonical row whose generated references are manifest-relative."""

    row = ensure_clip_identity(source_row, split=split)
    row["pred_state"] = {
        "data": manifest_relative_path(normalized_path, output_manifest),
        "format": "xyz_rpy_gripper",
        "normalized": True,
    }
    row["pred_state_raw"] = {
        "data": manifest_relative_path(raw_path, output_manifest),
        "format": "xyz_rpy_gripper",
        "normalized": False,
    }
    row["pred_state_quat8"] = {
        "data": manifest_relative_path(quat_path, output_manifest),
        "format": "xyz_quaternion_xyzw_gripper",
        "normalized": True,
    }
    if quat_raw_path is not None:
        row["pred_state_quat8_raw"] = {
            "data": manifest_relative_path(quat_raw_path, output_manifest),
            "format": "xyz_quaternion_xyzw_gripper",
            "normalized": False,
        }
    validate_clip_row(row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-path", required=True)
    parser.add_argument("--quat-pred-dir", required=True)
    parser.add_argument("--quat-state-stat-path", required=True)
    parser.add_argument("--rpy-state-stat-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--write-manifest", required=True)
    parser.add_argument("--quat-raw-pred-dir", default=None)
    parser.add_argument("--clip-length", type=int, default=81)
    parser.add_argument(
        "--split",
        help="DROID split if source rows do not contain split or data_type",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if int(args.clip_length) != MODEL_FRAMES:
        raise ValueError(f"Canonical AuroraWorld clips require --clip-length={MODEL_FRAMES}")
    rows = load_manifest(args.manifest_path, args.max_samples)
    manifest_path = Path(args.write_manifest)
    quat_pred_dir = Path(args.quat_pred_dir)
    quat_raw_pred_dir = (
        Path(args.quat_raw_pred_dir)
        if args.quat_raw_pred_dir
        else quat_pred_dir / "raw"
    )
    output_dir = Path(args.output_dir)
    raw_output_dir = output_dir / "raw"
    if output_dir.resolve() == quat_pred_dir.resolve():
        raise ValueError("--output-dir must differ from --quat-pred-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_output_dir.mkdir(parents=True, exist_ok=True)

    quat_stats = load_state_stats(args.quat_state_stat_path, STATE_POSE_QUAT_8D)
    quat_q01, quat_q99 = q01_q99(quat_stats, STATE_POSE_QUAT_8D)
    rpy_stats = load_state_stats(args.rpy_state_stat_path, STATE_POSE_7D)
    rpy_q01, rpy_q99 = q01_q99(rpy_stats, STATE_POSE_7D)
    expected_quat_shape = (int(args.clip_length), 8)
    expected_rpy_shape = (int(args.clip_length), 7)

    exported_rows = []
    roundtrip_errors = []
    quaternion_norm_min = float("inf")
    quaternion_norm_max = float("-inf")
    for sample_index, source_row in enumerate(
        tqdm(rows, desc="export:quat8-to-diffsynth")
    ):
        filename = f"{sample_index:07d}.npy"
        quat_path = quat_pred_dir / filename
        if not prediction_file_is_valid(quat_path, expected_quat_shape):
            raise FileNotFoundError(
                f"Missing or invalid native quaternion prediction: {quat_path}; "
                f"expected shape {expected_quat_shape}"
            )
        quat_normalized = np.load(quat_path).astype(np.float32)
        rpy_normalized, rpy_raw, quat_raw, roundtrip_error = convert_quat8_prediction(
            quat_normalized,
            quat_q01,
            quat_q99,
            rpy_q01,
            rpy_q99,
        )
        norms = np.linalg.norm(quat_raw[:, 3:7], axis=1)
        quaternion_norm_min = min(quaternion_norm_min, float(norms.min()))
        quaternion_norm_max = max(quaternion_norm_max, float(norms.max()))
        roundtrip_errors.append(roundtrip_error)

        normalized_path = output_dir / filename
        raw_path = raw_output_dir / filename
        if not (
            args.resume
            and prediction_file_is_valid(normalized_path, expected_rpy_shape)
            and prediction_file_is_valid(raw_path, expected_rpy_shape)
        ):
            np.save(normalized_path, rpy_normalized)
            np.save(raw_path, rpy_raw)

        native_raw_path = quat_raw_pred_dir / filename
        row = build_export_manifest_row(
            source_row,
            output_manifest=manifest_path,
            normalized_path=normalized_path,
            raw_path=raw_path,
            quat_path=quat_path,
            quat_raw_path=native_raw_path if native_raw_path.is_file() else None,
            split=args.split,
        )
        exported_rows.append(row)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with temporary_manifest.open("w", encoding="utf-8") as handle:
        for row in exported_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary_manifest, manifest_path)

    summary = {
        "source_manifest": str(Path(args.manifest_path)),
        "output_manifest": str(manifest_path),
        "quat_pred_dir": str(quat_pred_dir),
        "output_dir": str(output_dir),
        "num_samples": len(exported_rows),
        "clip_length": int(args.clip_length),
        "native_state_format": "xyz_quaternion_xyzw_gripper",
        "diffsynth_state_format": "xyz_rpy_gripper",
        "diffsynth_normalized": True,
        "quaternion_norm_min": quaternion_norm_min,
        "quaternion_norm_max": quaternion_norm_max,
        "roundtrip_rotation_error_max_deg": max(roundtrip_errors, default=0.0),
        "quat_state_stat_path": str(Path(args.quat_state_stat_path)),
        "rpy_state_stat_path": str(Path(args.rpy_state_stat_path)),
    }
    write_json_atomic(output_dir / "export_config.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
