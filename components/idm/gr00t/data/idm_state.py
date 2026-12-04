import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


STATE_POSE_7D = "state_pose_7d"
STATE_POSE_QUAT_8D = "state_pose_quat_8d"
SUPPORTED_STATE_TYPES = (STATE_POSE_7D, STATE_POSE_QUAT_8D)


def state_dim(state_type: str) -> int:
    if state_type == STATE_POSE_7D:
        return 7
    if state_type == STATE_POSE_QUAT_8D:
        return 8
    raise ValueError(f"Unsupported state_type={state_type!r}")


def action_key(state_type: str) -> str:
    state_dim(state_type)
    return f"action.{state_type}"


def load_state_stats(path: str | Path, state_type: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if state_type not in payload:
        raise KeyError(f"Missing {state_type!r} in state stats: {path}")
    stats = payload[state_type]
    dim = state_dim(state_type)
    for key in ("min", "max", "mean", "std"):
        values = np.asarray(stats[key], dtype=np.float32)
        if values.shape != (dim,):
            raise ValueError(f"Expected {state_type}.{key} shape {(dim,)}, got {values.shape}")
    return stats


def q01_q99(stats: dict, state_type: str) -> tuple[np.ndarray, np.ndarray]:
    dim = state_dim(state_type)
    q01 = np.asarray(stats.get("q01", stats.get("p01")), dtype=np.float32)
    q99 = np.asarray(stats.get("q99", stats.get("p99")), dtype=np.float32)
    if q01.shape != (dim,) or q99.shape != (dim,):
        raise ValueError(f"Expected q01/q99 shape {(dim,)}, got {q01.shape=} {q99.shape=}")
    return q01, q99


def normalize_q99(values: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    normalized = np.zeros_like(values)
    mask = q01 != q99
    normalized[..., mask] = 2.0 * (
        (values[..., mask] - q01[mask]) / (q99[mask] - q01[mask])
    ) - 1.0
    normalized[..., ~mask] = values[..., ~mask]
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def unnormalize_q99(values: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return ((values + 1.0) * 0.5 * (q99 - q01) + q01).astype(np.float32)


def normalize_quaternions(quaternions: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    quaternions = np.asarray(quaternions, dtype=np.float32)
    norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
    normalized = quaternions / np.maximum(norms, eps)
    invalid = norms[..., 0] <= eps
    if np.any(invalid):
        normalized = normalized.copy()
        normalized[invalid] = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return normalized.astype(np.float32)


def make_quaternions_continuous(quaternions: np.ndarray, canonicalize_first: bool = True) -> np.ndarray:
    quaternions = normalize_quaternions(quaternions).copy()
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError(f"Expected quaternion sequence shape (T,4), got {quaternions.shape}")
    if len(quaternions) == 0:
        return quaternions
    if canonicalize_first and quaternions[0, 3] < 0:
        quaternions[0] *= -1.0
    for index in range(1, len(quaternions)):
        if float(np.dot(quaternions[index - 1], quaternions[index])) < 0.0:
            quaternions[index] *= -1.0
    return quaternions


def summarize_quaternion_states(sequences: list[np.ndarray]) -> dict:
    if not sequences:
        raise ValueError("At least one quaternion state sequence is required.")
    values = np.concatenate(
        [np.asarray(sequence, dtype=np.float32) for sequence in sequences], axis=0
    )
    if values.ndim != 2 or values.shape[1] != 8:
        raise ValueError(
            f"Expected concatenated quaternion states with shape (N,8), got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("Quaternion states contain NaN or infinity.")

    values = values.copy()
    values[:, 3:7] = normalize_quaternions(values[:, 3:7])
    q01 = np.percentile(values, 1, axis=0).astype(np.float32)
    q99 = np.percentile(values, 99, axis=0).astype(np.float32)
    # Component-wise percentile scaling would deform the quaternion sphere.
    q01[3:7] = -1.0
    q99[3:7] = 1.0
    return {
        "shape": [8],
        "representation": "xyz_quaternion_gripper",
        "quaternion_order": "xyzw",
        "quaternion_normalization": "unit_norm_identity_q99",
        "min": values.min(axis=0).astype(float).tolist(),
        "max": values.max(axis=0).astype(float).tolist(),
        "p01": q01.astype(float).tolist(),
        "p99": q99.astype(float).tolist(),
        "q01": q01.astype(float).tolist(),
        "q99": q99.astype(float).tolist(),
        "mean": values.mean(axis=0).astype(float).tolist(),
        "std": values.std(axis=0).astype(float).tolist(),
        "num_frames": int(values.shape[0]),
    }


def pose_rpy_7d_to_quat_8d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError(f"Expected pose RPY shape (T,7), got {values.shape}")
    quaternions = Rotation.from_euler("xyz", values[:, 3:6], degrees=False).as_quat()
    quaternions = make_quaternions_continuous(quaternions.astype(np.float32))
    return np.concatenate([values[:, :3], quaternions, values[:, 6:7]], axis=1).astype(np.float32)


def pose_quat_8d_to_rpy_7d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 8:
        raise ValueError(f"Expected pose quaternion shape (T,8), got {values.shape}")
    quaternions = normalize_quaternions(values[:, 3:7])
    euler = Rotation.from_quat(quaternions).as_euler("xyz", degrees=False).astype(np.float32)
    return np.concatenate([values[:, :3], euler, values[:, 7:8]], axis=1).astype(np.float32)


def quaternion_geodesic_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-12)
    target /= np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-12)
    dots = np.abs(np.sum(pred * target, axis=-1))
    return (2.0 * np.arccos(np.clip(dots, 0.0, 1.0))).astype(np.float32)
