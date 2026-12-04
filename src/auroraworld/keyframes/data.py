from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from auroraworld.contracts import resolve_manifest_path

from .utils import resolve_path


def action_state_from_rpy(state_7d: np.ndarray) -> dict[str, np.ndarray]:
    """Convert ``[x, y, z, roll, pitch, yaw, gripper]`` to selector input."""

    state = np.asarray(state_7d, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != 7:
        raise ValueError(f"state_7d must have shape (T, 7), got {state.shape}")
    quat_xyzw = Rotation.from_euler("xyz", state[:, 3:6], degrees=False).as_quat()
    quat_wxyz = np.concatenate([quat_xyzw[:, 3:4], quat_xyzw[:, :3]], axis=1)
    return {
        "position": state[:, :3].astype(np.float32),
        "quat_wxyz": quat_wxyz.astype(np.float32),
        "gripper": state[:, 6].astype(np.float32),
    }


def action_state_from_quat_xyzw(state_8d: np.ndarray) -> dict[str, np.ndarray]:
    """Convert ``[x, y, z, qx, qy, qz, qw, gripper]`` to selector input."""

    state = np.asarray(state_8d, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != 8:
        raise ValueError(f"state_8d must have shape (T, 8), got {state.shape}")
    return {
        "position": state[:, :3].astype(np.float32),
        "quat_wxyz": state[:, [6, 3, 4, 5]].astype(np.float32),
        "gripper": state[:, 7].astype(np.float32),
    }


def _read_lerobot_schema(path: str) -> dict[str, np.ndarray]:
    table = pq.read_table(
        path,
        columns=["observation.cartesian_position", "observation.gripper_position"],
    )
    cartesian = np.asarray(table["observation.cartesian_position"].to_pylist(), dtype=np.float32)
    if cartesian.ndim != 2 or cartesian.shape[1] != 7:
        raise ValueError(f"Unexpected cartesian position shape {cartesian.shape}")
    return {
        "position": cartesian[:, :3],
        "quat_wxyz": cartesian[:, 3:7],
        "gripper": np.asarray(
            table["observation.gripper_position"].to_pylist(), dtype=np.float32
        ).reshape(-1),
    }


def _read_droid_schema(path: str) -> dict[str, np.ndarray]:
    table = pq.read_table(
        path,
        columns=[
            "observation.state.cartesian_position",
            "observation.state.gripper_position",
        ],
    )
    cartesian = np.asarray(
        table["observation.state.cartesian_position"].to_pylist(), dtype=np.float32
    )
    if cartesian.ndim != 2 or cartesian.shape[1] < 7:
        raise ValueError(f"Unexpected cartesian position shape {cartesian.shape}")
    return {
        "position": cartesian[:, :3],
        "quat_wxyz": cartesian[:, 3:7],
        "gripper": np.asarray(
            table["observation.state.gripper_position"].to_pylist(), dtype=np.float32
        ).reshape(-1),
    }


def _read_flat_state_schema(path: str) -> dict[str, np.ndarray]:
    table = pq.read_table(path, columns=["observation.state"])
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    if state.ndim != 2 or state.shape[1] < 26:
        raise ValueError(f"Unexpected observation.state shape {state.shape}")
    return action_state_from_rpy(state[:, [19, 20, 21, 22, 23, 24, 25]])


def _read_full_action_state(path: str) -> dict[str, np.ndarray]:
    if Path(path).suffix == ".npy":
        state = np.load(path, allow_pickle=False)
        if state.ndim == 2 and state.shape[1] == 7:
            return action_state_from_rpy(state)
        if state.ndim == 2 and state.shape[1] == 8:
            return action_state_from_quat_xyzw(state)
        raise ValueError(
            "NPY state must have shape (T, 7) for RPY or (T, 8) for xyzw "
            f"quaternion pose, got {state.shape}"
        )

    errors: list[Exception] = []
    for reader in (_read_lerobot_schema, _read_droid_schema, _read_flat_state_schema):
        try:
            return reader(path)
        except Exception as error:
            errors.append(error)
    messages = "; ".join(str(error) for error in errors)
    raise ValueError(f"Could not read a supported robot-state schema from {path}: {messages}")


def _slice_and_pad(
    values: np.ndarray,
    *,
    start: int,
    real_length: int,
    target_length: int,
    pad_mode: str | None,
) -> np.ndarray:
    sliced = values[start : start + min(real_length, target_length)]
    if sliced.shape[0] == 0:
        raise ValueError("Robot-state slice is empty")
    if sliced.shape[0] < target_length:
        if pad_mode not in (None, "repeat_last"):
            raise ValueError(f"Unsupported state pad_mode={pad_mode!r}")
        padding = np.repeat(sliced[-1:], target_length - sliced.shape[0], axis=0)
        sliced = np.concatenate([sliced, padding], axis=0)
    return sliced


def read_action_state(
    base_path: str | Path,
    row: dict[str, Any],
    num_frames: int = 81,
    trajectory_field: str = "state",
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Read a Parquet state or raw 7-D/8-D NPY prediction from a metadata row."""

    if trajectory_field not in row:
        raise KeyError(f"Missing trajectory field {trajectory_field!r} in metadata row")
    item = row[trajectory_field]
    path = str(
        resolve_manifest_path(item, manifest_path=manifest_path)
        if manifest_path is not None
        else resolve_path(base_path, item)
    )
    start = int(item.get("start_frame", 0)) if isinstance(item, dict) else 0
    valid_frames = max(1, min(int(row.get("valid_frames", num_frames)), int(num_frames)))
    end = (
        int(item.get("end_frame", start + valid_frames - 1))
        if isinstance(item, dict)
        else start + valid_frames - 1
    )
    pad_to = item.get("pad_to_frames") if isinstance(item, dict) else None
    pad_mode = item.get("pad_mode") if isinstance(item, dict) else None
    real_length = max(1, end - start + 1)
    target_length = min(int(pad_to) if pad_to is not None else real_length, int(num_frames))
    full_state = _read_full_action_state(path)

    output: dict[str, np.ndarray] = {}
    for key, values in full_state.items():
        aligned = _slice_and_pad(
            values,
            start=start,
            real_length=real_length,
            target_length=target_length,
            pad_mode=pad_mode,
        )
        while aligned.shape[0] < num_frames:
            aligned = np.concatenate([aligned, aligned[-1:]], axis=0)
        output[key] = aligned[:num_frames].astype(np.float32)
    return output
