from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from auroraworld.contracts import ensure_clip_identity


MODEL_FRAMES = 81
VIEW_NAMES = ("left_external", "right_external")


@dataclass(frozen=True)
class PreparedSample:
    root: Path
    manifest: Path
    camera_data: Path
    prompt: str
    fps: float
    valid_frames: int


def _load_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def _video_length(path: Path) -> int:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if count < 1:
        raise ValueError(f"Video contains no frames: {path}")
    return count


def _rotation_to_quaternion_wxyz(matrix: np.ndarray) -> np.ndarray:
    rotation = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (rotation[2, 1] - rotation[1, 2]) / scale
        qy = (rotation[0, 2] - rotation[2, 0]) / scale
        qz = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        axis = int(np.argmax(np.diag(rotation)))
        if axis == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            qw = (rotation[2, 1] - rotation[1, 2]) / scale
            qx = 0.25 * scale
            qy = (rotation[0, 1] + rotation[1, 0]) / scale
            qz = (rotation[0, 2] + rotation[2, 0]) / scale
        elif axis == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            qw = (rotation[0, 2] - rotation[2, 0]) / scale
            qx = (rotation[0, 1] + rotation[1, 0]) / scale
            qy = 0.25 * scale
            qz = (rotation[1, 2] + rotation[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            qw = (rotation[1, 0] - rotation[0, 1]) / scale
            qx = (rotation[0, 2] + rotation[2, 0]) / scale
            qy = (rotation[1, 2] + rotation[2, 1]) / scale
            qz = 0.25 * scale
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    return quaternion / np.linalg.norm(quaternion)


def _camera_values(value: dict, name: str) -> tuple[list[float], list[float]]:
    intrinsics = np.asarray(value.get("intrinsics"), dtype=np.float32)
    transform = np.asarray(value.get("camera_to_robot"), dtype=np.float64)
    if intrinsics.shape != (4,):
        raise ValueError(f"{name}.intrinsics must be [fx, fy, cx, cy]")
    if transform.shape != (4, 4):
        raise ValueError(f"{name}.camera_to_robot must be a 4x4 matrix")
    fx, fy, cx, cy = intrinsics.tolist()
    droid_intrinsics = [fx, cx, fy, cy]
    quaternion = _rotation_to_quaternion_wxyz(transform[:3, :3])
    pose = [*transform[:3, 3].tolist(), *quaternion.tolist()]
    return droid_intrinsics, pose


def prepare_sample(input_dir: str | Path, work_dir: str | Path) -> PreparedSample:
    input_root = Path(input_dir).expanduser().resolve()
    output_root = Path(work_dir).expanduser().resolve()
    sample = _load_object(input_root / "sample.json")
    cameras = _load_object(input_root / "cameras.json")
    left_video = input_root / str(sample.get("left_video", "left.mp4"))
    right_video = input_root / str(sample.get("right_video", "right.mp4"))
    for path in (left_video, right_video):
        if not path.is_file():
            raise FileNotFoundError(path)

    valid_frames = min(MODEL_FRAMES, _video_length(left_video), _video_length(right_video))
    fps = float(sample.get("fps", 15.0))
    prompt = str(sample.get("prompt", "Perform the task."))
    views = cameras.get("views")
    if not isinstance(views, dict):
        raise ValueError("cameras.json must contain a views object")

    columns: dict[str, list[list[float]]] = {}
    for public_name, internal_name in zip(("left", "right"), VIEW_NAMES, strict=True):
        camera = views.get(public_name)
        if not isinstance(camera, dict):
            raise ValueError(f"cameras.json is missing views.{public_name}")
        intrinsics, pose = _camera_values(camera, f"views.{public_name}")
        columns[f"{internal_name}_camera_intrinsics"] = [intrinsics] * MODEL_FRAMES
        columns[f"{internal_name}_camera_to_robot_extrinsics"] = [pose] * MODEL_FRAMES

    import pyarrow as pa
    import pyarrow.parquet as pq

    output_root.mkdir(parents=True, exist_ok=True)
    camera_path = output_root / "cameras.parquet"
    pq.write_table(pa.table(columns), camera_path)
    manifest_path = output_root / "input.jsonl"

    def video_ref(path: Path) -> dict:
        return {
            "data": str(path),
            "start_frame": 0,
            "end_frame": valid_frames - 1,
            "pad_to_frames": MODEL_FRAMES,
            "pad_mode": "repeat_last",
        }

    row = ensure_clip_identity(
        {
            "data_type": "inference",
            "episode_index": 0,
            "start_frame": 0,
            "end_frame": valid_frames - 1,
            "length": MODEL_FRAMES,
            "valid_frames": valid_frames,
            "video": [video_ref(left_video), video_ref(right_video)],
            "state": {
                "data": str(camera_path),
                "start_frame": 0,
                "end_frame": valid_frames - 1,
                "pad_to_frames": MODEL_FRAMES,
                "pad_mode": "repeat_last",
            },
            "source_views": [0, 1],
            "target_view": 2,
            "prompt": prompt,
        }
    )
    manifest_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return PreparedSample(output_root, manifest_path, camera_path, prompt, fps, valid_frames)
