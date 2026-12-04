import json
import os
from pathlib import Path
from typing import Any

import av
import imageio
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from gr00t.data.schema import DatasetMetadata
from gr00t.data.idm_state import (
    STATE_POSE_7D,
    STATE_POSE_QUAT_8D,
    SUPPORTED_STATE_TYPES,
    action_key as state_action_key,
    make_quaternions_continuous,
)


def make_chunk_starts(clip_length: int = 81, chunk_horizon: int = 16, chunk_stride: int = 8) -> list[int]:
    clip_length = int(clip_length)
    chunk_horizon = int(chunk_horizon)
    chunk_stride = int(chunk_stride)
    if clip_length <= 0 or chunk_horizon <= 0 or chunk_stride <= 0:
        raise ValueError(
            f"Invalid chunk config: clip_length={clip_length}, "
            f"chunk_horizon={chunk_horizon}, chunk_stride={chunk_stride}"
        )
    last_start = max(0, clip_length - chunk_horizon)
    starts = [0]
    while starts[-1] + chunk_stride + chunk_horizon <= clip_length:
        starts.append(starts[-1] + chunk_stride)
    if starts[-1] != last_start:
        if len(starts) > 1 and last_start - starts[-1] < (chunk_stride / 2.0):
            starts[-1] = last_start
        else:
            starts.append(last_start)
    return starts


class DroidStatePoseIDMDataset(Dataset):
    """DROID cross-view manifest dataset for IDM training/inference.

    Each item uses source-view video keyframes as IDM visual observations and
    a chunk of the state_pose_7d trajectory as the action target.
    """

    def __init__(
        self,
        manifest_path: str | os.PathLike,
        transforms,
        metadata: DatasetMetadata,
        source_views: tuple[int, ...] | list[int] | None = None,
        frame_indices: tuple[int, ...] | list[int] = (0, 40, 80),
        chunk_horizon: int = 16,
        chunk_stride: int = 8,
        clip_length: int = 81,
        action_key: str = "action.state_pose_7d",
        state_type: str = "state_pose_7d",
        include_action: bool = True,
        explicit_chunks: list[tuple[int, int]] | None = None,
        max_samples: int | None = None,
        dataset_base_path: str | os.PathLike | None = None,
    ):
        if state_type not in SUPPORTED_STATE_TYPES:
            raise ValueError(f"Unsupported state_type={state_type!r}")
        self.manifest_path = Path(manifest_path)
        self.dataset_base_path = (
            None if dataset_base_path in (None, "") else Path(dataset_base_path)
        )
        self.transforms = transforms
        self.metadata = metadata
        self.source_views = None if source_views is None else tuple(int(v) for v in source_views)
        self.frame_indices = tuple(int(i) for i in frame_indices)
        if self.source_views is not None and len(self.source_views) * len(self.frame_indices) > 6:
            raise ValueError(
                "DROID IDM uses GR00TIDMTransform(max_num_images_per_sequence=6); "
                f"got {len(self.source_views)} source views x {len(self.frame_indices)} frames."
            )
        self.action_key = (
            state_action_key(state_type)
            if action_key == "action.state_pose_7d" and state_type != STATE_POSE_7D
            else action_key
        )
        self.include_action = bool(include_action)
        self.state_type = state_type
        self.chunk_horizon = int(chunk_horizon)
        self.chunk_stride = int(chunk_stride)
        self.clip_length = int(clip_length)
        self.tag = metadata.embodiment_tag.value

        with self.manifest_path.open("r", encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f if line.strip()]
        if max_samples is not None:
            self.samples = self.samples[: int(max_samples)]
        if explicit_chunks is None:
            starts = make_chunk_starts(self.clip_length, self.chunk_horizon, self.chunk_stride)
            self.index: list[tuple[int, int]] = [
                (sample_idx, start)
                for sample_idx in range(len(self.samples))
                for start in starts
            ]
        else:
            self.index = [(int(sample_idx), int(chunk_start)) for sample_idx, chunk_start in explicit_chunks]

        self.set_transforms_metadata(metadata)

    def __len__(self) -> int:
        return len(self.index)

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        self.transforms.set_metadata(metadata)

    @staticmethod
    def _resolve_path(path: str, base_path: str | os.PathLike | None = None) -> str:
        if os.path.isabs(path) or base_path is None:
            return path
        return os.path.join(os.fspath(base_path), path)

    @staticmethod
    def _resolve_frame_ids(
        video_ref: dict[str, Any],
        frame_offsets: tuple[int, ...] | list[int],
        chunk_start: int,
    ) -> list[int]:
        start = int(video_ref.get("start_frame", 0))
        end = int(video_ref.get("end_frame", start))
        pad_to = video_ref.get("pad_to_frames")
        if pad_to is not None:
            logical_length = int(pad_to)
        else:
            logical_length = end - start + 1
        if logical_length <= 0:
            raise ValueError(f"Invalid video frame range for {video_ref['data']}: {video_ref}")

        frame_ids = []
        for offset in frame_offsets:
            clamped_offset = min(max(int(chunk_start) + int(offset), 0), logical_length - 1)
            frame_ids.append(min(start + clamped_offset, end))
        return frame_ids

    @staticmethod
    def _read_video_frame_map_imageio(path: str, frame_ids: list[int]) -> dict[int, np.ndarray]:
        frames = {}
        reader = imageio.get_reader(path)
        try:
            for frame_id in frame_ids:
                try:
                    frames[int(frame_id)] = reader.get_data(int(frame_id))
                except StopIteration as exc:
                    raise IndexError(
                        f"imageio could not decode frame {frame_id} from {path}"
                    ) from exc
        finally:
            reader.close()
        return frames

    @staticmethod
    def _read_video_frame_map_av(path: str, frame_ids: list[int]) -> dict[int, np.ndarray]:
        requested = {int(frame_id) for frame_id in frame_ids}
        frames = {}
        with av.open(path) as container:
            stream = container.streams.video[0]
            for frame_index, frame in enumerate(container.decode(stream)):
                if frame_index in requested:
                    frames[frame_index] = frame.to_ndarray(format="rgb24")
                    if len(frames) == len(requested):
                        break
        missing = sorted(requested - set(frames))
        if missing:
            raise IndexError(f"Could not decode frames {missing} from {path}")
        return frames

    @staticmethod
    def _read_video_frame_map_decord(path: str, frame_ids: list[int]) -> dict[int, np.ndarray]:
        from decord import VideoReader, cpu

        reader = VideoReader(path, ctx=cpu(0), num_threads=1)
        batch = reader.get_batch([int(frame_id) for frame_id in frame_ids]).asnumpy()
        return {int(frame_id): batch[i] for i, frame_id in enumerate(frame_ids)}

    @classmethod
    def _read_video_frame_map(
        cls,
        path: str,
        frame_ids: list[int],
        backend: str = "imageio",
    ) -> dict[int, np.ndarray]:
        unique_frame_ids = sorted({int(frame_id) for frame_id in frame_ids})
        if not unique_frame_ids:
            raise ValueError(f"No frame ids requested for {path}.")

        if backend == "auto":
            try:
                frames = cls._read_video_frame_map_decord(path, unique_frame_ids)
            except Exception:
                try:
                    frames = cls._read_video_frame_map_av(path, unique_frame_ids)
                except Exception:
                    frames = cls._read_video_frame_map_imageio(path, unique_frame_ids)
        elif backend == "decord":
            frames = cls._read_video_frame_map_decord(path, unique_frame_ids)
        elif backend == "av":
            frames = cls._read_video_frame_map_av(path, unique_frame_ids)
        elif backend == "imageio":
            frames = cls._read_video_frame_map_imageio(path, unique_frame_ids)
        else:
            raise ValueError(f"Unsupported video backend: {backend!r}")

        cleaned = {}
        for frame_id, frame in frames.items():
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            if frame.ndim != 3 or frame.shape[-1] < 3:
                raise ValueError(f"Unexpected video frame shape from {path}: {frame.shape}")
            cleaned[int(frame_id)] = frame[..., :3]
        return cleaned

    @classmethod
    def _read_video_keyframes(
        cls,
        video_ref: dict[str, Any],
        frame_offsets: tuple[int, ...],
        chunk_start: int = 0,
        base_path: str | os.PathLike | None = None,
    ) -> np.ndarray:
        path = cls._resolve_path(video_ref["data"], base_path)
        frame_ids = cls._resolve_frame_ids(video_ref, frame_offsets, chunk_start)
        frame_map = cls._read_video_frame_map(path, frame_ids, backend="av")
        return np.stack([frame_map[frame_id] for frame_id in frame_ids], axis=0)

    @staticmethod
    def _load_pose_source(parquet_path: str) -> tuple[str, np.ndarray, np.ndarray]:
        """Return (orientation format, cartesian pose, gripper).

        DROID's 7D cartesian columns have the fixed layout xyz+wxyz. Six-dimensional
        cartesian columns and observation.state fallbacks contain xyz+RPY.
        """

        schema_names = set(pq.read_schema(parquet_path).names)
        droid_columns = {
            "observation.state.cartesian_position",
            "observation.state.gripper_position",
        }
        lerobot_columns = {
            "observation.cartesian_position",
            "observation.gripper_position",
        }

        if droid_columns <= schema_names:
            table = pq.read_table(parquet_path, columns=sorted(droid_columns))
            cartesian = np.asarray(
                table["observation.state.cartesian_position"].to_pylist(),
                dtype=np.float32,
            )
            gripper = np.asarray(
                table["observation.state.gripper_position"].to_pylist(),
                dtype=np.float32,
            ).reshape(-1, 1)
        elif lerobot_columns <= schema_names:
            table = pq.read_table(parquet_path, columns=sorted(lerobot_columns))
            cartesian = np.asarray(
                table["observation.cartesian_position"].to_pylist(),
                dtype=np.float32,
            )
            gripper = np.asarray(
                table["observation.gripper_position"].to_pylist(),
                dtype=np.float32,
            ).reshape(-1, 1)
        elif "observation.state" in schema_names:
            table = pq.read_table(parquet_path, columns=["observation.state"])
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            if state.ndim != 2:
                raise ValueError(
                    f"Unexpected observation.state shape in {parquet_path}: {state.shape}"
                )
            if state.shape[1] == 7:
                return "rpy", state[:, :6], state[:, 6:7]
            if state.shape[1] < 26:
                raise ValueError(
                    f"Unexpected observation.state shape in {parquet_path}: {state.shape}"
                )
            return "rpy", state[:, 19:25], state[:, 25:26]
        else:
            raise KeyError(
                f"No supported DROID pose columns in {parquet_path}; available={sorted(schema_names)}"
            )

        if cartesian.ndim != 2 or cartesian.shape[0] != gripper.shape[0]:
            raise ValueError(
                f"Mismatched cartesian/gripper shapes in {parquet_path}: "
                f"{cartesian.shape}, {gripper.shape}"
            )
        if cartesian.shape[1] == 6:
            return "rpy", cartesian, gripper
        if cartesian.shape[1] == 7:
            return "wxyz", cartesian, gripper
        raise ValueError(f"Unexpected cartesian shape in {parquet_path}: {cartesian.shape}")

    @classmethod
    def _load_state_pose_7d_full(cls, parquet_path: str) -> np.ndarray:
        orientation_format, cartesian, gripper = cls._load_pose_source(parquet_path)
        if orientation_format == "rpy":
            return np.concatenate([cartesian, gripper], axis=1).astype(np.float32)

        quat_xyzw = np.concatenate([cartesian[:, 4:7], cartesian[:, 3:4]], axis=1)
        quat_xyzw = cls._validate_source_quaternions(quat_xyzw, parquet_path)
        euler = Rotation.from_quat(quat_xyzw).as_euler("xyz", degrees=False).astype(np.float32)
        return np.concatenate([cartesian[:, :3], euler, gripper], axis=1).astype(np.float32)

    @staticmethod
    def _validate_source_quaternions(quaternions: np.ndarray, parquet_path: str) -> np.ndarray:
        quaternions = np.asarray(quaternions, dtype=np.float32)
        norms = np.linalg.norm(quaternions, axis=1)
        invalid = (
            ~np.isfinite(quaternions).all(axis=1)
            | ~np.isfinite(norms)
            | (norms <= 1e-8)
        )
        if np.any(invalid):
            first = int(np.flatnonzero(invalid)[0])
            raise ValueError(f"Invalid quaternion at row {first} in {parquet_path}")
        return (quaternions / norms[:, None]).astype(np.float32)

    @classmethod
    def _load_state_pose_quat_8d_full(cls, parquet_path: str) -> np.ndarray:
        orientation_format, cartesian, gripper = cls._load_pose_source(parquet_path)
        if orientation_format == "wxyz":
            quaternions = np.concatenate([cartesian[:, 4:7], cartesian[:, 3:4]], axis=1)
        else:
            quaternions = Rotation.from_euler(
                "xyz", cartesian[:, 3:6], degrees=False
            ).as_quat()
        quaternions = cls._validate_source_quaternions(quaternions, parquet_path)
        if orientation_format == "rpy":
            # Preserve continuity for legacy RPY files that contain one trajectory.
            quaternions = make_quaternions_continuous(quaternions)
        return np.concatenate(
            [cartesian[:, :3], quaternions, gripper], axis=1
        ).astype(np.float32)

    @classmethod
    def _load_state_full(cls, parquet_path: str, state_type: str) -> np.ndarray:
        if state_type == STATE_POSE_7D:
            return cls._load_state_pose_7d_full(parquet_path)
        if state_type == STATE_POSE_QUAT_8D:
            return cls._load_state_pose_quat_8d_full(parquet_path)
        raise ValueError(f"Unsupported state_type={state_type!r}")

    @staticmethod
    def _slice_and_pad_state(
        sample: dict[str, Any],
        full_state: np.ndarray,
        chunk_start: int,
        chunk_horizon: int,
    ) -> np.ndarray:
        state_ref = sample["state"]
        start = int(state_ref.get("start_frame", sample.get("start_frame", 0)))
        end = int(state_ref.get("end_frame", sample.get("end_frame", start)))
        pad_to = state_ref.get("pad_to_frames", sample.get("length"))
        pad_mode = state_ref.get("pad_mode", "repeat_last")
        state = full_state[start : end + 1]
        if pad_to is not None:
            pad_to = int(pad_to)
            if state.shape[0] > pad_to:
                state = state[:pad_to]
            elif state.shape[0] < pad_to:
                if state.shape[0] == 0:
                    raise ValueError("Cannot pad empty state slice.")
                if pad_mode not in (None, "repeat_last"):
                    raise ValueError(f"Unsupported state pad_mode={pad_mode!r}")
                pad = np.repeat(state[-1:, :], pad_to - state.shape[0], axis=0)
                state = np.concatenate([state, pad], axis=0)
        chunk_start = int(chunk_start)
        chunk_horizon = int(chunk_horizon)
        chunk = state[chunk_start : chunk_start + chunk_horizon]
        if chunk.shape[0] < chunk_horizon:
            if chunk.shape[0] == 0:
                raise ValueError("Cannot pad empty state chunk.")
            pad = np.repeat(chunk[-1:, :], chunk_horizon - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        if chunk.ndim == 2 and chunk.shape[1] == 8:
            chunk = chunk.copy()
            chunk[:, 3:7] = make_quaternions_continuous(chunk[:, 3:7])
        return chunk.astype(np.float32)

    def get_raw_item(self, index: int) -> dict[str, Any]:
        sample_idx, chunk_start = self.index[index]
        sample = self.samples[sample_idx]
        videos = sample["video"]
        source_views = self.source_views
        if source_views is None:
            source_views = tuple(int(v) for v in sample.get("source_views", range(len(videos))))
        video_arrays = [
            self._read_video_keyframes(
                videos[view_idx],
                self.frame_indices,
                chunk_start,
                base_path=self.dataset_base_path,
            )
            for view_idx in source_views
        ]
        data = {}
        if self.include_action:
            parquet_path = self._resolve_path(
                sample["state"]["data"],
                self.dataset_base_path,
            )
            state = self._slice_and_pad_state(
                sample,
                self._load_state_full(parquet_path, self.state_type),
                chunk_start=chunk_start,
                chunk_horizon=self.chunk_horizon,
            )
            data[self.action_key] = state
        for i, video in enumerate(video_arrays):
            data[f"video.source_{i}"] = video
        prompt = sample.get("prompt") or sample.get("task") or "Perform the task."
        data["annotation.human.action.task_description"] = [prompt] * len(self.frame_indices)
        return data

    def get_raw_sample_chunks(
        self,
        sample_idx: int,
        chunk_starts: tuple[int, ...] | list[int] | None = None,
        video_backend: str = "auto",
    ) -> dict[str, Any]:
        """Return a batched raw item containing multiple chunks from one clip.

        This keeps video/state I/O at clip granularity for cache building while
        still feeding the same transform stack used by __getitem__.
        """

        sample = self.samples[int(sample_idx)]
        if chunk_starts is None:
            chunk_starts = make_chunk_starts(
                self.clip_length,
                self.chunk_horizon,
                self.chunk_stride,
            )
        chunk_starts = tuple(int(start) for start in chunk_starts)
        videos = sample["video"]
        source_views = self.source_views
        if source_views is None:
            source_views = tuple(int(v) for v in sample.get("source_views", range(len(videos))))

        data = {}
        for i, view_idx in enumerate(source_views):
            video_ref = videos[int(view_idx)]
            frame_ids_by_chunk = [
                self._resolve_frame_ids(video_ref, self.frame_indices, chunk_start)
                for chunk_start in chunk_starts
            ]
            requested_frame_ids = [
                frame_id for frame_ids in frame_ids_by_chunk for frame_id in frame_ids
            ]
            frame_map = self._read_video_frame_map(
                self._resolve_path(video_ref["data"], self.dataset_base_path),
                requested_frame_ids,
                backend=video_backend,
            )
            data[f"video.source_{i}"] = np.stack(
                [
                    np.stack([frame_map[frame_id] for frame_id in frame_ids], axis=0)
                    for frame_ids in frame_ids_by_chunk
                ],
                axis=0,
            )

        if self.include_action:
            parquet_path = self._resolve_path(
                sample["state"]["data"],
                self.dataset_base_path,
            )
            full_state = self._load_state_full(parquet_path, self.state_type)
            data[self.action_key] = np.stack(
                [
                    self._slice_and_pad_state(
                        sample,
                        full_state,
                        chunk_start=chunk_start,
                        chunk_horizon=self.chunk_horizon,
                    )
                    for chunk_start in chunk_starts
                ],
                axis=0,
            )

        return data

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.transforms(self.get_raw_item(index))
