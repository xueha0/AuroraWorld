# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from auroraworld.contracts.anchors import (
    SCHEMA_VERSION as CANONICAL_SCHEMA_VERSION,
    resolve_manifest_path,
    validate_clip_row,
)
from lagernvs.data import camera_utils, normalization
from lagernvs.data.sources.base_dataset import BaseDataset
from PIL import Image
from lagernvs.vggt.utils.rotation import quat_to_mat


DEFAULT_TRAIN_MANIFEST_PATH = "/path/to/droid_train_manifest.jsonl"
DEFAULT_VAL_MANIFEST_PATH = "/path/to/droid_val_manifest.jsonl"
DROID_FULL_RES_HW = (720, 1280)
STATE_POSE_7D = "state_pose_7d"
STATE_POSE_QUAT_8D = "state_pose_quat_8d"
STATE_DIMS = {
    STATE_POSE_7D: 7,
    STATE_POSE_QUAT_8D: 8,
}
QUATERNION_ORDER_XYZW = "xyzw"
QUATERNION_NORM_EPS = 1e-8
PRED_STATE_FIELD_7D = "pred_state"
PRED_STATE_FIELD_QUAT8 = "pred_state_quat8"
PRED_STATE_FORMATS = {
    STATE_POSE_7D: "xyz_rpy_gripper",
    STATE_POSE_QUAT_8D: "xyz_quaternion_xyzw_gripper",
}
LEGACY_PRED_STATE_REFERENCE_KEYS = {
    "calibration_inlier",
    "sample_index",
    "frame_index",
    "state_type",
    "quaternion_order",
}


def validate_canonical_pred_state_entries(
    entries,
    manifest_path,
    *,
    state_type,
    manifest_field,
):
    """Validate identity and state metadata without joining rows to side data."""

    if state_type not in STATE_DIMS:
        raise ValueError(f"Unsupported pred_state state_type={state_type!r}")
    expected_field = (
        PRED_STATE_FIELD_7D if state_type == STATE_POSE_7D else PRED_STATE_FIELD_QUAT8
    )
    if manifest_field != expected_field:
        raise ValueError(
            f"{state_type} must use canonical manifest field {expected_field!r}, "
            f"got {manifest_field!r}"
        )

    validated = []
    seen_clip_ids = set()
    for entry_index, input_entry in enumerate(entries):
        entry = dict(input_entry)
        context = f"line {entry_index + 1} in {manifest_path}"
        if entry.get("schema_version") != CANONICAL_SCHEMA_VERSION:
            raise ValueError(
                f"{context} must declare schema_version="
                f"{CANONICAL_SCHEMA_VERSION!r}"
            )
        try:
            validate_clip_row(entry)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid canonical DROID row at {context}: {exc}"
            ) from exc

        clip_id = str(entry["clip_id"])
        if clip_id in seen_clip_ids:
            raise ValueError(f"Duplicate clip_id {clip_id!r} at {context}")
        seen_clip_ids.add(clip_id)

        pred_ref = entry.get(manifest_field)
        if not isinstance(pred_ref, dict) or not pred_ref.get("data"):
            raise ValueError(f"{context} is missing {manifest_field}.data")
        expected_format = PRED_STATE_FORMATS[state_type]
        if pred_ref.get("format") != expected_format:
            raise ValueError(
                f"{context} {manifest_field}.format must be {expected_format!r}"
            )
        if pred_ref.get("normalized") is not True:
            raise ValueError(f"{context} {manifest_field}.normalized must be true")
        legacy_keys = sorted(LEGACY_PRED_STATE_REFERENCE_KEYS.intersection(pred_ref))
        if legacy_keys:
            raise ValueError(
                f"{context} {manifest_field} contains obsolete row-join metadata: "
                f"{legacy_keys}"
            )
        validated.append(entry)
    return validated


def unnormalize_state_pose(state, p01, p99):
    state = np.asarray(state, dtype=np.float32)
    p01 = np.asarray(p01, dtype=np.float32)
    p99 = np.asarray(p99, dtype=np.float32)
    return ((state + 1.0) * 0.5 * (p99 - p01) + p01).astype(np.float32)


def normalize_state_pose(state, p01, p99):
    state = np.asarray(state, dtype=np.float32)
    p01 = np.asarray(p01, dtype=np.float32)
    p99 = np.asarray(p99, dtype=np.float32)
    denom = p99 - p01
    normalized = np.zeros_like(state)
    valid = np.abs(denom) > 1e-8
    normalized[..., valid] = 2.0 * (state[..., valid] - p01[valid]) / denom[valid] - 1.0
    normalized[..., ~valid] = state[..., ~valid]
    return np.clip(normalized, -1.0, 1.0).astype(np.float32)


def unnormalize_state_pose_7d(state, p01, p99):
    return unnormalize_state_pose(state, p01, p99)


def normalize_state_pose_7d(state, p01, p99):
    return normalize_state_pose(state, p01, p99)


def euler_xyz_to_matrix(euler_xyz):
    """Convert SciPy-compatible extrinsic xyz Euler angles to a matrix."""
    roll, pitch, yaw = [float(value) for value in euler_xyz]
    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


def state_pose_rpy_to_matrix(state_pose_7d):
    state = np.asarray(state_pose_7d, dtype=np.float32)
    if state.shape != (7,):
        raise ValueError(f"Expected state_pose_7d shape (7,), got {state.shape}")
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = euler_xyz_to_matrix(state[3:6])
    pose[:3, 3] = state[:3]
    return pose


def normalize_quaternion_xyzw(quaternion, eps=QUATERNION_NORM_EPS):
    quaternion = np.asarray(quaternion, dtype=np.float32)
    if quaternion.shape != (4,):
        raise ValueError(f"Expected xyzw quaternion shape (4,), got {quaternion.shape}")
    if not np.all(np.isfinite(quaternion)):
        raise ValueError("Quaternion contains NaN or infinity")
    norm = float(np.linalg.norm(quaternion.astype(np.float64)))
    if norm <= eps:
        raise ValueError(
            f"Quaternion norm {norm:.3e} is too small; expected norm > {eps:.1e}"
        )
    return (quaternion / norm).astype(np.float32)


def state_pose_quat_to_matrix(
    state_pose_quat_8d,
    quaternion_order=QUATERNION_ORDER_XYZW,
):
    state = np.asarray(state_pose_quat_8d, dtype=np.float32)
    if state.shape != (8,):
        raise ValueError(f"Expected state_pose_quat_8d shape (8,), got {state.shape}")
    if quaternion_order != QUATERNION_ORDER_XYZW:
        raise ValueError(
            f"Unsupported quaternion_order={quaternion_order!r}; only 'xyzw' is supported"
        )
    if not np.all(np.isfinite(state)):
        raise ValueError("state_pose_quat_8d contains NaN or infinity")
    quaternion = normalize_quaternion_xyzw(state[3:7])
    rotation = quat_to_mat(torch.from_numpy(quaternion).unsqueeze(0)).squeeze(0)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rotation.numpy()
    pose[:3, 3] = state[:3]
    return pose


def state_pose_to_matrix(
    state_pose,
    state_type=STATE_POSE_7D,
    quaternion_order=None,
):
    if state_type == STATE_POSE_7D:
        return state_pose_rpy_to_matrix(state_pose)
    if state_type == STATE_POSE_QUAT_8D:
        return state_pose_quat_to_matrix(state_pose, quaternion_order)
    raise ValueError(f"Unsupported pred_state state_type={state_type!r}")


def state_pose_to_condition(
    state_raw,
    state_normalized,
    state_type=STATE_POSE_7D,
    quaternion_order=None,
):
    expected_dim = STATE_DIMS.get(state_type)
    if expected_dim is None:
        raise ValueError(f"Unsupported pred_state state_type={state_type!r}")
    state_raw = np.asarray(state_raw, dtype=np.float32)
    state_normalized = np.asarray(state_normalized, dtype=np.float32)
    if state_raw.shape != (expected_dim,) or state_normalized.shape != (expected_dim,):
        raise ValueError(
            f"Expected {state_type} raw/normalized shapes {(expected_dim,)}, got "
            f"{state_raw.shape} and {state_normalized.shape}"
        )
    rotation = state_pose_to_matrix(
        state_raw,
        state_type=state_type,
        quaternion_order=quaternion_order,
    )[:3, :3]
    rotation_6d = rotation[:, :2].T.reshape(-1)
    return np.concatenate(
        [state_normalized[:3], rotation_6d, state_normalized[-1:]], axis=0
    ).astype(np.float32)


def build_droid_frame_cache_relpath(video_path, frame_idx, image_ext):
    video_path_no_ext = os.path.splitext(video_path)[0]
    if "/videos/" in video_path_no_ext:
        rel_video_path = video_path_no_ext.split("/videos/", 1)[1]
    else:
        rel_video_path = video_path_no_ext.lstrip(os.sep)
    return os.path.join(rel_video_path, f"frame_{int(frame_idx):06d}.{image_ext}")


class DroidCrossviewClipStartDataset(BaseDataset):
    VIEW_NAMES = (
        "left_external",
        "right_external",
        "wrist",
    )
    FULL_RES_HW = DROID_FULL_RES_HW

    def __init__(
        self,
        view_selector,
        im_size_hw,
        split="train",
        video_length=0,
        num_cond_views=2,
        zero_out_cam_cond_p=0.0,
        video_path_type="linear_interp",
        train_manifest_path=None,
        val_manifest_path=None,
        path_remap=None,
        frame_cache=None,
        max_open_video_captures=16,
        return_ray_meta=False,
        filter_invalid_intrinsics=True,
        pred_state=None,
    ):
        self.train_manifest_path = train_manifest_path or DEFAULT_TRAIN_MANIFEST_PATH
        self.val_manifest_path = val_manifest_path or DEFAULT_VAL_MANIFEST_PATH
        self.max_open_video_captures = max(1, int(max_open_video_captures))
        self.frame_cache_enabled = False
        self.frame_cache_root = None
        self.frame_cache_require_cache = False
        self.frame_cache_image_ext = "jpg"
        self.filter_invalid_intrinsics = bool(filter_invalid_intrinsics)
        self.pred_state_cfg = dict(pred_state or {})
        self.pred_state_enabled = bool(self.pred_state_cfg.get("enabled", False))
        self.pred_state_type = self.pred_state_cfg.get("state_type", STATE_POSE_7D)
        default_manifest_field = (
            PRED_STATE_FIELD_7D
            if self.pred_state_type == STATE_POSE_7D
            else PRED_STATE_FIELD_QUAT8
        )
        self.pred_state_manifest_field = self.pred_state_cfg.get(
            "manifest_field", default_manifest_field
        )
        self.pred_state_quaternion_order = self.pred_state_cfg.get("quaternion_order")
        self.pred_state_frame_index = int(self.pred_state_cfg.get("frame_index", 0))
        self.filter_calibration_outliers = bool(
            self.pred_state_cfg.get("filter_calibration_outliers", False)
        )
        self.state_p01 = None
        self.state_p99 = None
        self.hand_eye_matrix = None
        self.virtual_intrinsics_raw = None
        self.virtual_intrinsics_image_hw = self.FULL_RES_HW
        self.calibration_outlier_episodes = set()
        if self.pred_state_enabled:
            if video_length > 0:
                raise ValueError(
                    "pred_state mode currently supports clip-start images only"
                )
            self._initialize_pred_state_config()
            return_ray_meta = True
        if frame_cache is not None:
            self.frame_cache_enabled = bool(frame_cache.get("enabled", False))
            self.frame_cache_root = frame_cache.get("cache_root", None)
            self.frame_cache_require_cache = bool(
                frame_cache.get("require_cache", False)
            )
            self.frame_cache_image_ext = frame_cache.get("image_ext", "jpg")
        if self.frame_cache_enabled and self.frame_cache_root is None:
            raise ValueError("frame_cache.enabled=true requires frame_cache.cache_root")
        self.path_remap_src_prefix = None
        self.path_remap_dst_prefix = None
        if path_remap is not None:
            self.path_remap_src_prefix = path_remap.get("src_prefix", None)
            self.path_remap_dst_prefix = path_remap.get("dst_prefix", None)

        self.entries = []
        self.entry_by_sequence = {}
        self._video_capture_cache = OrderedDict()
        self._parquet_cache = {}

        super().__init__(
            view_selector=view_selector,
            root_path=os.path.dirname(self.train_manifest_path),
            split=split,
            im_size_hw=im_size_hw,
            num_cond_views=num_cond_views,
            video_length=video_length,
            zero_out_cam_cond_p=zero_out_cam_cond_p,
            video_path_type=video_path_type,
            return_ray_meta=return_ray_meta,
        )

    def _initialize_pred_state_config(self):
        state_stats_path = self.pred_state_cfg.get("state_stats_path")
        calibration_path = self.pred_state_cfg.get("calibration_path")
        if not state_stats_path or not calibration_path:
            raise ValueError(
                "pred_state.enabled=true requires state_stats_path and calibration_path"
            )

        if self.pred_state_type not in STATE_DIMS:
            raise ValueError(
                f"Unsupported pred_state state_type={self.pred_state_type!r}; "
                f"expected one of {tuple(STATE_DIMS)}"
            )
        expected_manifest_field = (
            PRED_STATE_FIELD_7D
            if self.pred_state_type == STATE_POSE_7D
            else PRED_STATE_FIELD_QUAT8
        )
        if self.pred_state_manifest_field != expected_manifest_field:
            raise ValueError(
                f"{self.pred_state_type} requires pred_state.manifest_field="
                f"{expected_manifest_field!r}, got {self.pred_state_manifest_field!r}"
            )
        if self.pred_state_type == STATE_POSE_QUAT_8D:
            if self.pred_state_quaternion_order != QUATERNION_ORDER_XYZW:
                raise ValueError(
                    "state_pose_quat_8d requires quaternion_order='xyzw'; "
                    f"got {self.pred_state_quaternion_order!r}"
                )

        with open(state_stats_path, "r") as f:
            stats_payload = json.load(f)
        if self.pred_state_type not in stats_payload:
            raise ValueError(
                f"Missing {self.pred_state_type!r} statistics in {state_stats_path}"
            )
        stats = stats_payload[self.pred_state_type]
        if self.pred_state_type == STATE_POSE_QUAT_8D:
            stats_quaternion_order = stats.get("quaternion_order")
            if stats_quaternion_order != self.pred_state_quaternion_order:
                raise ValueError(
                    f"Quaternion order mismatch in {state_stats_path}: config uses "
                    f"{self.pred_state_quaternion_order!r}, statistics declare "
                    f"{stats_quaternion_order!r}"
                )
        self.state_p01 = np.asarray(
            stats.get("q01", stats.get("p01")), dtype=np.float32
        )
        self.state_p99 = np.asarray(
            stats.get("q99", stats.get("p99")), dtype=np.float32
        )
        state_dim = STATE_DIMS[self.pred_state_type]
        if self.state_p01.shape != (state_dim,) or self.state_p99.shape != (state_dim,):
            raise ValueError(
                f"{self.pred_state_type} p01/p99 must both have shape "
                f"({state_dim},)"
            )
        if not np.all(np.isfinite(self.state_p01)) or not np.all(
            np.isfinite(self.state_p99)
        ):
            raise ValueError(f"{self.pred_state_type} p01/p99 must be finite")

        with open(calibration_path, "r") as f:
            calibration = json.load(f)
        self.hand_eye_matrix = np.asarray(
            calibration["hand_eye"]["matrix_ee_to_camera"], dtype=np.float32
        )
        if self.hand_eye_matrix.shape != (4, 4):
            raise ValueError("hand_eye.matrix_ee_to_camera must have shape (4, 4)")
        virtual_camera = calibration["virtual_camera"]
        self.virtual_intrinsics_raw = np.asarray(
            virtual_camera["intrinsics_fxfycxcy_raw"], dtype=np.float32
        )
        if self.virtual_intrinsics_raw.shape != (4,):
            raise ValueError(
                "virtual_camera.intrinsics_fxfycxcy_raw must have shape (4,)"
            )
        self.virtual_intrinsics_image_hw = tuple(
            int(value) for value in virtual_camera.get("image_hw", self.FULL_RES_HW)
        )
        self.calibration_outlier_episodes = {
            int(episode_index)
            for episode_index in calibration.get("outlier_episode_indices", [])
        }

    def __del__(self):
        self._clear_video_capture_cache()

    def _clear_video_capture_cache(self):
        video_capture_cache = getattr(self, "_video_capture_cache", None)
        if video_capture_cache is None:
            return
        for capture in video_capture_cache.values():
            try:
                capture.release()
            except Exception:
                continue
        video_capture_cache.clear()

    def _evict_oldest_video_capture(self):
        if len(self._video_capture_cache) == 0:
            return

        _video_path, capture = self._video_capture_cache.popitem(last=False)
        try:
            capture.release()
        except Exception:
            pass

    def _initialize_sequences(self):
        manifest_path = self._get_manifest_path()
        loaded_entries = []
        with open(manifest_path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    loaded_entries.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {manifest_path}:{line_number}: {exc}"
                    ) from exc

        if self.pred_state_enabled:
            loaded_entries = self._filter_and_validate_pred_state_entries(
                loaded_entries, manifest_path
            )

        if self.filter_invalid_intrinsics:
            self.entries = self._filter_entries_with_invalid_episode_intrinsics(
                loaded_entries, manifest_path
            )
        else:
            self.entries = loaded_entries
            print(
                "Skipping invalid start-frame intrinsics filter for " f"{manifest_path}"
            )
        # Re-open parquet readers lazily inside dataloader workers after fork.
        self._parquet_cache.clear()

        self.sequences = []
        self.entry_by_sequence = {}
        for entry_idx, entry in enumerate(self.entries):
            if self.pred_state_enabled:
                seq_name = str(entry["clip_id"])
            else:
                seq_name = (
                    f"episode_{entry['episode_index']:06d}_clip_"
                    f"{entry['start_frame']:06d}_{entry_idx:06d}"
                )
            self.sequences.append(seq_name)
            self.entry_by_sequence[seq_name] = entry

        print(
            f"Loaded {len(self.sequences)} DROID cross-view clips from {manifest_path}"
        )

    def _entry_is_calibration_inlier(self, entry):
        episode_index = int(entry["episode_index"])
        if episode_index in getattr(self, "calibration_outlier_episodes", set()):
            return False
        # Calibration is estimated on train episodes. Unknown validation/test
        # episodes are not evidence of a calibration outlier.
        return True

    def _filter_and_validate_pred_state_entries(self, entries, manifest_path):
        validated = validate_canonical_pred_state_entries(
            entries,
            manifest_path,
            state_type=self.pred_state_type,
            manifest_field=self.pred_state_manifest_field,
        )
        if self.filter_calibration_outliers:
            before_filter = len(validated)
            validated = [
                entry for entry in validated if self._entry_is_calibration_inlier(entry)
            ]
            print(
                f"Filtered {before_filter - len(validated)} calibration outlier clips "
                f"from {manifest_path}"
            )
        return validated

    def _intrinsics_are_valid(self, intrinsics):
        intrinsics = np.asarray(intrinsics, dtype=np.float32)
        if intrinsics.shape != (4,):
            return False
        if not np.all(np.isfinite(intrinsics)):
            return False
        fx_raw, _cx_raw, fy_raw, _cy_raw = intrinsics.tolist()
        return fx_raw > 0.0 and fy_raw > 0.0

    def _get_invalid_episode_indices(self, entries):
        invalid_episode_indices = set()
        checked_episode_indices = set()
        columns = [f"{view_name}_camera_intrinsics" for view_name in self.VIEW_NAMES]

        for entry in entries:
            episode_index = entry["episode_index"]
            if episode_index in checked_episode_indices:
                continue
            checked_episode_indices.add(episode_index)

            state_spec = entry["state"]
            state_path = self._remap_path(state_spec["data"])
            state_row_idx = int(state_spec["start_frame"])

            try:
                camera_row = self._read_parquet_row(state_path, state_row_idx, columns)
            except Exception as exc:
                print(
                    f"Marking episode {episode_index} invalid because reading "
                    f"{state_path} row {state_row_idx} failed: {exc}"
                )
                invalid_episode_indices.add(episode_index)
                continue

            has_invalid_intrinsics = False
            for view_name in self.VIEW_NAMES:
                if not self._intrinsics_are_valid(
                    camera_row[f"{view_name}_camera_intrinsics"]
                ):
                    has_invalid_intrinsics = True
                    break

            if has_invalid_intrinsics:
                invalid_episode_indices.add(episode_index)

        return invalid_episode_indices

    def _filter_entries_with_invalid_episode_intrinsics(self, entries, manifest_path):
        invalid_episode_indices = self._get_invalid_episode_indices(entries)
        if len(invalid_episode_indices) == 0:
            return entries

        filtered_entries = [
            entry
            for entry in entries
            if entry["episode_index"] not in invalid_episode_indices
        ]
        print(
            "Filtered "
            f"{len(entries) - len(filtered_entries)} clips from "
            f"{len(invalid_episode_indices)} episodes with invalid start-frame "
            f"intrinsics in {manifest_path}: {sorted(invalid_episode_indices)}"
        )
        return filtered_entries

    def _get_manifest_path(self):
        if self.split == "train":
            return self.train_manifest_path
        return self.val_manifest_path

    def _get_entry(self, seq_name):
        return self.entry_by_sequence[seq_name]

    def _remap_path(self, path):
        if (
            self.path_remap_src_prefix is None
            or self.path_remap_dst_prefix is None
            or not path.startswith(self.path_remap_src_prefix)
        ):
            return path

        return self.path_remap_dst_prefix + path[len(self.path_remap_src_prefix) :]

    def _get_selected_view_indices(self, entry, num_views, num_cond_views):
        fixed_view_indices = list(entry["source_views"]) + [entry["target_view"]]
        if num_views is not None and num_views != len(fixed_view_indices):
            raise ValueError(
                f"DROID clip cross-view expects {len(fixed_view_indices)} total views, got {num_views}"
            )
        if num_cond_views != len(entry["source_views"]):
            raise ValueError(
                f"DROID clip cross-view expects {len(entry['source_views'])} conditioning views, got {num_cond_views}"
            )
        return fixed_view_indices

    def get_image_paths_and_frame_indices_for_seq(
        self,
        seq_name,
        num_views,
        num_cond_views,
    ):
        entry = self._get_entry(seq_name)
        frame_indices = self._get_selected_view_indices(
            entry, num_views, num_cond_views
        )
        selected_timesteps = torch.zeros(len(frame_indices), dtype=torch.float32)
        return entry["video"], frame_indices, selected_timesteps

    def _get_video_capture(self, video_path):
        capture = self._video_capture_cache.get(video_path, None)
        if capture is not None and capture.isOpened():
            self._video_capture_cache.move_to_end(video_path)
            return capture
        if capture is not None:
            self._video_capture_cache.pop(video_path, None)

        while len(self._video_capture_cache) >= self.max_open_video_captures:
            self._evict_oldest_video_capture()

        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            # H264 decoder allocation can fail transiently when too many
            # stale decoders are open inside the worker. Clear and retry once.
            self._clear_video_capture_cache()
            capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise RuntimeError(
                f"Failed to open video file {video_path} "
                f"(cache_limit={self.max_open_video_captures})"
            )
        self._video_capture_cache[video_path] = capture
        return capture

    def _decode_frame(self, video_path, frame_idx):
        capture = self._get_video_capture(video_path)
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame_bgr = capture.read()
        if not success:
            # Retry after reopening in case the handle became stale.
            capture.release()
            self._video_capture_cache.pop(video_path, None)
            capture = self._get_video_capture(video_path)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            success, frame_bgr = capture.read()
        if not success:
            raise RuntimeError(f"Failed to decode frame {frame_idx} from {video_path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def get_frame_cache_path(self, view_spec):
        if self.frame_cache_root is None:
            raise ValueError("frame_cache_root is not configured for this dataset")

        video_path = self._remap_path(view_spec["data"])
        frame_idx = int(view_spec["start_frame"])
        relpath = build_droid_frame_cache_relpath(
            video_path,
            frame_idx,
            self.frame_cache_image_ext,
        )
        return os.path.join(self.frame_cache_root, relpath)

    def _load_cached_image(self, cached_path):
        with open(cached_path, "rb") as f:
            img = Image.open(f)
            img.load()
            img = img.convert("RGB")
            img_tensor = self.to_tensor(img)
        return img_tensor

    def load_images_and_dims(self, image_paths, frame_indices):
        if self.frame_cache_enabled:
            cached_paths = [
                self.get_frame_cache_path(image_paths[view_idx])
                for view_idx in frame_indices
            ]
            all_cached = all(
                os.path.exists(cached_path) for cached_path in cached_paths
            )
            if all_cached:
                images = [
                    self._load_cached_image(cached_path) for cached_path in cached_paths
                ]
                return images, self.FULL_RES_HW, True

            if self.frame_cache_require_cache:
                missing_paths = [
                    cached_path
                    for cached_path in cached_paths
                    if not os.path.exists(cached_path)
                ]
                raise FileNotFoundError(
                    "Missing cached frame(s) while frame_cache.require_cache=true. "
                    f"First missing cache path: {missing_paths[0]}"
                )

        images = []
        for view_idx in frame_indices:
            view_spec = image_paths[view_idx]
            frame_rgb = self._decode_frame(
                self._remap_path(view_spec["data"]),
                int(view_spec["start_frame"]),
            )
            img_tensor = torch.from_numpy(frame_rgb.copy()).permute(2, 0, 1).float()
            img_tensor /= 255.0
            images.append(img_tensor)

        orig_hw = (images[0].shape[1], images[0].shape[2])
        for image in images:
            assert (
                image.shape[1] == orig_hw[0] and image.shape[2] == orig_hw[1]
            ), f"shape {image.shape}"

        return images, orig_hw, False

    def _get_parquet_reader(self, parquet_path):
        cached = self._parquet_cache.get(parquet_path, None)
        if cached is not None:
            return cached

        parquet_file = pq.ParquetFile(parquet_path)
        row_group_offsets = [0]
        total_rows = 0
        for row_group_idx in range(parquet_file.num_row_groups):
            total_rows += parquet_file.metadata.row_group(row_group_idx).num_rows
            row_group_offsets.append(total_rows)
        cached = (parquet_file, np.asarray(row_group_offsets, dtype=np.int64))
        self._parquet_cache[parquet_path] = cached
        return cached

    def _read_parquet_row(self, parquet_path, row_idx, columns):
        parquet_file, row_group_offsets = self._get_parquet_reader(parquet_path)
        if row_idx < 0 or row_idx >= row_group_offsets[-1]:
            raise IndexError(
                f"Row index {row_idx} out of range for parquet file {parquet_path}"
            )

        row_group_idx = int(
            np.searchsorted(row_group_offsets, row_idx, side="right") - 1
        )
        row_idx_in_group = int(row_idx - row_group_offsets[row_group_idx])
        try:
            table = parquet_file.read_row_group(row_group_idx, columns=columns)
            row = {
                column_name: column[row_idx_in_group].as_py()
                for column_name, column in zip(table.column_names, table.columns)
            }
        except OSError as exc:
            if "Repetition level histogram size mismatch" not in str(exc):
                raise
            row = {}
            for column_name in columns:
                column_table = parquet_file.read_row_group(
                    row_group_idx, columns=[column_name]
                )
                row[column_name] = column_table[column_name][row_idx_in_group].as_py()
        return row

    def _pose_to_c2w(self, pose_xyz_qwxyz):
        x, y, z, qw, qx, qy, qz = pose_xyz_qwxyz.astype(np.float32)
        quat_xyzw = torch.tensor([qx, qy, qz, qw], dtype=torch.float32)
        rot = quat_to_mat(quat_xyzw.unsqueeze(0)).squeeze(0).numpy()

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rot
        c2w[:3, 3] = np.array([x, y, z], dtype=np.float32)
        return c2w

    def _load_intrinsics_and_pose(self, camera_row, view_name, im_hw_orig, tgt_hw):
        intrinsics_raw = np.asarray(
            camera_row[f"{view_name}_camera_intrinsics"], dtype=np.float32
        )
        fx_raw, cx_raw, fy_raw, cy_raw = intrinsics_raw.tolist()
        crop_hw_in_orig = camera_utils.get_full_res_crop_dims_constant_ar(
            im_hw_orig, tgt_hw
        )
        fx, fy, cx, cy = camera_utils.adjust_intrinsics_for_crop_and_resize(
            (fx_raw, fy_raw, cx_raw, cy_raw),
            im_hw_orig,
            crop_hw_in_orig,
            tgt_hw,
        )

        pose_raw = np.asarray(
            camera_row[f"{view_name}_camera_to_robot_extrinsics"], dtype=np.float32
        )
        c2w = self._pose_to_c2w(pose_raw)
        return [fx, fy, cx, cy], c2w

    def _adjust_virtual_intrinsics(self, tgt_hw):
        source_hw = self.virtual_intrinsics_image_hw
        crop_hw = camera_utils.get_full_res_crop_dims_constant_ar(source_hw, tgt_hw)
        return camera_utils.adjust_intrinsics_for_crop_and_resize(
            tuple(float(value) for value in self.virtual_intrinsics_raw),
            source_hw,
            crop_hw,
            tgt_hw,
        )

    def _resolve_pred_state_path(self, pred_ref):
        path = os.fspath(pred_ref["data"])
        if os.path.isabs(path):
            return str(Path(path).expanduser().resolve())
        manifest_path = self._get_manifest_path()
        return str(resolve_manifest_path(pred_ref, manifest_path=manifest_path))

    def _load_pred_state(self, entry, frame_index=None):
        manifest_field = getattr(self, "pred_state_manifest_field", PRED_STATE_FIELD_7D)
        pred_ref = entry[manifest_field]
        pred_path = self._resolve_pred_state_path(pred_ref)
        pred = np.load(pred_path, mmap_mode="r", allow_pickle=False)
        if frame_index is None:
            frame_index = self.pred_state_frame_index
        frame_index = int(frame_index)
        state_dim = STATE_DIMS[self.pred_state_type]
        if pred.ndim != 2 or pred.shape[1] != state_dim:
            raise ValueError(
                f"Expected {self.pred_state_type} shape [T,{state_dim}], got "
                f"{pred.shape}: {pred_path}"
            )
        if frame_index < 0 or frame_index >= pred.shape[0]:
            raise IndexError(
                f"pred_state frame_index {frame_index} out of range for {pred_path}"
            )
        state_stored = np.asarray(pred[frame_index], dtype=np.float32)
        if not np.all(np.isfinite(state_stored)):
            raise ValueError(f"Non-finite pred_state in {pred_path} at {frame_index}")
        if bool(pred_ref.get("normalized", True)):
            state_normalized = state_stored.copy()
            state_raw = unnormalize_state_pose(
                state_normalized, self.state_p01, self.state_p99
            )
        else:
            state_raw = state_stored.copy()
            state_normalized = normalize_state_pose(
                state_raw, self.state_p01, self.state_p99
            )
        if self.pred_state_type == STATE_POSE_QUAT_8D:
            state_raw[3:7] = normalize_quaternion_xyzw(state_raw[3:7])
            if bool(pred_ref.get("normalized", True)):
                state_normalized[3:7] = normalize_state_pose(
                    state_raw, self.state_p01, self.state_p99
                )[3:7]
            else:
                state_normalized = normalize_state_pose(
                    state_raw, self.state_p01, self.state_p99
                )
        return state_raw, state_normalized

    def prepare_camera_data(
        self,
        seq_name,
        frame_indices,
        intrinsics_fxfycxcy_px,
        c2w_poses,
        orig_hw,
        tgt_hw,
        num_cond_views,
    ):
        if not self.pred_state_enabled:
            return super().prepare_camera_data(
                seq_name,
                frame_indices,
                intrinsics_fxfycxcy_px,
                c2w_poses,
                orig_hw,
                tgt_hw,
                num_cond_views,
            )
        if len(frame_indices) - num_cond_views != 1:
            raise ValueError(
                "pred_state mode currently requires exactly one target view"
            )

        entry = self._get_entry(seq_name)
        state_raw, state_normalized = self._load_pred_state(entry)
        coarse_target_c2w = (
            state_pose_to_matrix(
                state_raw,
                state_type=self.pred_state_type,
                quaternion_order=self.pred_state_quaternion_order,
            )
            @ self.hand_eye_matrix
        )
        coarse_target_intrinsics = self._adjust_virtual_intrinsics(tgt_hw)

        gt_target_c2w = c2w_poses[num_cond_views:].clone()
        gt_target_intrinsics = intrinsics_fxfycxcy_px[num_cond_views:].clone()
        c2w_poses = c2w_poses.clone()
        intrinsics_fxfycxcy_px = intrinsics_fxfycxcy_px.clone()
        c2w_poses[num_cond_views] = torch.from_numpy(coarse_target_c2w)
        intrinsics_fxfycxcy_px[num_cond_views] = torch.tensor(
            coarse_target_intrinsics, dtype=torch.float32
        )
        camera_context = {
            "gt_target_c2w": gt_target_c2w,
            "gt_target_intrinsics": gt_target_intrinsics,
            "state_condition": torch.from_numpy(
                state_pose_to_condition(
                    state_raw,
                    state_normalized,
                    state_type=self.pred_state_type,
                    quaternion_order=self.pred_state_quaternion_order,
                )
            ),
            "calibration_inlier": self._entry_is_calibration_inlier(entry),
        }
        return intrinsics_fxfycxcy_px, c2w_poses, camera_context

    def build_additional_camera_data(
        self,
        seq_name,
        camera_context,
        ray_meta,
        world_to_reference,
        scene_scale,
        tgt_hw,
    ):
        if not self.pred_state_enabled:
            return super().build_additional_camera_data(
                seq_name,
                camera_context,
                ray_meta,
                world_to_reference,
                scene_scale,
                tgt_hw,
            )
        if ray_meta is None:
            raise RuntimeError("pred_state mode requires ray metadata")

        gt_target_c2w_norm = normalization.apply_extrinsics_normalization(
            camera_context["gt_target_c2w"],
            world_to_reference,
            scene_scale,
        )
        gt_target_intrinsics = camera_context["gt_target_intrinsics"]
        gt_target_K = camera_utils.get_K_matrices(gt_target_intrinsics)
        gt_target_rays = camera_utils.compute_plucker_rays(
            gt_target_c2w_norm, gt_target_K, tgt_hw
        )
        ray_meta["state_condition"] = camera_context["state_condition"].float()
        pose_supervision = {
            "gt_target_c2w_norm": gt_target_c2w_norm.float(),
            "gt_target_intrinsics_px_post_crop": gt_target_intrinsics.float(),
            "gt_target_rays": gt_target_rays.float(),
            "calibration_inlier": torch.tensor(
                camera_context["calibration_inlier"], dtype=torch.bool
            ),
        }
        return ray_meta, pose_supervision

    def load_cameras(self, seq_name, frame_indices, im_hw_orig, tgt_hw):
        entry = self._get_entry(seq_name)
        state_spec = entry["state"]
        state_row_idx = int(state_spec["start_frame"])
        state_path = self._remap_path(state_spec["data"])

        columns = []
        selected_view_names = [self.VIEW_NAMES[view_idx] for view_idx in frame_indices]
        for view_name in selected_view_names:
            columns.extend(
                [
                    f"{view_name}_camera_intrinsics",
                    f"{view_name}_camera_to_robot_extrinsics",
                ]
            )

        camera_row = self._read_parquet_row(state_path, state_row_idx, columns)

        intrinsics = []
        c2w_poses = []
        for view_name in selected_view_names:
            intri_fxfycxcy, c2w = self._load_intrinsics_and_pose(
                camera_row,
                view_name,
                im_hw_orig,
                tgt_hw,
            )
            intrinsics.append(intri_fxfycxcy)
            c2w_poses.append(c2w)

        return (
            torch.tensor(np.array(intrinsics, dtype=np.float32), dtype=torch.float32),
            torch.tensor(np.array(c2w_poses, dtype=np.float32), dtype=torch.float32),
        )

    def get_image_ids(self, seq_name, image_paths, frame_indices):
        entry = self._get_entry(seq_name)
        clip_prefix = (
            f"episode_{entry['episode_index']:06d}_clipstart_{entry['start_frame']:06d}"
        )
        image_ids = []
        for view_idx in frame_indices:
            frame_idx = int(image_paths[view_idx]["start_frame"])
            image_ids.append(
                f"{clip_prefix}_{self.VIEW_NAMES[view_idx]}_frame_{frame_idx:06d}"
            )
        return image_ids

    def get_view_ids(self, seq_name, image_paths, frame_indices):
        return torch.tensor(frame_indices, dtype=torch.long)
