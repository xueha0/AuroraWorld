"""DROID loader for predicted-state anchor rendering without target leakage."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from lagernvs.anchor_bank import AnchorRequest
from auroraworld.contracts.anchors import resolve_manifest_path
from lagernvs.data.sources.droid_crossview_clip_start_dataset import (
    DroidCrossviewClipStartDataset,
    state_pose_to_condition,
    state_pose_to_matrix,
)


class DroidAnchorRenderDataset(DroidCrossviewClipStartDataset):
    """Prepare exo inputs and a virtual wrist target for requested clip slots.

    Unlike the training/evaluation dataset, this class never indexes or decodes
    the target-view video and never reads target-camera columns from parquet.
    """

    def __init__(
        self,
        *,
        rows: Sequence[Mapping[str, object]],
        requests: Sequence[AnchorRequest],
        manifest_path: Path,
        im_size_hw: tuple[int, int],
        pred_state: Mapping[str, object],
        path_remap: Mapping[str, str] | None = None,
        frame_cache: Mapping[str, object] | None = None,
        data_root: Path | None = None,
    ) -> None:
        self._anchor_rows = [dict(row) for row in rows]
        self._anchor_requests = list(requests)
        self.anchor_manifest_path = Path(manifest_path).resolve()
        self.anchor_data_root = None if data_root is None else Path(data_root).resolve()
        super().__init__(
            view_selector=None,
            split="test",
            im_size_hw=tuple(int(value) for value in im_size_hw),
            video_length=0,
            num_cond_views=2,
            zero_out_cam_cond_p=0.0,
            video_path_type="linear_interp",
            train_manifest_path=str(self.anchor_manifest_path),
            val_manifest_path=str(self.anchor_manifest_path),
            path_remap=path_remap,
            frame_cache=frame_cache,
            return_ray_meta=True,
            # Filtering inspects every camera, including wrist.  Canonical render
            # manifests have already been validated before this loader is built.
            filter_invalid_intrinsics=False,
            pred_state=dict(pred_state),
        )

    def _initialize_sequences(self) -> None:
        self.entries = self._anchor_rows
        self.sequences = []
        self.entry_by_sequence = {}
        self.request_by_sequence = {}
        for request_index, request in enumerate(self._anchor_requests):
            if request.row_index < 0 or request.row_index >= len(self.entries):
                raise IndexError(
                    f"Anchor request row_index out of range: {request.row_index}"
                )
            entry = self.entries[request.row_index]
            pred_ref = entry.get("pred_state")
            if not isinstance(pred_ref, dict) or not pred_ref.get("data"):
                raise ValueError(f"{request.clip_id} is missing pred_state.data")
            sequence = f"anchor_{request_index:08d}"
            self.sequences.append(sequence)
            self.entry_by_sequence[sequence] = entry
            self.request_by_sequence[sequence] = request

    def _remap_path(self, path):
        """Resolve original DROID video/state references.

        Canonical predicted-state references are handled separately in
        ``_load_request_state`` because they are relative to the enriched
        manifest even when original dataset paths use ``--data-root``.
        """
        remapped = super()._remap_path(str(path))
        if self.anchor_data_root is not None:
            resolved = resolve_manifest_path(remapped, root=self.anchor_data_root)
        else:
            resolved = resolve_manifest_path(
                remapped, manifest_path=self.anchor_manifest_path
            )
        return str(resolved)

    def get_image_paths_and_frame_indices_for_seq(
        self,
        seq_name,
        num_views,
        num_cond_views,
    ):
        if num_cond_views != 2:
            raise ValueError(
                f"DROID anchor rendering requires two exo views, got {num_cond_views}"
            )
        if num_views is not None and num_views != 3:
            raise ValueError(
                f"DROID anchor rendering requires three model views, got {num_views}"
            )

        entry = self._get_entry(seq_name)
        request = self.request_by_sequence[seq_name]
        source_views = [int(value) for value in entry["source_views"]]
        if len(source_views) != 2:
            raise ValueError(
                f"{request.clip_id} must declare exactly two source_views, got {source_views}"
            )
        target_view = int(entry["target_view"])
        if target_view in source_views:
            raise ValueError(
                f"{request.clip_id} target_view also appears in source_views"
            )

        # Populate source specs only.  The target sentinel has no data path, so a
        # future loader regression cannot accidentally decode wrist RGB.
        max_view = max(source_views + [target_view])
        image_specs: list[dict | None] = [None] * (max_view + 1)
        for view_index in source_views:
            source_spec = deepcopy(entry["video"][view_index])
            source_spec["start_frame"] = min(
                int(source_spec["start_frame"]) + request.source_frame,
                int(source_spec["end_frame"]),
            )
            source_spec["end_frame"] = source_spec["start_frame"]
            image_specs[view_index] = source_spec
        image_specs[target_view] = {"virtual_target": True}
        frame_indices = source_views + [target_view]
        selected_timesteps = torch.zeros(3, dtype=torch.float32)
        return image_specs, frame_indices, selected_timesteps

    def load_images_and_dims(self, image_paths, frame_indices):
        source_indices = frame_indices[: self.num_cond_views]
        if self.frame_cache_enabled:
            cached_paths = [
                self.get_frame_cache_path(image_paths[index])
                for index in source_indices
            ]
            if all(Path(path).is_file() for path in cached_paths):
                source_images = [self._load_cached_image(path) for path in cached_paths]
                target = torch.zeros_like(source_images[0])
                return source_images + [target], self.FULL_RES_HW, True
            if self.frame_cache_require_cache:
                missing = [path for path in cached_paths if not Path(path).is_file()]
                raise FileNotFoundError(
                    "Missing source frame cache while frame_cache.require_cache=true: "
                    f"{missing[0]}"
                )

        source_images = []
        for view_index in source_indices:
            view_spec = image_paths[view_index]
            frame_rgb = self._decode_frame(
                self._remap_path(view_spec["data"]), int(view_spec["start_frame"])
            )
            image = torch.from_numpy(frame_rgb.copy()).permute(2, 0, 1).float() / 255.0
            source_images.append(image)
        original_hw = tuple(int(value) for value in source_images[0].shape[-2:])
        if any(tuple(image.shape[-2:]) != original_hw for image in source_images):
            raise ValueError(
                "DROID exo source views have inconsistent image dimensions"
            )
        return source_images + [torch.zeros_like(source_images[0])], original_hw, False

    def load_cameras(self, seq_name, frame_indices, im_hw_orig, tgt_hw):
        entry = self._get_entry(seq_name)
        request = self.request_by_sequence[seq_name]
        state_spec = entry["state"]
        state_row = min(
            int(state_spec["start_frame"]) + request.source_frame,
            int(state_spec["end_frame"]),
        )
        state_path = self._remap_path(state_spec["data"])

        source_indices = frame_indices[: self.num_cond_views]
        source_names = [self.VIEW_NAMES[index] for index in source_indices]
        columns = [
            column
            for view_name in source_names
            for column in (
                f"{view_name}_camera_intrinsics",
                f"{view_name}_camera_to_robot_extrinsics",
            )
        ]
        camera_row = self._read_parquet_row(state_path, state_row, columns)

        intrinsics = []
        c2w_poses = []
        for view_name in source_names:
            intrinsics_one, c2w_one = self._load_intrinsics_and_pose(
                camera_row, view_name, im_hw_orig, tgt_hw
            )
            intrinsics.append(intrinsics_one)
            c2w_poses.append(c2w_one)

        # Coarse virtual values are replaced in prepare_camera_data.  No target
        # camera column is read here.
        intrinsics.append(self._adjust_virtual_intrinsics(tgt_hw))
        c2w_poses.append(np.eye(4, dtype=np.float32))
        return (
            torch.tensor(np.asarray(intrinsics), dtype=torch.float32),
            torch.tensor(np.asarray(c2w_poses), dtype=torch.float32),
        )

    def _load_request_state(self, seq_name):
        entry = self._get_entry(seq_name)
        request = self.request_by_sequence[seq_name]
        return self._load_pred_state(entry, frame_index=request.source_frame)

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
        if len(frame_indices) - num_cond_views != 1:
            raise ValueError(
                "DROID anchor rendering requires exactly one virtual target"
            )
        state_raw, state_normalized = self._load_request_state(seq_name)
        coarse_target_c2w = (
            state_pose_to_matrix(
                state_raw,
                state_type=self.pred_state_type,
                quaternion_order=self.pred_state_quaternion_order,
            )
            @ self.hand_eye_matrix
        )

        c2w_poses = c2w_poses.clone()
        intrinsics_fxfycxcy_px = intrinsics_fxfycxcy_px.clone()
        c2w_poses[num_cond_views] = torch.from_numpy(coarse_target_c2w)
        intrinsics_fxfycxcy_px[num_cond_views] = torch.tensor(
            self._adjust_virtual_intrinsics(tgt_hw), dtype=torch.float32
        )
        camera_context = {
            "state_condition": torch.from_numpy(
                state_pose_to_condition(
                    state_raw,
                    state_normalized,
                    state_type=self.pred_state_type,
                    quaternion_order=self.pred_state_quaternion_order,
                )
            )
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
        if ray_meta is None:
            raise RuntimeError("DROID anchor rendering requires ray metadata")
        ray_meta["state_condition"] = camera_context["state_condition"].float()
        return ray_meta, None

    def get_image_ids(self, seq_name, image_paths, frame_indices):
        request = self.request_by_sequence[seq_name]
        return [
            f"{request.clip_id}:source:{index}" for index in range(self.num_cond_views)
        ] + [f"{request.clip_id}:anchor:{request.frame_index}"]
