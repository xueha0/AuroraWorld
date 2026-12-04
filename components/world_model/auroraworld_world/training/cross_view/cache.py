from pathlib import Path

import torch

from auroraworld.contracts.anchors import clip_cache_relative_path

from .anchors import BASE_CACHE_FORMAT_VERSION, resolve_anchor_row


class CrossViewCacheMixin:
    def get_cross_view_latent_grid(
        self,
        num_views: int,
        num_frames: int,
        height: int,
        width: int,
    ) -> tuple[int, int, int]:
        latent_length = ((int(num_frames) - 1) // 4) + 1
        latent_height = (int(height) * int(num_views)) // int(self.pipe.vae.upsampling_factor)
        latent_width = int(width) // int(self.pipe.vae.upsampling_factor)
        return latent_length, latent_height, latent_width

    def build_zero_legacy_image_branch_tensors(
        self,
        num_views: int,
        num_frames: int,
        height: int,
        width: int,
        batch_size: int = 1,
        latent_view_height: int | None = None,
        target_only: bool = False,
    ) -> dict:
        outputs = {}
        dit = getattr(self.pipe, "dit", None)
        if dit is None or not getattr(dit, "has_image_input", False):
            return outputs
        if latent_view_height is None:
            latent_length, latent_height, latent_width = self.get_cross_view_latent_grid(
                num_views=num_views,
                num_frames=num_frames,
                height=height,
                width=width,
            )
            if target_only:
                latent_height = latent_height // int(num_views)
        else:
            latent_length = ((int(num_frames) - 1) // 4) + 1
            latent_height = int(latent_view_height)
            latent_width = int(width) // int(self.pipe.vae.upsampling_factor)
        if getattr(dit, "require_vae_embedding", False):
            y_channels = 4 + int(getattr(self.pipe.vae, "z_dim", 16))
            outputs["y"] = torch.zeros(
                (batch_size, y_channels, latent_length, latent_height, latent_width),
                dtype=self.pipe.torch_dtype,
                device=self.pipe.device,
            )
        if getattr(dit, "require_clip_embedding", False):
            outputs["clip_feature"] = torch.zeros(
                (batch_size, 257, 1280),
                dtype=self.pipe.torch_dtype,
                device=self.pipe.device,
            )
        return outputs

    def select_target_latents(self, latent_views: torch.Tensor) -> torch.Tensor:
        if latent_views.ndim == 5:
            return latent_views[self.cross_view_target_view].unsqueeze(0)
        if latent_views.ndim == 6:
            return latent_views[:, self.cross_view_target_view]
        raise ValueError("Expected latent views with shape (V,C,T,H,W) or (B,V,C,T,H,W).")

    def select_source_latents(self, latent_views: torch.Tensor) -> torch.Tensor:
        if latent_views.ndim == 5:
            return latent_views[list(self.cross_view_source_views)].unsqueeze(0)
        if latent_views.ndim == 6:
            return latent_views[:, list(self.cross_view_source_views)]
        raise ValueError("Expected latent views with shape (V,C,T,H,W) or (B,V,C,T,H,W).")

    def select_target_legacy_y(self, y: torch.Tensor | None, num_views: int) -> torch.Tensor | None:
        if y is None:
            return None
        if y.shape[-2] % int(num_views) != 0:
            return y
        view_height = y.shape[-2] // int(num_views)
        start = int(self.cross_view_target_view) * view_height
        end = start + view_height
        return y[..., start:end, :]

    def attach_geometry_sidecar(self, data: dict) -> dict:
        if not self.geometry_sidecar_cache_path:
            return data
        row = resolve_anchor_row(data)
        sidecar_path = Path(self.geometry_sidecar_cache_path) / clip_cache_relative_path(
            row["clip_id"], suffix=".pth"
        )
        if not sidecar_path.is_file():
            if self.geometry_scene_token_source == "camera_aware_sidecar":
                raise FileNotFoundError(f"Geometry sidecar not found: {sidecar_path}")
            return data
        sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=False)
        if not isinstance(sidecar, dict):
            raise TypeError(f"Geometry sidecar must contain a dict: {sidecar_path}")
        if sidecar.get("clip_id") != row["clip_id"]:
            raise ValueError(
                f"Geometry sidecar clip_id mismatch at {sidecar_path}: "
                f"{sidecar.get('clip_id')!r} != {row['clip_id']!r}."
            )
        if (
            self.geometry_scene_token_source == "camera_aware_sidecar"
            and sidecar.get("uses_gt_target_pose") is not False
        ):
            raise ValueError(
                f"Paper Stage2 refuses geometry using GT target pose: {sidecar_path}"
            )
        merged = dict(data)
        merged.update(sidecar)
        return merged

    def attach_anchor_condition_sidecar(self, data: dict) -> dict:
        if self.cross_view_stage != 2:
            return data
        if self.anchor_condition_cache is None:
            raise RuntimeError(
                "Cached Stage2 training requires --anchor_condition_cache_path."
            )
        row = resolve_anchor_row(data)
        condition = self.anchor_condition_cache.load(row)
        merged = dict(data)
        merged["clip_id"] = row["clip_id"]
        merged["anchor_frames"] = condition["anchor_frames"]
        merged["y"] = condition["y"]
        merged["clip_feature"] = condition["clip_feature"]
        return merged

    def attach_cached_image_condition(
        self,
        inputs_shared: dict,
        data,
        num_views: int,
    ) -> dict:
        updated = dict(inputs_shared)
        target_only = self.cross_view_stage == 2
        latent_views_gt = data.get("latent_views_gt")
        latent_view_height = None
        if target_only and isinstance(latent_views_gt, torch.Tensor):
            latent_view_height = int(latent_views_gt.shape[-2])
        if self.cross_view_stage == 2 and self.cross_view_disable_legacy_image_branch:
            updated.update(
                self.build_zero_legacy_image_branch_tensors(
                    num_views=num_views,
                    num_frames=int(updated["num_frames"]),
                    height=int(updated["height"]),
                    width=int(updated["width"]),
                    latent_view_height=latent_view_height,
                    target_only=True,
                )
            )
            return updated

        if "y" in data:
            y = data["y"]
            if target_only and int(y.shape[-2]) != int(latent_view_height):
                raise ValueError(
                    "Stage2 anchor condition y must already be target-only; "
                    f"got latent height {int(y.shape[-2])}, expected {int(latent_view_height)}."
                )
            updated["y"] = y
        if "clip_feature" in data:
            updated["clip_feature"] = data["clip_feature"]

        missing = []
        dit = getattr(self.pipe, "dit", None)
        if dit is not None and getattr(dit, "has_image_input", False):
            if getattr(dit, "require_vae_embedding", False) and "y" not in updated:
                missing.append("y")
            if getattr(dit, "require_clip_embedding", False) and "clip_feature" not in updated:
                missing.append("clip_feature")
        if missing:
            raise KeyError(
                "Cached cross-view sample is missing required legacy image branch tensors: "
                f"{', '.join(missing)}."
            )
        return updated

    def zero_legacy_image_branch(self, inputs_shared: dict) -> dict:
        zeroed = dict(inputs_shared)
        if "y" in zeroed:
            zeroed["y"] = torch.zeros_like(zeroed["y"])
        if "clip_feature" in zeroed:
            zeroed["clip_feature"] = torch.zeros_like(zeroed["clip_feature"])
        return zeroed

    def validate_cross_view_cached_batch(self, data) -> None:
        required_keys = (
            "latent_views_gt",
            "height",
            "width",
            "num_frames",
            "cache_format_version",
            "clip_id",
        )
        if self.cross_view_stage != 2:
            required_keys = required_keys + ("target_history_latents",)
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise KeyError(
                "Cached cross-view batch is missing required keys: "
                f"{', '.join(missing)}."
            )
        latent_views_gt = data["latent_views_gt"]
        if not isinstance(latent_views_gt, torch.Tensor) or latent_views_gt.ndim != 5:
            raise ValueError(
                "`latent_views_gt` must be a tensor with shape (V,C,T,H,W) in cached batches."
            )
        if int(data["cache_format_version"]) != BASE_CACHE_FORMAT_VERSION:
            raise ValueError(
                f"Stage2 requires base cache format {BASE_CACHE_FORMAT_VERSION}; "
                f"got {data['cache_format_version']!r}. Rebuild the selection-independent base cache."
            )
        if self.cross_view_stage == 2 and self.anchor_condition_cache is not None:
            condition_config = self.anchor_condition_cache.config
            sample_resolution = (int(data["height"]), int(data["width"]))
            condition_resolution = (
                int(condition_config["height"]),
                int(condition_config["width"]),
            )
            if sample_resolution != condition_resolution:
                raise ValueError(
                    "Cached Stage2 sample resolution does not match its anchor "
                    f"condition cache: {sample_resolution} != {condition_resolution}."
                )
            if int(data["num_frames"]) != int(condition_config["num_frames"]):
                raise ValueError(
                    "Cached Stage2 sample num_frames does not match its anchor "
                    f"condition cache: {data['num_frames']!r} != "
                    f"{condition_config['num_frames']!r}."
                )
        target_history_latents = data.get("target_history_latents")
        if target_history_latents is not None and (
            not isinstance(target_history_latents, torch.Tensor)
            or target_history_latents.ndim != 5
        ):
            raise ValueError(
                "`target_history_latents` must have shape (B,C,T,H,W) when provided."
            )
        num_views = int(latent_views_gt.shape[0])
        if self.cross_view_target_view >= num_views:
            raise ValueError(
                f"Target view index {self.cross_view_target_view} is out of range for cached num_views={num_views}."
            )
        for index in self.cross_view_source_views:
            if index >= num_views:
                raise ValueError(
                    f"Source view index {index} is out of range for cached num_views={num_views}."
                )

    def build_stage1_cached_history_latents(
        self,
        data,
        latent_views_gt: torch.Tensor,
        history_t: int,
    ) -> torch.Tensor:
        cond_history_latents = data.get("cond_history_latents")
        if cond_history_latents is not None:
            if not isinstance(cond_history_latents, torch.Tensor) or cond_history_latents.ndim != 5:
                raise ValueError(
                    "`cond_history_latents` must be a tensor with shape (B,C,T,H,W) when provided."
                )
            cond_history_latents = cond_history_latents[:, :, :history_t].to(
                dtype=self.pipe.torch_dtype,
                device=self.pipe.device,
            )
            if self.wrist_first_frame_index is None:
                return cond_history_latents
            target_history_latents = self._maybe_overwrite_target_history_with_wrist_first_frame(
                data["target_history_latents"].to(
                    dtype=self.pipe.torch_dtype,
                    device=self.pipe.device,
                ),
                data,
            )
            return self.overwrite_target_history_latents(
                cond_history_latents,
                target_history_latents,
                num_views=int(latent_views_gt.shape[0]),
                history_t=history_t,
            )[:, :, :history_t]
        input_latents_cond = self.merge_view_latents(latent_views_gt)
        target_history_latents = data["target_history_latents"].to(
            dtype=self.pipe.torch_dtype,
            device=self.pipe.device,
        )
        target_history_latents = self._maybe_overwrite_target_history_with_wrist_first_frame(
            target_history_latents,
            data,
        )
        input_latents_cond = self.overwrite_target_history_latents(
            input_latents_cond,
            target_history_latents,
            num_views=int(latent_views_gt.shape[0]),
            history_t=history_t,
        )
        return input_latents_cond[:, :, :history_t]

    def maybe_drop_old_branch(self, inputs_shared: dict, allow_dropout: bool = True) -> dict:
        if self.cross_view_stage != 2:
            return inputs_shared
        if self.cross_view_disable_legacy_image_branch:
            return self.zero_legacy_image_branch(inputs_shared)
        if (
            (not allow_dropout)
            or (not self.training)
            or self.cross_view_old_branch_dropout <= 0
        ):
            return inputs_shared
        if torch.rand((), device=self.pipe.device) >= self.get_old_branch_dropout_probability():
            return inputs_shared
        return self.zero_legacy_image_branch(inputs_shared)
