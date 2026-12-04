import os

import torch
from einops import rearrange

from .anchors import resolve_anchor_row
from diffsynth.pipelines.wan_video import (
    WanVideoUnit_ImageEmbedderCLIP,
    WanVideoUnit_ImageEmbedderVAE,
    WanVideoUnit_InputVideoEmbedder,
    WanVideoUnit_NoiseInitializer,
    WanVideoUnit_ShapeChecker,
)


class CrossViewConditioningMixin:
    def build_cross_view_condition_video(self, video_gt: torch.Tensor, meta: dict | None = None) -> torch.Tensor:
        self.validate_cross_view_video(video_gt)
        if self.cross_view_stage == 2:
            if meta is None:
                raise ValueError("Stage2 anchor conditioning requires a canonical clip row.")
            row = resolve_anchor_row(meta)
            cond_video = video_gt.clone()
            wrist = self.cross_view_target_view
            cond_video[wrist].zero_()
            if not row["anchor_frames"]:
                return cond_video
            if self.anchor_bank is None:
                raise RuntimeError(
                    "Non-empty Stage2 anchor_frames require --anchor_bank_root."
                )
            indices, frames = self.anchor_bank.load(
                row,
                height=int(video_gt.shape[-2]),
                width=int(video_gt.shape[-1]),
                device=self.pipe.device,
                dtype=self.pipe.torch_dtype,
            )
            for index, frame in zip(indices, frames, strict=True):
                cond_video[wrist, :, index] = frame
            return cond_video

        # Stage1 keeps its one-frame history condition. Stage2 never enters
        # this legacy branch.
        cond_video = video_gt.clone()
        first_frame = self._load_wrist_first_frame(
            meta,
            (1, 1, 3, video_gt.shape[-2], video_gt.shape[-1]),
        )
        if first_frame is not None:
            cond_video[self.cross_view_target_view, :, 0] = first_frame.squeeze(0)
        else:
            placeholder = self.build_cross_view_placeholder(video_gt)
            cond_video[self.cross_view_target_view, :, 0] = placeholder

        return cond_video

    def build_cross_view_placeholder(self, video_gt: torch.Tensor) -> torch.Tensor:
        target_frame = video_gt[self.cross_view_target_view, :, 0]
        if self.cross_view_placeholder_mode == "zeros":
            return torch.zeros_like(target_frame)
        if self.cross_view_placeholder_mode == "source_mean":
            source_video = video_gt[list(self.cross_view_source_views)]
            mean_rgb = source_video.mean(dim=(0, 2, 3, 4))
            return mean_rgb[:, None, None].expand_as(target_frame)
        raise ValueError(
            f"Unsupported cross_view_placeholder_mode={self.cross_view_placeholder_mode!r}"
        )

    def validate_cross_view_video(self, video: torch.Tensor) -> None:
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise TypeError("cross-view training expects `video` with shape (V,C,T,H,W).")
        num_views = int(video.shape[0])
        if self.cross_view_target_view >= num_views:
            raise ValueError(
                f"Target view index {self.cross_view_target_view} is out of range for num_views={num_views}."
            )
        for index in self.cross_view_source_views:
            if index >= num_views:
                raise ValueError(
                    f"Source view index {index} is out of range for num_views={num_views}."
                )
            if index == self.cross_view_target_view:
                raise ValueError("Source view indices must not include the target view index.")

    def build_cross_view_inputs(self, data, cond_video: torch.Tensor, seed=None):
        inputs_posi = {
            "prompt": data.get("prompt"),
            "prompt_emb": data.get("prompt_emb"),
        }
        inputs_nega = {
            "negative_prompt": data.get("negative_prompt"),
            "prompt_emb": data.get("negative_prompt_emb"),
        }
        condition = data.get("pred_state")
        if condition is None:
            condition = data.get("action")
        if condition is None:
            condition = data.get("state")
        inputs_shared = {
            "input_video": cond_video,
            "action": condition,
            "height": int(cond_video.shape[-2]),
            "width": int(cond_video.shape[-1]),
            "num_frames": int(cond_video.shape[2]),
            "num_history_frames": self.num_history_frames,
            "num_tail_frames": 0,
            "anchor_frame_indices": self.resolve_anchor_frame_indices(data),
            "seed": data.get("seed") if seed is None else seed,
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = cond_video[:, :, 0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared, inputs_posi, inputs_nega

    def build_cross_view_cached_inputs(self, data):
        latent_views_gt = data.get("latent_views_gt")
        if not isinstance(latent_views_gt, torch.Tensor) or latent_views_gt.ndim != 5:
            raise ValueError(
                "Cached cross-view samples must include `latent_views_gt` with shape (V,C,T,H,W)."
            )
        condition = data.get("pred_state")
        if condition is None:
            condition = data.get("action")
        if condition is None:
            condition = data.get("state")
        inputs_shared = {
            "action": condition,
            "height": int(data["height"]),
            "width": int(data["width"]),
            "num_frames": int(data["num_frames"]),
            "num_history_frames": self.num_history_frames,
            "num_tail_frames": 0,
            "anchor_frame_indices": self.resolve_anchor_frame_indices(data),
            "seed": data.get("seed"),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_posi = {
            "prompt": data.get("prompt"),
            "prompt_emb": data.get("prompt_emb"),
        }
        inputs_nega = {
            "negative_prompt": data.get("negative_prompt"),
            "prompt_emb": data.get("negative_prompt_emb"),
        }
        inputs = (inputs_shared, inputs_posi, inputs_nega)
        for unit in self.iter_cross_view_units(
            include_noise_initializer=False,
            include_legacy_image_branch=False,
        ):
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        return inputs

    def resolve_anchor_frame_indices(self, data: dict | None) -> list[int] | None:
        if self.cross_view_stage != 2:
            return None
        if data is None:
            raise ValueError("Stage2 conditioning requires a canonical clip row.")
        row = resolve_anchor_row(data)
        return [int(item) for item in row["anchor_frames"]]

    def iter_cross_view_units(
        self,
        include_noise_initializer: bool = True,
        include_legacy_image_branch: bool = True,
    ):
        for unit in self.pipe.units:
            if isinstance(unit, WanVideoUnit_InputVideoEmbedder):
                continue
            if (not include_noise_initializer) and isinstance(
                unit, WanVideoUnit_NoiseInitializer
            ):
                continue
            if (not include_legacy_image_branch) and isinstance(
                unit,
                (WanVideoUnit_ImageEmbedderVAE, WanVideoUnit_ImageEmbedderCLIP),
            ):
                continue
            yield unit

    def encode_video_latents_by_view(self, video: torch.Tensor) -> torch.Tensor:
        self.pipe.load_models_to_device(["vae"])
        video = video.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        latent_views = self.pipe.vae.encode(video, device=self.pipe.device, tiled=False)
        return latent_views.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)

    def merge_view_latents(self, latent_views: torch.Tensor) -> torch.Tensor:
        if latent_views.ndim == 5:
            return rearrange(latent_views, "v c t h w -> 1 c t (v h) w")
        if latent_views.ndim == 6:
            return rearrange(latent_views, "b v c t h w -> b c t (v h) w")
        raise ValueError(
            "Expected latent views with shape (V,C,T,H,W) or (B,V,C,T,H,W)."
        )

    def encode_joint_video_latents(self, video: torch.Tensor) -> torch.Tensor:
        return self.merge_view_latents(self.encode_video_latents_by_view(video))

    def build_target_history_condition_video(self, video_gt: torch.Tensor, meta: dict | None = None) -> torch.Tensor:
        target_video = torch.zeros_like(
            video_gt[self.cross_view_target_view : self.cross_view_target_view + 1]
        )
        placeholder = self.build_cross_view_placeholder(video_gt).unsqueeze(0)
        target_video[:, :, 0] = placeholder
        first_frame = self._load_wrist_first_frame(meta, target_video.shape)
        if first_frame is not None:
            target_video[:, :, 0] = first_frame
        return target_video

    def _load_wrist_first_frame(self, meta: dict | None, target_shape) -> torch.Tensor | None:
        return self._load_wrist_indexed_frame(meta, target_shape, start_frame_offset=0)

    def _load_wrist_indexed_frame(
        self,
        meta: dict | None,
        target_shape,
        frame_field: str = "start_frame",
        frame_offset: int = 0,
        start_frame_offset: int | None = None,
    ) -> torch.Tensor | None:
        if meta is None or self.wrist_first_frame_index is None:
            return None
        if start_frame_offset is not None:
            frame_field = "start_frame"
            frame_offset = int(start_frame_offset)
        episode_index = meta.get("episode_index")
        frame_index = meta.get(frame_field)
        if isinstance(episode_index, torch.Tensor):
            episode_index = int(episode_index.item()) if episode_index.numel() == 1 else int(episode_index.flatten()[0].item())
        if isinstance(frame_index, torch.Tensor):
            frame_index = int(frame_index.item()) if frame_index.numel() == 1 else int(frame_index.flatten()[0].item())
        if episode_index is None or frame_index is None:
            return None
        key = f"{episode_index}_{int(frame_index) + int(frame_offset)}"
        path = self.wrist_first_frame_index.get(key)
        if path is None or not os.path.exists(path):
            return None
        try:
            from PIL import Image
            import numpy as np
            img = Image.open(path).convert("RGB")
            _, _, _, H, W = target_shape
            img = img.resize((W, H), Image.BICUBIC)
            arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return tensor.to(
                device=self.pipe.device, dtype=self.pipe.torch_dtype
            )
        except Exception as exc:
            print(f"[wrist_first_frame] load failed for {key}: {exc}")
            return None

    def _scalar_int_from_data(self, data: dict, key: str, default: int) -> int:
        value = data.get(key, default)
        if isinstance(value, torch.Tensor):
            value = value.flatten()[0].item()
        elif isinstance(value, (list, tuple)):
            value = value[0]
        return int(value)

    def _maybe_overwrite_target_history_with_wrist_first_frame(
        self,
        target_history_latents: torch.Tensor,
        data: dict,
    ) -> torch.Tensor:
        if self.wrist_first_frame_index is None:
            return target_history_latents
        history_t = int(target_history_latents.shape[2])
        if history_t != 1:
            return target_history_latents
        height = self._scalar_int_from_data(data, "height", 180)
        width = self._scalar_int_from_data(data, "width", 320)
        num_frames = self._scalar_int_from_data(data, "num_frames", 1)
        first_frame = self._load_wrist_first_frame(data, (1, 1, 3, height, width))
        if first_frame is None:
            return target_history_latents
        vae = getattr(self.pipe, "vae", None)
        if vae is None:
            return target_history_latents
        try:
            video_1view = torch.zeros(
                1,
                3,
                num_frames,
                height,
                width,
                dtype=self.pipe.torch_dtype,
                device=self.pipe.device,
            )
            video_1view[:, :, 0] = first_frame
            latent = vae.encode(video_1view, device=self.pipe.device, tiled=False)
            latent = latent.to(dtype=target_history_latents.dtype, device=target_history_latents.device)
            updated = target_history_latents.clone()
            updated[:, :, :1] = latent[:, :, :1]
            return updated
        except Exception as exc:
            print(f"[wrist_first_frame] VAE encode failed: {exc}")
        return target_history_latents

    def to_condition_tensor(self, condition) -> torch.Tensor | None:
        if condition is None:
            return None
        condition = torch.as_tensor(
            condition,
            device=self.pipe.device,
            dtype=self.pipe.torch_dtype,
        )
        if condition.ndim == 2:
            condition = condition.unsqueeze(0)
        return condition

    def downsample_condition_sequence(
        self,
        condition,
        num_frames: int,
    ) -> torch.Tensor | None:
        condition = self.to_condition_tensor(condition)
        if condition is None:
            return None
        latent_length = ((int(num_frames) - 1) // 4) + 1
        condition = torch.cat(
            [torch.repeat_interleave(condition[:, 0:1], repeats=4, dim=1), condition[:, 1:]],
            dim=1,
        )
        target_length = latent_length * 4
        if condition.shape[1] < target_length:
            padding = condition[:, -1:].repeat(1, target_length - condition.shape[1], 1)
            condition = torch.cat([condition, padding], dim=1)
        else:
            condition = condition[:, :target_length]
        return condition.reshape(condition.shape[0], latent_length, 4, condition.shape[-1]).mean(dim=2)

    def get_cross_view_condition_sequence(self, data, num_frames: int) -> torch.Tensor | None:
        condition = data.get("pred_state")
        if condition is None:
            condition = data.get("state")
        if condition is None:
            condition = data.get("action")
        return self.downsample_condition_sequence(condition, num_frames)

    def build_cross_view_source_condition(
        self,
        video_gt: torch.Tensor | None = None,
        condition_sequence: torch.Tensor | None = None,
        source_latents: torch.Tensor | None = None,
    ) -> dict:
        if self.cross_view_source_injection_mode == "none":
            return {}
        projector = getattr(self.pipe, "source_video_projector", None)
        if projector is None:
            return {}
        if source_latents is None:
            if video_gt is None:
                raise ValueError(
                    "Either `video_gt` or `source_latents` must be provided for "
                    "cross-view source conditioning."
                )
            source_video = video_gt[list(self.cross_view_source_views)]
            source_latents = self.encode_video_latents_by_view(source_video).unsqueeze(0)
        else:
            if source_latents.ndim == 5:
                source_latents = source_latents.unsqueeze(0)
            source_latents = source_latents.to(
                dtype=self.pipe.torch_dtype,
                device=self.pipe.device,
            )
        source_features = projector(source_latents)
        return {
            "source_memory_by_time": source_features,
            "source_window_radius": self.cross_view_source_window_radius,
        }

    def _build_geometry_aware_inputs(self, data) -> dict:
        extractor = getattr(self.pipe, "scene_token_extractor", None)
        adapter = getattr(self.pipe, "scene_token_adapter", None)
        if extractor is None or adapter is None:
            return {}
        if self.geometry_scene_token_source == "camera_aware_sidecar":
            cached_scene_tokens = data.get("scene_tokens_camera_aware")
            if cached_scene_tokens is None:
                raise KeyError(
                    "Geometry scene token source is `camera_aware_sidecar`, but "
                    "`scene_tokens_camera_aware` is missing. Build or attach the geometry sidecar cache."
                )
            raw_tokens = cached_scene_tokens.to(
                dtype=self.pipe.torch_dtype, device=self.pipe.device
            )
            scene_tokens = adapter(raw_tokens)
            return {"scene_tokens": scene_tokens}
        cached_scene_tokens = (
            None if self.geometry_scene_token_source == "runtime" else data.get("scene_tokens")
        )
        if cached_scene_tokens is not None:
            raw_tokens = cached_scene_tokens.to(
                dtype=self.pipe.torch_dtype, device=self.pipe.device
            )
        else:
            # Fallback: 从 cache 中保存的 source 首帧像素实时提取
            source_first_frames = data.get("source_first_frames")
            if source_first_frames is None:
                return {}
            source_first_frames = source_first_frames.to(
                dtype=self.pipe.torch_dtype, device=self.pipe.device
            ).unsqueeze(0)  # (1, V, 3, H, W)
            cam_tokens = self.select_source_camera_tokens(data) if self.geometry_use_camera_tokens else None
            raw_tokens = extractor(source_first_frames, cam_tokens)
        scene_tokens = adapter(raw_tokens)
        return {"scene_tokens": scene_tokens}

    def _build_geometry_aware_inputs_from_video(self, video_gt: torch.Tensor, data: dict | None = None) -> dict:
        extractor = getattr(self.pipe, "scene_token_extractor", None)
        adapter = getattr(self.pipe, "scene_token_adapter", None)
        if extractor is None or adapter is None:
            return {}
        source_first_frames = video_gt[list(self.cross_view_source_views), :, 0]
        source_first_frames = source_first_frames.unsqueeze(0)
        cam_tokens = self.select_source_camera_tokens(data) if self.geometry_use_camera_tokens else None
        if cam_tokens is None:
            cam_tokens = torch.zeros(
                1, len(self.cross_view_source_views), 11,
                device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )
        raw_tokens = extractor(source_first_frames, cam_tokens)
        scene_tokens = adapter(raw_tokens)
        return {"scene_tokens": scene_tokens}

    def select_source_camera_tokens(self, data: dict | None) -> torch.Tensor | None:
        if data is None:
            return None
        tokens = data.get("source_cam_tokens")
        if tokens is None:
            tokens = data.get("source_camera_tokens")
        if tokens is None:
            return None
        tokens = torch.as_tensor(tokens, device=self.pipe.device, dtype=self.pipe.torch_dtype)
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        return tokens

    def select_target_camera_tokens(
        self,
        data: dict | None,
        latent_length: int | None = None,
    ) -> torch.Tensor | None:
        if data is None:
            return None
        tokens = data.get("target_cam_tokens_latent")
        if tokens is not None:
            tokens = torch.as_tensor(tokens, device=self.pipe.device, dtype=self.pipe.torch_dtype)
            if tokens.ndim == 2:
                tokens = tokens.unsqueeze(0)
            if latent_length is not None and tokens.shape[1] != latent_length:
                tokens = self.downsample_camera_sequence(tokens, latent_length)
            return tokens
        tokens = data.get("target_cam_tokens")
        if tokens is None:
            tokens = data.get("target_camera_tokens")
        if tokens is None:
            return None
        tokens = torch.as_tensor(tokens, device=self.pipe.device, dtype=self.pipe.torch_dtype)
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        if latent_length is not None and tokens.shape[1] != latent_length:
            tokens = self.downsample_camera_sequence(tokens, latent_length)
        return tokens

    def downsample_camera_sequence(
        self,
        camera_tokens: torch.Tensor,
        latent_length: int,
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
        return tokens.reshape(tokens.shape[0], latent_length, 4, tokens.shape[-1]).mean(dim=2)

    def build_target_camera_condition(
        self,
        data: dict | None,
        latent_length: int | None,
    ) -> dict:
        if self.geometry_target_camera_mode != "add_time_mlp":
            return {}
        encoder = getattr(self.pipe, "target_camera_encoder", None)
        if encoder is None:
            return {}
        camera_tokens = self.select_target_camera_tokens(data, latent_length=latent_length)
        if camera_tokens is None:
            return {}
        target_camera_emb = encoder(camera_tokens)
        return {"target_camera_emb": target_camera_emb}
