import torch
import torch.nn.functional as F
from einops import rearrange

from .components import normalize_noise_like


class CrossViewObjectiveMixin:
    def is_3d_noise_prior_enabled(self) -> bool:
        return (
            self.cross_view_stage == 2
            and self.cross_view_3d_noise_prior_mode != "none"
            and self.cross_view_3d_noise_prior_weight > 0
        )

    def build_anchor_noise_prior_mask(
        self,
        y: torch.Tensor | None,
        latent_shape: tuple[int, int, int, int, int],
    ) -> torch.Tensor | None:
        if y is None or self.cross_view_3d_noise_anchor_attenuation <= 0:
            return None
        if not isinstance(y, torch.Tensor) or y.ndim != 5 or y.shape[1] < 4:
            return None
        batch_size = int(latent_shape[0])
        latent_length = int(latent_shape[2])
        mask = y[:, :4].amax(dim=(1, 3, 4)).float().clamp(0.0, 1.0)
        mask = mask[:, None, :, None, None]
        if mask.shape[2] != latent_length:
            mask_1d = mask.squeeze(-1).squeeze(-1)
            mask_1d = F.interpolate(mask_1d, size=latent_length, mode="nearest")
            mask = mask_1d.unsqueeze(-1).unsqueeze(-1)
        if mask.shape[0] == 1 and batch_size != 1:
            mask = mask.expand(batch_size, -1, -1, -1, -1)
        elif mask.shape[0] != batch_size:
            raise ValueError(
                "Anchor mask batch size "
                f"{mask.shape[0]} does not match latent batch size {batch_size}."
            )
        return mask.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)

    def build_stage2_3d_noise_prior(
        self,
        gaussian_noise: torch.Tensor,
        scene_tokens: torch.Tensor | None,
        condition_sequence: torch.Tensor | None,
        y: torch.Tensor | None = None,
        source_view_ids=None,
        target_view_id: int | None = None,
    ) -> torch.Tensor:
        if not self.is_3d_noise_prior_enabled():
            return gaussian_noise
        if scene_tokens is None:
            raise ValueError(
                f"cross_view_3d_noise_prior_mode={self.cross_view_3d_noise_prior_mode!r} requires "
                "`scene_tokens` in the stage2 inputs."
            )
        if condition_sequence is None:
            raise ValueError(
                f"cross_view_3d_noise_prior_mode={self.cross_view_3d_noise_prior_mode!r} requires "
                "an action/state condition sequence."
            )
        scene_adapter = getattr(self.pipe, "scene_3d_noise_prior_adapter", None)
        if scene_adapter is None:
            raise ValueError(
                "3D noise prior is enabled, but the scene noise-prior adapter "
                "was not initialized."
            )

        scene_tokens = scene_tokens.to(
            dtype=gaussian_noise.dtype,
            device=gaussian_noise.device,
        )
        structured_noise = scene_adapter(
            scene_tokens,
            tuple(gaussian_noise.shape),
            condition_sequence,
            source_view_ids=(
                self.cross_view_source_views
                if source_view_ids is None else source_view_ids
            ),
            target_view_id=(
                self.cross_view_target_view
                if target_view_id is None else target_view_id
            ),
        )
        if structured_noise.shape[0] == 1 and gaussian_noise.shape[0] != 1:
            structured_noise = structured_noise.expand_as(gaussian_noise)
        if structured_noise.shape != gaussian_noise.shape:
            raise ValueError(
                "3D structured noise shape "
                f"{tuple(structured_noise.shape)} does not match Gaussian noise shape "
                f"{tuple(gaussian_noise.shape)}."
            )

        lambda_eff = torch.full(
            (1, 1, 1, 1, 1),
            self.cross_view_3d_noise_prior_weight,
            dtype=gaussian_noise.dtype,
            device=gaussian_noise.device,
        )
        anchor_mask = self.build_anchor_noise_prior_mask(y, tuple(gaussian_noise.shape))
        if anchor_mask is not None:
            anchor_mask = anchor_mask.to(
                dtype=gaussian_noise.dtype,
                device=gaussian_noise.device,
            )
            attenuation = self.cross_view_3d_noise_anchor_attenuation
            lambda_eff = lambda_eff * (1.0 - attenuation * anchor_mask).clamp(0.0, 1.0)

        gaussian_coeff = (1.0 - lambda_eff.square()).clamp_min(0.0).sqrt()
        mixed_noise = gaussian_coeff * gaussian_noise + lambda_eff * structured_noise
        return normalize_noise_like(mixed_noise)

    def detach_3d_noise_target_if_needed(self, noise: torch.Tensor) -> torch.Tensor:
        if self.is_3d_noise_prior_enabled():
            return noise.detach()
        return noise

    def compute_geometry_alignment_loss(
        self,
        hidden_by_time: torch.Tensor | None,
        scene_tokens: torch.Tensor | None,
        num_views: int,
        history_t: int,
        target_only: bool = False,
    ) -> torch.Tensor | None:
        if hidden_by_time is None or scene_tokens is None:
            return None
        target_hidden = hidden_by_time if target_only else self.select_target_hidden_by_view(hidden_by_time, num_views)
        if target_hidden is None or target_hidden.shape[1] <= history_t:
            return None
        target_hidden = target_hidden[:, history_t:]
        pooled_hidden = target_hidden.mean(dim=(1, 2, 3))
        pooled_scene = scene_tokens.mean(dim=1)
        cos_sim = F.cosine_similarity(pooled_hidden.float(), pooled_scene.float(), dim=-1)
        return (1.0 - cos_sim).mean()

    def sample_training_timestep(self):
        total_steps = len(self.pipe.scheduler.timesteps)
        max_boundary = int(self.max_timestep_boundary * total_steps)
        min_boundary = int(self.min_timestep_boundary * total_steps)
        max_boundary = max(min(total_steps, max_boundary), min_boundary + 1)
        timestep_id = torch.randint(min_boundary, max_boundary, (1,))
        return self.pipe.scheduler.timesteps[timestep_id].to(
            dtype=self.pipe.torch_dtype,
            device=self.pipe.device,
        )

    def split_joint_views(self, tensor: torch.Tensor, num_views: int) -> torch.Tensor:
        if tensor.shape[-2] % num_views != 0:
            raise ValueError(
                f"Joint latent height {tensor.shape[-2]} is not divisible by num_views={num_views}."
            )
        view_height = tensor.shape[-2] // num_views
        return rearrange(
            tensor,
            "b c t (v h) w -> b v c t h w",
            v=num_views,
            h=view_height,
        )

    def combine_joint_views(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 6:
            raise ValueError("Expected view tensor with shape (B,V,C,T,H,W).")
        return rearrange(tensor, "b v c t h w -> b c t (v h) w")

    def overwrite_target_history_latents(
        self,
        joint_latents: torch.Tensor,
        target_history_latents: torch.Tensor,
        num_views: int,
        history_t: int,
    ) -> torch.Tensor:
        if target_history_latents.ndim != 5:
            raise ValueError("Expected target history latents with shape (B,C,T,H,W).")
        joint_views = self.split_joint_views(joint_latents, num_views).clone()
        if target_history_latents.shape[0] != joint_views.shape[0]:
            raise ValueError("Batch size mismatch when overwriting target history latents.")
        joint_views[:, self.cross_view_target_view, :, :history_t] = target_history_latents[
            :, :, :history_t
        ].to(dtype=joint_views.dtype, device=joint_views.device)
        return self.combine_joint_views(joint_views)

    def timestep_to_sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep_value = timestep.detach().to(self.pipe.scheduler.timesteps.device)
        timestep_id = torch.argmin((self.pipe.scheduler.timesteps - timestep_value).abs())
        sigma = self.pipe.scheduler.sigmas[timestep_id]
        return sigma.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)

    def get_old_branch_dropout_probability(self) -> float:
        base_probability = max(0.0, min(1.0, self.cross_view_old_branch_dropout))
        schedule = self.cross_view_legacy_branch_schedule
        if schedule == "anchor_then_dropout":
            total_steps = max(1, int(getattr(self, "cross_view_total_training_steps", 0)))
            current_step = max(0, int(getattr(self, "cross_view_current_training_step", 0)))
            progress = min(1.0, current_step / total_steps)
            if progress <= 0.2:
                return 0.0
            if progress >= 0.8:
                return base_probability
            return base_probability * ((progress - 0.2) / 0.6)
        if self.cross_view_old_branch_dropout_schedule != "linear_warmup_to_high":
            return base_probability
        total_steps = max(1, int(getattr(self, "cross_view_total_training_steps", 0)))
        current_step = max(0, int(getattr(self, "cross_view_current_training_step", 0)))
        progress = min(1.0, current_step / total_steps)
        target_probability = max(base_probability, 0.9)
        return min(0.95, base_probability + (target_probability - base_probability) * progress)

    def get_cross_view_aux_loss_scale(self) -> float:
        warmup_ratio = float(self.cross_view_aux_loss_warmup_ratio)
        if warmup_ratio <= 0:
            return 1.0
        total_steps = max(1, int(getattr(self, "cross_view_total_training_steps", 0)))
        current_step = max(0, int(getattr(self, "cross_view_current_training_step", 0)))
        progress = min(1.0, current_step / total_steps)
        if progress <= warmup_ratio:
            return 0.0
        remaining = max(1e-6, 1.0 - warmup_ratio)
        return min(1.0, (progress - warmup_ratio) / remaining)

    def get_alignment_loss_scale(self) -> float:
        warmup_ratio = max(0.0, min(1.0, float(self.alignment_loss_warmup_ratio)))
        if warmup_ratio <= 0:
            return 1.0
        total_steps = max(1, int(getattr(self, "cross_view_total_training_steps", 0)))
        current_step = max(0, int(getattr(self, "cross_view_current_training_step", 0)))
        progress = min(1.0, current_step / total_steps)
        return min(1.0, progress / max(1e-6, warmup_ratio))

    def select_target_hidden_by_view(
        self,
        hidden_by_time: torch.Tensor | None,
        num_views: int,
    ) -> torch.Tensor | None:
        if hidden_by_time is None:
            return None
        if hidden_by_time.shape[2] % num_views != 0:
            raise ValueError(
                f"Hidden token height {hidden_by_time.shape[2]} is not divisible by num_views={num_views}."
            )
        view_token_height = hidden_by_time.shape[2] // num_views
        hidden_views = hidden_by_time.reshape(
            hidden_by_time.shape[0],
            hidden_by_time.shape[1],
            num_views,
            view_token_height,
            hidden_by_time.shape[3],
            hidden_by_time.shape[4],
        )
        return hidden_views[:, :, self.cross_view_target_view]

    def compute_cross_view_temporal_loss(
        self,
        latents_future: torch.Tensor,
        noise_pred_future: torch.Tensor,
        input_latents_gt: torch.Tensor,
        timestep: torch.Tensor,
        num_views: int,
        history_t: int,
        target_only: bool = False,
    ) -> torch.Tensor | None:
        if noise_pred_future.shape[2] < 2:
            return None
        sigma = self.timestep_to_sigma(timestep).reshape(
            1, *([1] * (latents_future.ndim - 1))
        )
        pred_x0 = latents_future - sigma * noise_pred_future
        if target_only:
            pred_target = pred_x0
            gt_target = input_latents_gt[:, :, history_t:]
        else:
            pred_views = self.split_joint_views(pred_x0, num_views)
            gt_views = self.split_joint_views(input_latents_gt[:, :, history_t:], num_views)
            pred_target = pred_views[:, self.cross_view_target_view]
            gt_target = gt_views[:, self.cross_view_target_view]
        if pred_target.shape[2] < 2:
            return None
        pred_delta = pred_target[:, :, 1:] - pred_target[:, :, :-1]
        gt_delta = gt_target[:, :, 1:] - gt_target[:, :, :-1]
        return F.mse_loss(pred_delta.float(), gt_delta.float())

    def compute_cross_view_state_loss(
        self,
        hidden_by_time: torch.Tensor | None,
        condition_sequence: torch.Tensor | None,
        num_views: int,
        history_t: int,
        target_only: bool = False,
    ) -> torch.Tensor | None:
        target_state_head = getattr(self.pipe, "target_state_head", None)
        if target_state_head is None or hidden_by_time is None or condition_sequence is None:
            return None
        target_hidden = hidden_by_time if target_only else self.select_target_hidden_by_view(hidden_by_time, num_views)
        if target_hidden is None or target_hidden.shape[1] <= history_t:
            return None
        target_hidden = target_hidden[:, history_t:]
        target_state = condition_sequence[:, history_t:]
        if target_state.shape[1] == 0:
            return None
        valid_length = min(target_hidden.shape[1], target_state.shape[1])
        pooled_hidden = target_hidden[:, :valid_length].mean(dim=(2, 3))
        target_state = target_state[:, :valid_length]
        pred_state = target_state_head(pooled_hidden)
        return F.mse_loss(pred_state.float(), target_state.float())

    def cross_view_weighted_loss(
        self,
        noise_pred: torch.Tensor,
        training_target: torch.Tensor,
        timestep: torch.Tensor,
        num_views: int,
        target_only: bool,
    ) -> torch.Tensor:
        pred_views = self.split_joint_views(noise_pred, num_views)
        target_views = self.split_joint_views(training_target, num_views)
        target_loss = F.mse_loss(
            pred_views[:, self.cross_view_target_view].float(),
            target_views[:, self.cross_view_target_view].float(),
        )
        if target_only:
            loss = target_loss
        else:
            source_indices = [
                index for index in range(num_views) if index != self.cross_view_target_view
            ]
            if len(source_indices) == 0 or self.cross_view_source_loss_weight <= 0:
                loss = target_loss
            else:
                source_loss = 0.0
                for index in source_indices:
                    source_loss = source_loss + F.mse_loss(
                        pred_views[:, index].float(),
                        target_views[:, index].float(),
                    )
                source_loss = source_loss / len(source_indices)
                loss = target_loss + self.cross_view_source_loss_weight * source_loss
        return loss * self.pipe.scheduler.training_weight(timestep)
