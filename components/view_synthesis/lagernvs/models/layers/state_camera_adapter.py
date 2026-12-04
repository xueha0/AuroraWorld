import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lagernvs.models.layers.ray_field_adapter import (
    _apply_camera_local_delta,
    _build_plucker_rays,
    _make_normalized_uv_grid,
)


def _bounded_vector(raw_vector, limit):
    """Map an unconstrained vector inside a ball with the requested radius."""
    raw_norm_squared = (raw_vector * raw_vector).sum(dim=-1, keepdim=True)
    safe_raw_norm = torch.sqrt(raw_norm_squared.clamp(min=1e-8))
    small_norm = raw_norm_squared < 1e-8
    scale = torch.where(
        small_norm,
        1.0 - raw_norm_squared / 3.0 + 2.0 * raw_norm_squared.square() / 15.0,
        torch.tanh(safe_raw_norm) / safe_raw_norm,
    )
    return float(limit) * scale * raw_vector


class StateCameraAdapter(nn.Module):
    """Correct a coarse state-derived wrist camera using source-only context.

    The adapter intentionally receives source camera tokens and source
    reconstruction features, but no target image or pose-supervision tensor.
    Its geometric heads are initialized to zero, so enabling it starts from the
    fixed hand-eye camera estimate exactly.
    """

    def __init__(
        self,
        state_dim=10,
        cam_token_dim=11,
        reconstruction_dim=768,
        output_condition_dim=768,
        hidden_dim=256,
        source_feature_dim=128,
        view_embed_dim=32,
        num_view_embeddings=4,
        uv_condition_dim=64,
        uv_lowres_hw=(45, 80),
        max_rot_deg=180.0,
        max_trans_norm=0.75,
        max_uv_offset_px=4.0,
        warm_start_rot_deg=15.0,
        warm_start_trans_norm=0.10,
        limit_warmup_steps=10000,
        detach_reconstruction_features=True,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.cam_token_dim = int(cam_token_dim)
        self.reconstruction_dim = int(reconstruction_dim)
        self.output_condition_dim = int(output_condition_dim)
        self.max_rot_deg = float(max_rot_deg)
        self.max_trans_norm = float(max_trans_norm)
        self.max_uv_offset_px = float(max_uv_offset_px)
        self.warm_start_rot_deg = float(warm_start_rot_deg)
        self.warm_start_trans_norm = float(warm_start_trans_norm)
        self.limit_warmup_steps = int(limit_warmup_steps)
        self.detach_reconstruction_features = bool(detach_reconstruction_features)
        self.uv_lowres_hw = tuple(int(value) for value in uv_lowres_hw)

        if self.warm_start_rot_deg > self.max_rot_deg:
            raise ValueError("warm_start_rot_deg cannot exceed max_rot_deg")
        if self.warm_start_trans_norm > self.max_trans_norm:
            raise ValueError("warm_start_trans_norm cannot exceed max_trans_norm")
        if not 0.0 <= self.max_rot_deg <= 180.0:
            raise ValueError("max_rot_deg must be in [0, 180]")

        self.state_encoder = nn.Sequential(
            nn.Linear(self.state_dim, source_feature_dim),
            nn.SiLU(),
            nn.Linear(source_feature_dim, source_feature_dim),
            nn.SiLU(),
        )
        self.source_camera_encoder = nn.Sequential(
            nn.Linear(self.cam_token_dim, source_feature_dim),
            nn.SiLU(),
            nn.Linear(source_feature_dim, source_feature_dim),
            nn.SiLU(),
        )
        self.source_visual_encoder = nn.Sequential(
            nn.LayerNorm(self.reconstruction_dim, bias=False),
            nn.Linear(self.reconstruction_dim, source_feature_dim),
            nn.SiLU(),
        )
        self.source_pair_encoder = nn.Sequential(
            nn.Linear(2 * source_feature_dim, source_feature_dim),
            nn.SiLU(),
            nn.Linear(source_feature_dim, source_feature_dim),
            nn.SiLU(),
        )
        self.wrist_view_embedding = nn.Embedding(
            int(num_view_embeddings), int(view_embed_dim)
        )

        fusion_input_dim = 2 * source_feature_dim + view_embed_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.pose_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 6),
        )
        self.target_condition_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.output_condition_dim),
        )
        self.uv_condition = nn.Sequential(
            nn.Linear(hidden_dim, uv_condition_dim),
            nn.SiLU(),
        )
        self.uv_head = nn.Sequential(
            nn.Conv2d(uv_condition_dim + 2, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 2, kernel_size=3, padding=1),
        )

        self.register_buffer(
            "uv_lowres_grid",
            _make_normalized_uv_grid(
                self.uv_lowres_hw[0],
                self.uv_lowres_hw[1],
                device="cpu",
                dtype=torch.float32,
            ).unsqueeze(0),
            persistent=False,
        )
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.zeros_(self.pose_head[-1].weight)
        nn.init.zeros_(self.pose_head[-1].bias)
        nn.init.zeros_(self.uv_head[-1].weight)
        nn.init.zeros_(self.uv_head[-1].bias)

    def _scheduled_limits(self, iter_idx):
        if iter_idx is None or self.limit_warmup_steps <= 0:
            progress = 1.0
        else:
            progress = min(max(float(iter_idx) / self.limit_warmup_steps, 0.0), 1.0)
        rot_deg = self.warm_start_rot_deg + progress * (
            self.max_rot_deg - self.warm_start_rot_deg
        )
        trans_norm = self.warm_start_trans_norm + progress * (
            self.max_trans_norm - self.warm_start_trans_norm
        )
        return math.radians(rot_deg), trans_norm, self.max_uv_offset_px, progress

    def _validate_inputs(
        self,
        target_rays,
        target_ray_meta,
        state_condition,
        source_cam_token,
        reconstruction_features,
    ):
        if target_rays.ndim != 5 or target_rays.shape[2] != 6:
            raise ValueError("target_rays must have shape [B, V_target, 6, H, W]")
        if state_condition.ndim != 3 or state_condition.shape[-1] != self.state_dim:
            raise ValueError(
                f"state_condition must have shape [B, V_target, {self.state_dim}]"
            )
        if (
            source_cam_token.ndim != 3
            or source_cam_token.shape[-1] != self.cam_token_dim
        ):
            raise ValueError(
                f"source_cam_token must have shape [B, V_source, {self.cam_token_dim}]"
            )
        if reconstruction_features.ndim != 4:
            raise ValueError(
                "reconstruction_features must have shape [B, V_source, P, C]"
            )
        if reconstruction_features.shape[-1] != self.reconstruction_dim:
            raise ValueError(
                "Unexpected reconstruction feature dimension: "
                f"{reconstruction_features.shape[-1]} != {self.reconstruction_dim}"
            )
        batch_size, num_target_views = target_rays.shape[:2]
        if state_condition.shape[:2] != (batch_size, num_target_views):
            raise ValueError("state_condition does not align with target views")
        if source_cam_token.shape[:2] != reconstruction_features.shape[:2]:
            raise ValueError(
                "source camera tokens and reconstruction views do not align"
            )
        if source_cam_token.shape[0] != batch_size:
            raise ValueError("source and target batch dimensions do not align")
        for key in ("c2w_norm", "intrinsics_px_post_crop", "view_ids"):
            if key not in target_ray_meta:
                raise KeyError(f"target_ray_meta is missing required key '{key}'")

        self._validate_pose_inputs(
            target_ray_meta["c2w_norm"],
            state_condition,
            source_cam_token,
            reconstruction_features,
            target_ray_meta["view_ids"],
        )

    def _validate_pose_inputs(
        self,
        coarse_c2w,
        state_condition,
        source_cam_token,
        reconstruction_features,
        target_view_ids,
    ):
        if coarse_c2w.ndim != 4 or coarse_c2w.shape[-2:] != (4, 4):
            raise ValueError("coarse_c2w must have shape [B, V_target, 4, 4]")
        if state_condition.ndim != 3 or state_condition.shape[-1] != self.state_dim:
            raise ValueError(
                f"state_condition must have shape [B, V_target, {self.state_dim}]"
            )
        if (
            source_cam_token.ndim != 3
            or source_cam_token.shape[-1] != self.cam_token_dim
        ):
            raise ValueError(
                f"source_cam_token must have shape [B, V_source, {self.cam_token_dim}]"
            )
        if reconstruction_features.ndim != 4:
            raise ValueError(
                "reconstruction_features must have shape [B, V_source, P, C]"
            )
        if reconstruction_features.shape[-1] != self.reconstruction_dim:
            raise ValueError(
                "Unexpected reconstruction feature dimension: "
                f"{reconstruction_features.shape[-1]} != {self.reconstruction_dim}"
            )
        if target_view_ids.ndim != 2:
            raise ValueError("target_view_ids must have shape [B, V_target]")

        batch_size, num_target_views = coarse_c2w.shape[:2]
        if state_condition.shape[:2] != (batch_size, num_target_views):
            raise ValueError("state_condition does not align with target views")
        if target_view_ids.shape != (batch_size, num_target_views):
            raise ValueError("target_view_ids does not align with target views")
        if source_cam_token.shape[:2] != reconstruction_features.shape[:2]:
            raise ValueError(
                "source camera tokens and reconstruction views do not align"
            )
        if source_cam_token.shape[0] != batch_size:
            raise ValueError("source and target batch dimensions do not align")

    def predict_pose(
        self,
        coarse_c2w,
        state_condition,
        source_cam_token,
        reconstruction_features,
        target_view_ids,
        iter_idx=None,
        *,
        return_fused_features=False,
    ):
        """Correct one or more coarse target-camera poses without tracing rays.

        Args:
            coarse_c2w: Normalized coarse camera-to-world matrices with shape
                ``[B, V_target, 4, 4]``.
            state_condition: State features for the same target views, with
                shape ``[B, V_target, state_dim]``.
            source_cam_token: Source-camera tokens with shape
                ``[B, V_source, cam_token_dim]``.
            reconstruction_features: Source-only scene features with shape
                ``[B, V_source, P, reconstruction_dim]``.
            target_view_ids: Target view identifiers with shape
                ``[B, V_target]``.
            iter_idx: Optional training step used by the residual-limit
                schedule.
            return_fused_features: Internal convenience used by ``forward``
                to reuse the fused context for the UV branch. Callers that
                only need poses should leave this disabled.

        Returns:
            ``(corrected_c2w, target_condition, pose_outputs)``. The final
            dictionary contains the bounded pose residuals and diagnostics.
            This path never evaluates the UV head or constructs Plucker rays.
        """
        self._validate_pose_inputs(
            coarse_c2w,
            state_condition,
            source_cam_token,
            reconstruction_features,
            target_view_ids,
        )
        batch_size, num_target_views = coarse_c2w.shape[:2]
        device = coarse_c2w.device
        geometry_dtype = coarse_c2w.dtype

        target_view_ids = target_view_ids.to(device=device)
        target_view_ids = torch.where(
            (target_view_ids >= 0)
            & (target_view_ids < self.wrist_view_embedding.num_embeddings - 1),
            target_view_ids,
            torch.full_like(
                target_view_ids, self.wrist_view_embedding.num_embeddings - 1
            ),
        )

        visual_features = reconstruction_features
        if self.detach_reconstruction_features:
            visual_features = visual_features.detach()
        pooled_visual = visual_features.mean(dim=2)
        visual_encoding = self.source_visual_encoder(pooled_visual)
        camera_encoding = self.source_camera_encoder(
            source_cam_token.to(dtype=visual_encoding.dtype)
        )
        source_encoding = self.source_pair_encoder(
            torch.cat([visual_encoding, camera_encoding], dim=-1)
        ).mean(dim=1)

        state_encoding = self.state_encoder(
            state_condition.to(dtype=source_encoding.dtype)
        )
        source_encoding = source_encoding[:, None, :].expand(-1, num_target_views, -1)
        view_encoding = self.wrist_view_embedding(target_view_ids).to(
            dtype=source_encoding.dtype
        )
        fused = self.fusion(
            torch.cat([state_encoding, source_encoding, view_encoding], dim=-1)
        )

        pose_delta_raw = self.pose_head(fused).to(dtype=geometry_dtype)
        rot_limit, trans_limit, _, warmup_progress = self._scheduled_limits(iter_idx)
        rotation_delta = _bounded_vector(pose_delta_raw[..., :3], rot_limit)
        translation_delta = _bounded_vector(pose_delta_raw[..., 3:], trans_limit)
        corrected_c2w = _apply_camera_local_delta(
            coarse_c2w, rotation_delta, translation_delta
        )
        target_condition = self.target_condition_head(fused)
        pose_reg = rotation_delta.square().mean() + translation_delta.square().mean()

        pose_outputs = {
            "corrected_c2w": corrected_c2w,
            "rotation_delta": rotation_delta,
            "translation_delta": translation_delta,
            "target_condition": target_condition,
            "pose_reg": pose_reg,
            "mean_rot_delta_deg": (
                torch.linalg.norm(rotation_delta, dim=-1).mean() * 180.0 / math.pi
            ).detach(),
            "mean_trans_delta_norm": torch.linalg.norm(translation_delta, dim=-1)
            .mean()
            .detach(),
            "ray_limit_scale": torch.tensor(
                warmup_progress, device=device, dtype=geometry_dtype
            ),
            "rotation_limit_deg": torch.tensor(
                math.degrees(rot_limit), device=device, dtype=geometry_dtype
            ),
            "translation_limit_norm": torch.tensor(
                trans_limit, device=device, dtype=geometry_dtype
            ),
        }
        if return_fused_features:
            pose_outputs["_fused_features"] = fused
        return corrected_c2w, target_condition, pose_outputs

    def forward(
        self,
        target_rays,
        target_ray_meta,
        state_condition,
        source_cam_token,
        reconstruction_features,
        iter_idx=None,
    ):
        self._validate_inputs(
            target_rays,
            target_ray_meta,
            state_condition,
            source_cam_token,
            reconstruction_features,
        )
        batch_size, num_target_views, _, height, width = target_rays.shape
        device = target_rays.device
        geometry_dtype = target_ray_meta["c2w_norm"].dtype

        c2w = target_ray_meta["c2w_norm"].to(device=device, dtype=geometry_dtype)
        intrinsics = target_ray_meta["intrinsics_px_post_crop"].to(
            device=device, dtype=geometry_dtype
        )
        corrected_c2w, target_condition, pose_outputs = self.predict_pose(
            c2w,
            state_condition,
            source_cam_token,
            reconstruction_features,
            target_ray_meta["view_ids"],
            iter_idx=iter_idx,
            return_fused_features=True,
        )
        fused = pose_outputs.pop("_fused_features")
        _, _, uv_limit, _ = self._scheduled_limits(iter_idx)

        lowres_height, lowres_width = self.uv_lowres_hw
        uv_condition = self.uv_condition(fused).reshape(
            batch_size * num_target_views, -1, 1, 1
        )
        uv_condition = uv_condition.expand(-1, -1, lowres_height, lowres_width)
        uv_grid = self.uv_lowres_grid.to(
            device=device, dtype=uv_condition.dtype
        ).expand(batch_size * num_target_views, -1, -1, -1)
        uv_delta_lowres = self.uv_head(torch.cat([uv_condition, uv_grid], dim=1))
        uv_delta = F.interpolate(
            uv_delta_lowres,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        uv_delta = _bounded_uv(uv_delta, uv_limit)
        uv_delta = uv_delta.view(batch_size, num_target_views, 2, height, width).to(
            dtype=geometry_dtype
        )

        corrected_rays = _build_plucker_rays(
            corrected_c2w,
            intrinsics,
            uv_delta,
            target_hw=(height, width),
        ).to(dtype=target_rays.dtype)
        uv_reg = uv_delta.square().mean()
        residual_reg = pose_outputs["pose_reg"] + uv_reg
        aux_outputs = {
            **pose_outputs,
            "corrected_rays": corrected_rays,
            "uv_delta": uv_delta,
            "uv_reg": uv_reg,
            "residual_reg": residual_reg,
            "mean_abs_uv_offset": uv_delta.abs().mean().detach(),
            "max_abs_uv_offset": uv_delta.abs().amax().detach(),
        }
        return corrected_rays, target_condition, aux_outputs


def _bounded_uv(uv_delta, limit):
    """Bound each low-resolution two-dimensional UV vector by ``limit``."""
    uv_delta = uv_delta.permute(0, 2, 3, 1)
    uv_delta = _bounded_vector(uv_delta, limit)
    return uv_delta.permute(0, 3, 1, 2)
