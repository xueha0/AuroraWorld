# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from lagernvs.models.layers.ray_field_adapter import RayFieldAdapter
from lagernvs.models.layers.state_camera_adapter import StateCameraAdapter
from lagernvs.models.renderer import Renderer
from lagernvs.vggt.models.vggt import VGGT


# Main model file
# Consists of
# 1. Encoder (Reconstructor)
#    VGGT-based feature extraction
# 2. Decoder (Renderer)
#    Series of (Self-attn, X-attn, MLP) blocks


class EncoderDecoder(nn.Module):
    def __init__(
        self,
        depth,
        hidden_size,
        patch_size,
        num_heads,
        freeze_vggt=True,
        pretrained_vggt=True,
        attention_to_features_type="bidirectional_cross_attention",
        pretrained_patch_embed=False,
        ray_field_adapter_cfg=None,
        state_camera_adapter_cfg=None,
        antiblock_refiner_cfg=None,
    ):
        super().__init__()
        state_camera_adapter_enabled = (
            state_camera_adapter_cfg is not None
            and state_camera_adapter_cfg.get("enabled", False)
        )
        self.reconstructor = Reconstructor(
            hidden_size,
            target_patch_size=patch_size,
            pretrained_vggt=pretrained_vggt,
            freeze_vggt=freeze_vggt,
            pretrained_patch_embed=pretrained_patch_embed,
        )
        self.renderer = Renderer(
            depth,
            hidden_size,
            patch_size,
            num_heads,
            attention_to_features_type=attention_to_features_type,
            antiblock_refiner_cfg=antiblock_refiner_cfg,
            target_condition_dim=hidden_size if state_camera_adapter_enabled else None,
            target_condition_dropout=(
                state_camera_adapter_cfg.get("state_token_dropout", 0.0)
                if state_camera_adapter_enabled
                else 0.0
            ),
        )
        ray_adapter_enabled = (
            ray_field_adapter_cfg is not None
            and ray_field_adapter_cfg.get("enabled", False)
        )
        if ray_adapter_enabled:
            self.ray_field_adapter = RayFieldAdapter(
                cam_token_dim=11,
                view_embed_dim=ray_field_adapter_cfg.get("view_embed_dim", 16),
                uv_lowres_hw=ray_field_adapter_cfg.get("uv_lowres_hw", (45, 80)),
                max_rot_deg=ray_field_adapter_cfg.get("max_rot_deg", 2.0),
                max_trans_norm=ray_field_adapter_cfg.get("max_trans_norm", 0.05),
                max_uv_offset_px=ray_field_adapter_cfg.get("max_uv_offset_px", 4.0),
                limit_warmup_steps=ray_field_adapter_cfg.get(
                    "limit_warmup_steps", 10000
                ),
            )
        else:
            self.ray_field_adapter = None
        if state_camera_adapter_enabled:
            self.state_camera_adapter = StateCameraAdapter(
                state_dim=state_camera_adapter_cfg.get("state_dim", 10),
                cam_token_dim=11,
                reconstruction_dim=hidden_size,
                output_condition_dim=hidden_size,
                hidden_dim=state_camera_adapter_cfg.get("hidden_dim", 256),
                source_feature_dim=state_camera_adapter_cfg.get(
                    "source_feature_dim", 128
                ),
                view_embed_dim=state_camera_adapter_cfg.get("view_embed_dim", 32),
                num_view_embeddings=state_camera_adapter_cfg.get(
                    "num_view_embeddings", 4
                ),
                uv_condition_dim=state_camera_adapter_cfg.get("uv_condition_dim", 64),
                uv_lowres_hw=state_camera_adapter_cfg.get("uv_lowres_hw", (45, 80)),
                max_rot_deg=state_camera_adapter_cfg.get("max_rot_deg", 180.0),
                max_trans_norm=state_camera_adapter_cfg.get("max_trans_norm", 0.75),
                max_uv_offset_px=state_camera_adapter_cfg.get("max_uv_offset_px", 4.0),
                warm_start_rot_deg=state_camera_adapter_cfg.get(
                    "warm_start_rot_deg", 15.0
                ),
                warm_start_trans_norm=state_camera_adapter_cfg.get(
                    "warm_start_trans_norm", 0.10
                ),
                limit_warmup_steps=state_camera_adapter_cfg.get(
                    "limit_warmup_steps", 10000
                ),
                detach_reconstruction_features=state_camera_adapter_cfg.get(
                    "detach_reconstruction_features", True
                ),
            )
        else:
            self.state_camera_adapter = None

    def _resolve_camera_mode(self, camera_mode):
        if camera_mode is None:
            return (
                "pred_state_hybrid"
                if self.state_camera_adapter is not None
                else "legacy"
            )
        aliases = {
            "hybrid": "pred_state_hybrid",
            "fixed_handeye": "pred_state_fixed_handeye",
            "oracle": "gt_pose_oracle",
        }
        camera_mode = aliases.get(camera_mode, camera_mode)
        valid_modes = {
            "legacy",
            "pred_state_hybrid",
            "pred_state_fixed_handeye",
            "gt_pose_oracle",
        }
        if camera_mode not in valid_modes:
            raise ValueError(
                f"Unknown camera_mode '{camera_mode}'. Expected one of "
                f"{sorted(valid_modes)}"
            )
        if camera_mode == "pred_state_hybrid" and self.state_camera_adapter is None:
            raise ValueError(
                "camera_mode='pred_state_hybrid' requires state_camera_adapter.enabled=true"
            )
        return camera_mode

    @staticmethod
    def _select_target_state_condition(
        state_condition,
        total_views,
        num_cond_views,
        num_target_views,
    ):
        if not torch.is_tensor(state_condition):
            raise TypeError("ray_meta['state_condition'] must be a tensor")
        if state_condition.ndim == 2:
            return state_condition[:, None, :].expand(-1, num_target_views, -1)
        if state_condition.ndim != 3:
            raise ValueError(
                "ray_meta['state_condition'] must have shape [B, D], "
                "[B, 1, D], [B, V_target, D], or [B, V_total, D]"
            )
        state_views = state_condition.shape[1]
        if state_views == total_views:
            return state_condition[:, num_cond_views:, :]
        if state_views == num_target_views:
            return state_condition
        if state_views == 1:
            return state_condition.expand(-1, num_target_views, -1)
        raise ValueError(
            "ray_meta['state_condition'] view dimension does not match the "
            f"batch ({state_views} not in {{1, {num_target_views}, {total_views}}})"
        )

    def forward(
        self,
        images,
        rays,
        cam_token,
        num_cond_views,
        timeit=False,
        ray_meta=None,
        return_aux=False,
        iter_idx=None,
        camera_mode=None,
        pose_only=False,
    ):
        camera_mode = self._resolve_camera_mode(camera_mode)
        if pose_only and camera_mode != "pred_state_hybrid":
            raise ValueError(
                "pose_only=True is only supported in pred_state_hybrid mode"
            )
        if pose_only and not return_aux:
            raise ValueError("pose_only=True requires return_aux=True")
        if pose_only and timeit:
            raise ValueError("pose_only=True does not support timeit=True")

        input_images = images[:, :num_cond_views, ...]
        input_cam_token = cam_token[:, :num_cond_views]
        target_cam_token = cam_token[:, num_cond_views:]
        target_rays = rays[:, num_cond_views:]
        aux_outputs = {}

        target_ray_meta = None
        if ray_meta is not None:
            target_ray_meta = {
                "c2w_norm": ray_meta["c2w_norm"][:, num_cond_views:, ...],
                "intrinsics_px_post_crop": ray_meta["intrinsics_px_post_crop"][
                    :, num_cond_views:, ...
                ],
                "view_ids": ray_meta["view_ids"][:, num_cond_views:, ...],
                "image_hw": ray_meta["image_hw"],
            }

        rec_tokens_by_view = self.reconstructor(input_images, input_cam_token)
        target_condition = None
        if camera_mode == "pred_state_hybrid":
            if target_ray_meta is None:
                raise ValueError(
                    "pred_state_hybrid mode requires coarse target geometry in ray_meta"
                )
            if "state_condition" not in ray_meta:
                raise KeyError(
                    "pred_state_hybrid mode requires ray_meta['state_condition']"
                )
            state_condition = self._select_target_state_condition(
                ray_meta["state_condition"],
                total_views=cam_token.shape[1],
                num_cond_views=num_cond_views,
                num_target_views=target_rays.shape[1],
            )
            target_rays, target_condition, state_camera_aux = self.state_camera_adapter(
                target_rays=target_rays,
                target_ray_meta=target_ray_meta,
                state_condition=state_condition,
                source_cam_token=input_cam_token,
                reconstruction_features=rec_tokens_by_view,
                iter_idx=iter_idx,
            )
            aux_outputs.update(state_camera_aux)
        elif (
            camera_mode == "legacy"
            and self.ray_field_adapter is not None
            and target_ray_meta is not None
        ):
            target_rays, ray_aux = self.ray_field_adapter(
                target_rays,
                target_cam_token,
                target_ray_meta,
                iter_idx=iter_idx,
            )
            aux_outputs.update(ray_aux)

        if pose_only:
            return None, aux_outputs

        v_target = target_rays.shape[1]
        rec_tokens = einops.rearrange(
            rec_tokens_by_view, "b v_input p c -> b (v_input p) c"
        )
        rec_tokens = einops.repeat(
            rec_tokens,
            "b np d -> (b v_target) np d",
            v_target=v_target,
        )

        if timeit:
            renderer_out = self.renderer(
                rec_tokens,
                target_rays,
                timeit=timeit,
                return_aux=return_aux,
                target_condition=target_condition,
            )
        else:
            renderer_out = self.renderer(
                rec_tokens,
                target_rays,
                timeit=timeit,
                return_aux=return_aux,
                target_condition=target_condition,
            )

        if timeit and return_aux:
            rendered_images, renderer_aux, time_t = renderer_out
        elif timeit:
            rendered_images, time_t = renderer_out
            renderer_aux = {}
        elif return_aux:
            rendered_images, renderer_aux = renderer_out
        else:
            rendered_images = renderer_out
            renderer_aux = {}
        aux_outputs.update(renderer_aux)

        cond_and_rendered_images = torch.cat([input_images, rendered_images], dim=1)

        if timeit:
            if return_aux:
                return cond_and_rendered_images, aux_outputs, time_t
            return cond_and_rendered_images, time_t

        if return_aux:
            return cond_and_rendered_images, aux_outputs
        return cond_and_rendered_images


class Reconstructor(nn.Module):
    """Reconstructor module. Extracts generalisable reconstruction features."""

    def __init__(
        self,
        renderer_hidden_size,
        target_patch_size,
        pretrained_vggt=True,
        freeze_vggt=False,
        pretrained_patch_embed=False,
    ):
        super().__init__()
        self.vggt = VGGT(pretrained_patch_embed=pretrained_patch_embed)
        self.freeze_vggt = freeze_vggt
        self.backprop_to_camera_mlp_when_vggt_frozen = False
        if pretrained_vggt:
            print("Loading encoder weights from pretrained VGGT")
            vggt_pretrained_state = torch.hub.load_state_dict_from_url(
                "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt",
                map_location="cpu",
            )
            self.vggt.load_state_dict(vggt_pretrained_state, strict=False)
        else:
            print("VGGT weights not used for the encoder")

        # camera token projector (always use 11-dim tokens with scale)
        self.camera_encoding_dim = 11
        vggt_hidden_dim = 1024
        self.vggt_patch_size = 14
        self.target_patch_size = target_patch_size
        self.camera_mlp = nn.Sequential(
            nn.Linear(self.camera_encoding_dim, vggt_hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(vggt_hidden_dim, vggt_hidden_dim, bias=True),
        )

        # channel-dim adapter
        self.geo_feature_connector = nn.Linear(1024 * 2, renderer_hidden_size)
        self.geo_feature_norm = nn.LayerNorm(renderer_hidden_size, bias=False)

    def forward(self, input_images, cam_token):
        """
        Inputs:
            images: (b, v_input, 3, h, w) input images
            cam_token: (b, v_input, 9) camera conditioning, possibly all-zero when camera
              not available
        """
        # resize input images so that longer size is 518
        b, v_input, _, h, w = input_images.shape
        input_images = einops.rearrange(input_images, "b v c h w -> (b v) c h w")
        vggt_imsize = 518
        input_camera_cond = self.camera_mlp(cam_token).unsqueeze(2)

        # resize input images so that the side length is divisible by 14
        if h > w:
            tgt_h = vggt_imsize
            tgt_w = (int(tgt_h * w / h) // self.vggt_patch_size) * self.vggt_patch_size
        else:
            tgt_w = vggt_imsize
            tgt_h = (int(tgt_w * h / w) // self.vggt_patch_size) * self.vggt_patch_size
        input_images = F.interpolate(
            input_images, size=(tgt_h, tgt_w), mode="bilinear", antialias=True
        )
        input_images = einops.rearrange(
            input_images, "(b v) c h w -> b v c h w", b=b, v=v_input
        )
        # extract features for the conditioning images
        if self.freeze_vggt and not self.backprop_to_camera_mlp_when_vggt_frozen:
            with torch.no_grad():
                tokens_vggt_cond = self.vggt(input_images, input_camera_cond).detach()
        else:
            tokens_vggt_cond = self.vggt(input_images, input_camera_cond)

        tokens_vggt_image_cond = tokens_vggt_cond[
            :, :, self.vggt.aggregator.patch_start_idx :, :
        ]

        tokens_vggt_image_cond = self.geo_feature_connector(tokens_vggt_image_cond)
        tokens_vggt_image_cond = self.geo_feature_norm(tokens_vggt_image_cond)

        return tokens_vggt_image_cond


def EncDec_VitB8(**kwargs):
    return EncoderDecoder(
        depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs
    )
