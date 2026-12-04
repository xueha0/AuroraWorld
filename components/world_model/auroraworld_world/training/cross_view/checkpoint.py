import os

from diffsynth.core import load_state_dict


class CrossViewCheckpointMixin:
    def load_checkpoint_weights(self, ckpt_path: str):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        state_dict = load_state_dict(ckpt_path, torch_dtype=self.pipe.torch_dtype, device="cpu")
        dit_state, action_state, projector_state = {}, {}, {}
        state_head_state, target_camera_state = {}, {}
        scene_adapter_state, scene_noise_prior_state = {}, {}
        ignored_key_count = 0
        deprecated_prefixes = (
            "pipe.source_temporal_gate.",
            "source_temporal_gate.",
            "pipe.geometry_gates.",
            "geometry_gates.",
            "pipe.action_noise_modulator.",
            "action_noise_modulator.",
        )
        for key, value in state_dict.items():
            if key.startswith(deprecated_prefixes):
                ignored_key_count += 1
            elif key.startswith("pipe.action_encoder."):
                action_state[key[len("pipe.action_encoder."):]] = value
            elif key.startswith("action_encoder."):
                action_state[key[len("action_encoder."):]] = value
            elif key.startswith("pipe.source_video_projector."):
                projector_state[key[len("pipe.source_video_projector."):]] = value
            elif key.startswith("source_video_projector."):
                projector_state[key[len("source_video_projector."):]] = value
            elif key.startswith("pipe.target_state_head."):
                state_head_state[key[len("pipe.target_state_head."):]] = value
            elif key.startswith("target_state_head."):
                state_head_state[key[len("target_state_head."):]] = value
            elif key.startswith("pipe.target_camera_encoder."):
                target_camera_state[key[len("pipe.target_camera_encoder."):]] = value
            elif key.startswith("target_camera_encoder."):
                target_camera_state[key[len("target_camera_encoder."):]] = value
            elif key.startswith("pipe.scene_token_adapter."):
                scene_adapter_state[key[len("pipe.scene_token_adapter."):]] = value
            elif key.startswith("scene_token_adapter."):
                scene_adapter_state[key[len("scene_token_adapter."):]] = value
            elif key.startswith("pipe.scene_3d_noise_prior_adapter."):
                scene_noise_prior_state[
                    key[len("pipe.scene_3d_noise_prior_adapter."):]
                ] = value
            elif key.startswith("scene_3d_noise_prior_adapter."):
                scene_noise_prior_state[
                    key[len("scene_3d_noise_prior_adapter."):]
                ] = value
            elif key.startswith("pipe.dit."):
                dit_state[key[len("pipe.dit."):]] = value
            elif key.startswith("dit."):
                dit_state[key[len("dit."):]] = value
            elif key.startswith("pipe."):
                ignored_key_count += 1
            else:
                dit_state[key] = value

        source_attention_parts = (
            ".source_norm.",
            ".source_cross_attn.",
            ".source_router.",
        )
        expected_source_attention_keys = set()
        checkpoint_source_attention_keys = {
            key
            for key in dit_state
            if any(part in key for part in source_attention_parts)
        }
        if self.pipe.dit is not None:
            expected_source_attention_keys = {
                name
                for name, _ in self.pipe.dit.named_parameters()
                if any(part in name for part in source_attention_parts)
            }
        if checkpoint_source_attention_keys and not expected_source_attention_keys:
            raise ValueError(
                "Checkpoint contains independent source-attention weights, but the "
                "current configuration does not enable temporal-local source memory."
            )
        if checkpoint_source_attention_keys:
            missing_source_attention_keys = (
                expected_source_attention_keys - checkpoint_source_attention_keys
            )
            if missing_source_attention_keys:
                preview = sorted(missing_source_attention_keys)[:8]
                raise ValueError(
                    "Checkpoint contains a partial source-memory attention branch. "
                    f"Missing {len(missing_source_attention_keys)} keys; examples: {preview}"
                )

        print(f"Loading AuroraWorld weights from checkpoint: {ckpt_path}")
        if self.pipe.dit is not None and len(dit_state) > 0:
            load_result = self.pipe.dit.load_state_dict(dit_state, strict=False)
            print(
                f"  - Loaded dit keys: {len(dit_state)} "
                f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
            if expected_source_attention_keys and not checkpoint_source_attention_keys:
                self.pipe.dit.initialize_source_memory_attention_from_base()
                print(
                    "  - WARNING: migrated a legacy DiT checkpoint to independent "
                    "source attention with a zero-initialized output projection. "
                    "Retrain this checkpoint before inference; direct evaluation "
                    "does not reproduce the legacy shared-attention behavior."
                )
        elif len(dit_state) > 0:
            print(f"  - Warning: dit weights found ({len(dit_state)} keys), but pipeline.dit is None")

        if self.pipe.action_encoder is not None and len(action_state) > 0:
            load_result = self.pipe.action_encoder.load_state_dict(action_state, strict=False)
            print(
                f"  - Loaded action_encoder keys: {len(action_state)} "
                f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
        elif len(action_state) > 0:
            print(
                f"  - Warning: action_encoder weights found ({len(action_state)} keys), "
                "but pipeline.action_encoder is None"
            )

        projector = getattr(self.pipe, "source_video_projector", None)
        if projector is not None and len(projector_state) > 0:
            load_result = projector.load_state_dict(projector_state, strict=False)
            print(
                f"  - Loaded source_video_projector keys: {len(projector_state)} "
                f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
        elif len(projector_state) > 0:
            print(
                f"  - Warning: source_video_projector weights found ({len(projector_state)} keys), "
                "but pipeline.source_video_projector is None"
            )

        target_state_head = getattr(self.pipe, "target_state_head", None)
        if target_state_head is not None and len(state_head_state) > 0:
            load_result = target_state_head.load_state_dict(state_head_state, strict=False)
            print(
                f"  - Loaded target_state_head keys: {len(state_head_state)} "
                f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
        elif len(state_head_state) > 0:
            print(
                f"  - Warning: target_state_head weights found ({len(state_head_state)} keys), "
                "but pipeline.target_state_head is None"
            )

        target_camera_encoder = getattr(self.pipe, "target_camera_encoder", None)
        if target_camera_encoder is not None and len(target_camera_state) > 0:
            load_result = target_camera_encoder.load_state_dict(target_camera_state, strict=False)
            print(
                f"  - Loaded target_camera_encoder keys: {len(target_camera_state)} "
                f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
        elif len(target_camera_state) > 0:
            print(
                f"  - Warning: target_camera_encoder weights found ({len(target_camera_state)} keys), "
                "but pipeline.target_camera_encoder is None"
            )

        scene_token_adapter = getattr(self.pipe, "scene_token_adapter", None)
        if scene_token_adapter is not None and len(scene_adapter_state) > 0:
            load_result = scene_token_adapter.load_state_dict(scene_adapter_state, strict=False)
            print(
                f"  - Loaded scene_token_adapter keys: {len(scene_adapter_state)} "
                f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
        elif len(scene_adapter_state) > 0:
            print(
                f"  - Warning: scene_token_adapter weights found ({len(scene_adapter_state)} keys), "
                "but pipeline.scene_token_adapter is None"
            )

        scene_3d_noise_prior_adapter = getattr(
            self.pipe,
            "scene_3d_noise_prior_adapter",
            None,
        )
        if scene_3d_noise_prior_adapter is not None and len(scene_noise_prior_state) > 0:
            current_state = scene_3d_noise_prior_adapter.state_dict()
            compatible_state = {
                key: value
                for key, value in scene_noise_prior_state.items()
                if key in current_state and tuple(current_state[key].shape) == tuple(value.shape)
            }
            skipped_count = len(scene_noise_prior_state) - len(compatible_state)
            load_result = scene_3d_noise_prior_adapter.load_state_dict(
                compatible_state,
                strict=False,
            )
            print(
                f"  - Loaded scene_3d_noise_prior_adapter keys: {len(compatible_state)} "
                f"(skipped_shape_mismatch={skipped_count}, "
                f"missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)})"
            )
        elif len(scene_noise_prior_state) > 0:
            print(
                f"  - Warning: scene_3d_noise_prior_adapter weights found "
                f"({len(scene_noise_prior_state)} keys), "
                "but pipeline.scene_3d_noise_prior_adapter is None"
            )

        if ignored_key_count > 0:
            print(f"  - Ignored {ignored_key_count} keys with unsupported `pipe.*` prefixes")

    def freeze_unused_prompt_params(self):
        dit = getattr(self.pipe, "dit", None)
        if dit is None:
            return
        text_embedding = getattr(dit, "text_embedding", None)
        if text_embedding is None:
            return
        text_embedding.requires_grad_(False)
        text_embedding.eval()
        blocks = getattr(dit, "blocks", None)
        if blocks is None:
            return
        for block in blocks:
            cross_attn = getattr(block, "cross_attn", None)
            if cross_attn is None:
                continue
            for name in ("k", "v", "norm_k"):
                module = getattr(cross_attn, name, None)
                if module is None:
                    continue
                module.requires_grad_(False)
                module.eval()
