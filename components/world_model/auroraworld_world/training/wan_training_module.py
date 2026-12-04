import torch

from diffsynth.core import ModelConfig
from diffsynth.diffusion.loss import DirectDistillLoss, FlowMatchSFTLoss
from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.models.cross_view_projector import (
    CrossViewSourceVideoProjector3DTemporal,
)
from diffsynth.models.wan_video_action_encoder import WanVideoActionEncoder
from diffsynth.pipelines.wan_video import WanVideoPipeline

from .cross_view.cache import CrossViewCacheMixin
from .cross_view.anchors import (
    AnchorBank,
    AnchorConditionCache,
)
from .cross_view.checkpoint import CrossViewCheckpointMixin
from .cross_view.components import (
    CrossViewTargetCameraEncoder,
    CrossViewTargetStateHead,
    DynamicViewActionScene3DNoisePriorAdapter,
)
from .cross_view.conditioning import CrossViewConditioningMixin
from .cross_view.forward import CrossViewForwardMixin
from .cross_view.objectives import CrossViewObjectiveMixin


class WanTrainingModule(
    CrossViewForwardMixin,
    CrossViewCacheMixin,
    CrossViewObjectiveMixin,
    CrossViewConditioningMixin,
    CrossViewCheckpointMixin,
    DiffusionTrainingModule,
):
    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules="",
        lora_rank=32,
        lora_checkpoint=None,
        preset_lora_path=None,
        preset_lora_model=None,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        modules=("dit", "text", "vae", "image", "action"),
        fp8_models=None,
        offload_models=None,
        ckpt_path=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        num_history_frames=1,
        cross_view_source_views="0,1",
        cross_view_target_view=2,
        cross_view_placeholder_mode="zeros",
        cross_view_source_loss_weight=0.1,
        cross_view_old_branch_dropout=0.0,
        cross_view_projector_hidden_dim=512,
        cross_view_source_injection_mode="temporal_local",
        cross_view_source_window_radius=1,
        cross_view_temp_loss_weight=0.1,
        cross_view_state_loss_weight=0.05,
        cross_view_aux_loss_warmup_ratio=0.0,
        cross_view_old_branch_dropout_schedule="linear_warmup_to_high",
        cross_view_legacy_branch_schedule=None,
        cross_view_disable_legacy_image_branch=0,
        anchor_bank_root=None,
        anchor_condition_cache_path=None,
        cross_view_3d_noise_prior_mode="none",
        cross_view_3d_noise_prior_weight=0.1,
        cross_view_3d_noise_anchor_attenuation=1.0,
        state_type=None,
        scene_token_checkpoint=None,
        scene_token_pool_size=512,
        geometry_sidecar_cache_path=None,
        geometry_use_camera_tokens=0,
        geometry_target_camera_mode="none",
        geometry_scene_token_source="cached_zero_cam",
        alignment_loss_weight=0.1,
        alignment_loss_warmup_ratio=0.1,
    ):
        super().__init__()

        def module_base(name: str) -> str:
            return str(name).partition(":")[0].strip().lower()

        self.task = task
        self.cross_view_stage = self.resolve_cross_view_stage(task)
        self.cross_view_source_views = self.parse_view_indices(cross_view_source_views)
        self.cross_view_target_view = int(cross_view_target_view)
        self.cross_view_placeholder_mode = cross_view_placeholder_mode
        self.cross_view_source_loss_weight = float(cross_view_source_loss_weight)
        self.cross_view_old_branch_dropout = float(cross_view_old_branch_dropout)
        self.cross_view_projector_hidden_dim = int(cross_view_projector_hidden_dim)
        self.cross_view_source_injection_mode = str(cross_view_source_injection_mode)
        if self.cross_view_source_injection_mode not in (
            "none",
            "temporal_local",
        ):
            raise ValueError(
                "Unsupported cross_view_source_injection_mode="
                f"{self.cross_view_source_injection_mode!r}."
            )
        if (
            self.cross_view_stage == 2
            and self.cross_view_source_injection_mode == "temporal_local"
            and lora_base_model is not None
        ):
            raise ValueError(
                "Independent temporal source attention requires full DiT training; "
                "LoRA-only training is not supported."
            )
        self.cross_view_source_window_radius = int(cross_view_source_window_radius)
        self.cross_view_temp_loss_weight = float(cross_view_temp_loss_weight)
        self.cross_view_state_loss_weight = float(cross_view_state_loss_weight)
        self.cross_view_aux_loss_warmup_ratio = max(
            0.0, min(1.0, float(cross_view_aux_loss_warmup_ratio))
        )
        self.cross_view_old_branch_dropout_schedule = str(
            cross_view_old_branch_dropout_schedule
        )
        self.cross_view_legacy_branch_schedule = (
            None
            if cross_view_legacy_branch_schedule in (None, "")
            else str(cross_view_legacy_branch_schedule)
        )
        self.cross_view_disable_legacy_image_branch = bool(
            int(cross_view_disable_legacy_image_branch)
        )
        self.num_tail_frames = 0
        self.anchor_bank = (
            None if anchor_bank_root in (None, "") else AnchorBank(anchor_bank_root)
        )
        expected_render_profile = (
            None if self.anchor_bank is None else self.anchor_bank.render_profile
        )
        self.anchor_condition_cache = (
            None
            if anchor_condition_cache_path in (None, "")
            else AnchorConditionCache(
                anchor_condition_cache_path,
                expected_render_profile=expected_render_profile,
            )
        )
        self.cross_view_3d_noise_prior_mode = str(cross_view_3d_noise_prior_mode)
        if self.cross_view_3d_noise_prior_mode not in (
            "none",
            "dynamic_view_action",
        ):
            raise ValueError(
                "Unsupported cross_view_3d_noise_prior_mode="
                f"{self.cross_view_3d_noise_prior_mode!r}."
            )
        self.cross_view_3d_noise_prior_weight = max(
            0.0, min(1.0, float(cross_view_3d_noise_prior_weight))
        )
        self.cross_view_3d_noise_anchor_attenuation = max(
            0.0, min(1.0, float(cross_view_3d_noise_anchor_attenuation))
        )
        self.state_type = state_type
        self.scene_token_checkpoint = scene_token_checkpoint
        self.scene_token_pool_size = int(scene_token_pool_size)
        self.geometry_sidecar_cache_path = (
            None
            if geometry_sidecar_cache_path in (None, "")
            else str(geometry_sidecar_cache_path)
        )
        self.geometry_use_camera_tokens = bool(int(geometry_use_camera_tokens))
        self.geometry_target_camera_mode = str(geometry_target_camera_mode)
        self.geometry_scene_token_source = str(geometry_scene_token_source)
        self.alignment_loss_weight = float(alignment_loss_weight)
        self.alignment_loss_warmup_ratio = float(alignment_loss_warmup_ratio)
        self.wrist_first_frame_index = None
        self.condition_dim = 7 if state_type == "state_pose_7d" else 14
        self.cross_view_total_training_steps = 0
        self.cross_view_current_training_step = 0
        if self.cross_view_stage > 0 and num_history_frames != 1:
            raise ValueError(
                "cross-view training currently requires --num_history_frames=1."
            )

        module_list = [str(item).strip().lower() for item in modules if str(item).strip()]
        module_bases = {module_base(item) for item in module_list}
        enable_text = "text" in module_bases
        trainable_models = self.extend_trainable_models(trainable_models)

        model_configs = self.parse_model_configs(
            model_paths,
            model_id_with_origin_paths,
            fp8_models=fp8_models,
            offload_models=offload_models,
            device=device,
        )
        tokenizer_config = ModelConfig(tokenizer_path) if enable_text and tokenizer_path else None
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            modules=module_list,
        )
        if "action" in module_bases and self.condition_dim != 14:
            self.pipe.action_encoder = WanVideoActionEncoder(
                action_dim=self.condition_dim,
                dim=getattr(self.pipe.dit, "dim", 1536),
            ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        if self.cross_view_stage == 2:
            if self.cross_view_source_injection_mode != "none":
                self.pipe.source_video_projector = CrossViewSourceVideoProjector3DTemporal(
                    in_channels=getattr(self.pipe.vae, "z_dim", 16),
                    hidden_channels=self.cross_view_projector_hidden_dim,
                    out_channels=getattr(self.pipe.dit, "dim", 1536),
                    max_source_views=max(4, len(self.cross_view_source_views)),
                    max_time=64,
                ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
                if self.pipe.dit is None:
                    raise RuntimeError(
                        "Temporal source memory requires the WAN DiT to be loaded."
                    )
                self.pipe.dit.enable_source_memory_attention()
            self.pipe.target_state_head = CrossViewTargetStateHead(
                hidden_dim=getattr(self.pipe.dit, "dim", 1536),
                out_dim=self.condition_dim,
            ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
            if self.geometry_target_camera_mode == "add_time_mlp":
                self.pipe.target_camera_encoder = CrossViewTargetCameraEncoder(
                    dim=getattr(self.pipe.dit, "dim", 1536),
                ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
            if self.scene_token_checkpoint is not None:
                from diffsynth.models.scene_token_extractor import (
                    SceneTokenExtractor,
                    SceneTokenAdapter,
                )

                dit_dim = getattr(self.pipe.dit, "dim", 1536)
                self.pipe.scene_token_extractor = SceneTokenExtractor(
                    checkpoint_path=self.scene_token_checkpoint,
                    freeze=True,
                ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
                self.pipe.scene_token_adapter = SceneTokenAdapter(
                    in_dim=768,
                    out_dim=dit_dim,
                    pool_size=self.scene_token_pool_size,
                ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
            if self.is_3d_noise_prior_enabled():
                if self.scene_token_checkpoint is None:
                    raise ValueError(
                        f"cross_view_3d_noise_prior_mode={self.cross_view_3d_noise_prior_mode!r} requires "
                        "`scene_token_checkpoint` so scene tokens can be built."
                    )
                self.pipe.scene_3d_noise_prior_adapter = (
                    DynamicViewActionScene3DNoisePriorAdapter(
                        scene_dim=getattr(self.pipe.dit, "dim", 1536),
                        condition_dim=self.condition_dim,
                        latent_channels=getattr(self.pipe.vae, "z_dim", 16),
                        max_views=max(
                            8,
                            max(self.cross_view_source_views + (self.cross_view_target_view,)) + 1,
                        ),
                    )
                ).to(dtype=self.pipe.torch_dtype, device=self.pipe.device)

        self.pipe = self.split_pipeline_units(
            task, self.pipe, trainable_models, lora_base_model
        )
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models,
            lora_base_model,
            lora_target_modules,
            lora_rank,
            lora_checkpoint,
            preset_lora_path,
            preset_lora_model,
            task=task,
        )
        if ckpt_path is not None:
            self.load_checkpoint_weights(ckpt_path)
        if not enable_text:
            self.freeze_unused_prompt_params()

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(
                pipe, **inputs_shared, **inputs_posi
            ),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(
                pipe, **inputs_shared, **inputs_posi
            ),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(
                pipe, **inputs_shared, **inputs_posi
            ),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(
                pipe, **inputs_shared, **inputs_posi
            ),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.num_history_frames = num_history_frames

    @staticmethod
    def resolve_cross_view_stage(task: str) -> int:
        if task == "cross_view_stage1" or task.startswith("cross_view_stage1:"):
            return 1
        if task == "cross_view_stage2" or task.startswith("cross_view_stage2:"):
            return 2
        return 0

    @staticmethod
    def parse_view_indices(value: str) -> tuple[int, ...]:
        items = [item.strip() for item in str(value).split(",") if item.strip()]
        if len(items) == 0:
            raise ValueError("Expected at least one source view index.")
        return tuple(int(item) for item in items)

    def extend_trainable_models(self, trainable_models):
        if trainable_models is None:
            return trainable_models
        removed_alternatives = {"source_temporal_gate", "geometry_gates"}
        models = [
            item.strip()
            for item in str(trainable_models).split(",")
            if item.strip() and item.strip() not in removed_alternatives
        ]
        if self.cross_view_source_injection_mode == "temporal_local":
            if self.cross_view_stage == 2 and "dit" not in models:
                models.append("dit")
        source_memory_enabled = (
            self.cross_view_stage == 2
            and self.cross_view_source_injection_mode != "none"
        )
        if source_memory_enabled and "source_video_projector" not in models:
            models.append("source_video_projector")
        if (
            self.cross_view_stage == 2
            and self.cross_view_state_loss_weight > 0
            and "target_state_head" not in models
        ):
            models.append("target_state_head")
        if (
            self.cross_view_stage == 2
            and self.geometry_target_camera_mode == "add_time_mlp"
            and "target_camera_encoder" not in models
        ):
            models.append("target_camera_encoder")
        if (
            self.cross_view_stage == 2
            and self.scene_token_checkpoint is not None
            and "scene_token_adapter" not in models
        ):
            models.append("scene_token_adapter")
        if self.cross_view_stage == 2 and self.is_3d_noise_prior_enabled():
            if "scene_3d_noise_prior_adapter" not in models:
                models.append("scene_3d_noise_prior_adapter")
        return ",".join(models)


    def get_pipeline_inputs(self, data):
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
            "input_video": data["video"],
            "action": condition,
            "height": int(data["video"].shape[-2]),
            "width": int(data["video"].shape[-1]),
            "num_frames": int(data["video"].shape[2]),
            "num_history_frames": self.num_history_frames,
            # Non-cross-view paths never use the dual-end anchor; keep
            # num_tail_frames=0 so WanVideoUnit_ImageEmbedderVAE behaves
            # exactly as the original head-only InP encoder.
            "num_tail_frames": 0,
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
        for extra_input in self.extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][:, :, 0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared, inputs_posi, inputs_nega


    def forward(self, data, inputs=None):
        if self.cross_view_stage > 0:
            if isinstance(inputs, dict) and "latent_views_gt" in inputs:
                return self.forward_cross_view_cached(inputs)
            return self.forward_cross_view(data)
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss
