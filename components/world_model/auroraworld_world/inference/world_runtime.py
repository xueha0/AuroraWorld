import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from diffsynth.diffusion.config import (
    add_checkpoint_config_argument,
    flatten_grouped_config,
    load_config_file,
)
from diffsynth.diffusion.parsers import prepare_wan_runtime

from auroraworld_world.training.wan_training_module import WanTrainingModule
from auroraworld_world.training.cross_view.anchors import AnchorConditionCache
from auroraworld_world.training.cross_view.model_assets import (
    validate_model_asset_sha256,
    wan_model_asset_sha256,
)


@dataclass
class InferenceConfig:
    checkpoint_path: str
    config_json: str
    dataset_base_path: str
    dataset_metadata_path: str
    output_dir: str
    cfg_scale: float
    num_inference_steps: int
    sigma_shift: float
    seed: int
    fps: int
    negative_prompt: str
    condition_key: str
    state_type: str
    state_stat_path: Optional[str]
    model_paths: str
    load_modules: str
    num_frames: int
    num_history_frames: int
    height: int
    width: int
    resize_mode: str
    cross_view_source_views: str
    cross_view_target_view: int
    cross_view_placeholder_mode: str
    cross_view_source_loss_weight: float
    cross_view_old_branch_dropout: float
    cross_view_projector_hidden_dim: int
    cross_view_source_injection_mode: str
    cross_view_source_window_radius: int
    cross_view_temp_loss_weight: float
    cross_view_state_loss_weight: float
    cross_view_old_branch_dropout_schedule: str
    cross_view_legacy_branch_schedule: Optional[str]
    cross_view_disable_legacy_image_branch: int
    anchor_bank_root: Optional[str]
    anchor_condition_cache_path: Optional[str]
    cross_view_3d_noise_prior_mode: str
    cross_view_3d_noise_prior_weight: float
    cross_view_3d_noise_anchor_attenuation: float
    scene_token_checkpoint: Optional[str]
    scene_token_pool_size: int
    geometry_sidecar_cache_path: Optional[str]
    geometry_use_camera_tokens: int
    geometry_target_camera_mode: str
    geometry_scene_token_source: str
    task: str


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Configure AuroraWorld wrist-video inference."
    )
    parser.add_argument(
        "--ckpt_path",
        required=True,
        help="Path to the stage2 checkpoint file.",
    )
    add_checkpoint_config_argument(
        parser,
        required=True,
    )
    parser.add_argument(
        "--dataset_base_path",
        default=None,
        help="Override dataset base path. Defaults to config.json value.",
    )
    parser.add_argument(
        "--dataset_metadata_path",
        default=None,
        help="Input manifest path.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory. Defaults to <ckpt_dir>/inference.",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=5.0,
        help="CFG scale. Defaults to 5.0 to match the paper configuration.",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of denoising steps.",
    )
    parser.add_argument(
        "--sigma_shift",
        type=float,
        default=5.0,
        help="Flow-matching sigma shift.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed. Defaults to config.json seed.",
    )
    parser.add_argument("--fps", type=int, default=None, help="Output video FPS.")
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=(
            "The video is not of a high quality, it has a low resolution. "
            "Watermark present in each frame. The background is solid. "
            "Strange body and strange trajectory. Distortion"
        ),
        help="Negative prompt used when cfg_scale != 1.",
    )
    parser.add_argument(
        "--condition_key",
        type=str,
        choices=("state", "pred_state"),
        default=None,
        help="Condition source. Defaults to pred_state when state_loader=predicted.",
    )
    parser.add_argument(
        "--geometry_sidecar_cache_path",
        type=str,
        default=None,
        help="Optional geometry sidecar cache root. Defaults to training config when present.",
    )
    parser.add_argument(
        "--state_stat_path",
        type=str,
        default=None,
        help=(
            "Override state normalization stats JSON. Required when the training "
            "config.json has state_stat_path=null. If unset, falls back to "
            "<dataset_base_path>/meta/stat_state_pose_7d.json when present."
        ),
    )
    parser.add_argument("--anchor_bank_root", type=str, default=None)
    parser.add_argument("--anchor_condition_cache_path", type=str, default=None)
    parser.add_argument(
        "--cross_view_3d_noise_prior_mode",
        type=str,
        choices=["none", "dynamic_view_action"],
        default=None,
        help="Optional override for the stage2 3D-token noise prior mode.",
    )
    parser.add_argument(
        "--cross_view_3d_noise_prior_weight",
        type=float,
        default=None,
        help="Optional override for the stage2 3D-token noise prior mixing weight.",
    )
    parser.add_argument(
        "--cross_view_3d_noise_anchor_attenuation",
        type=float,
        default=None,
        help="Optional override for anchor-slot attenuation of the 3D noise prior.",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> InferenceConfig:
    grouped = load_config_file(args.config_json)
    merged = flatten_grouped_config(grouped)
    dataset_base_path = args.dataset_base_path or merged["dataset_base_path"]
    dataset_metadata_path = args.dataset_metadata_path or merged.get(
        "dataset_metadata_path"
    )
    if not dataset_metadata_path:
        raise ValueError("Stage2 inference requires a canonical dataset_metadata_path.")
    condition_key = args.condition_key or (
        "pred_state" if merged.get("state_loader") == "predicted" else "state"
    )
    output_dir = args.output_dir or str(Path(args.ckpt_path).resolve().parent / "inference")

    # state_stat_path resolution order:
    #   1. CLI override (--state_stat_path)
    #   2. training config.json (may legitimately be None for cached runs)
    #   3. fallback to <dataset_base_path>/meta/stat_state_pose_7d.json (repo convention)
    state_stat_path = (
        args.state_stat_path
        if args.state_stat_path
        else merged.get("state_stat_path")
    )
    if not state_stat_path:
        candidate = os.path.join(
            dataset_base_path, "meta", "stat_state_pose_7d.json"
        )
        if os.path.exists(candidate):
            state_stat_path = candidate
    if not state_stat_path and condition_key == "state":
        raise FileNotFoundError(
            "state_stat_path is required for stage2 inference but was not found. "
            "Pass --state_stat_path explicitly, or place stat_state_pose_7d.json under "
            f"{dataset_base_path}/meta/."
        )

    anchor_bank_root = args.anchor_bank_root or merged.get("anchor_bank_root")
    if not anchor_bank_root:
        with open(dataset_metadata_path, "r", encoding="utf-8") as handle:
            has_anchors = any(
                bool(json.loads(line).get("anchor_frames"))
                for line in handle
                if line.strip()
            )
        if has_anchors:
            raise ValueError("Non-empty Stage2 anchors require --anchor_bank_root.")
    anchor_condition_cache_path = (
        args.anchor_condition_cache_path
        if args.anchor_condition_cache_path is not None
        else merged.get("anchor_condition_cache_path")
    )

    return InferenceConfig(
        checkpoint_path=args.ckpt_path,
        config_json=args.config_json,
        dataset_base_path=dataset_base_path,
        dataset_metadata_path=dataset_metadata_path,
        output_dir=output_dir,
        cfg_scale=args.cfg_scale,
        num_inference_steps=args.num_inference_steps,
        sigma_shift=args.sigma_shift,
        seed=int(args.seed if args.seed is not None else merged["seed"]),
        fps=int(args.fps if args.fps is not None else 15),
        negative_prompt=args.negative_prompt,
        condition_key=condition_key,
        state_type=merged["state_type"],
        state_stat_path=state_stat_path,
        model_paths=merged["model_paths"],
        load_modules=merged["load_modules"],
        num_frames=int(merged["num_frames"]),
        num_history_frames=int(merged["num_history_frames"]),
        height=int(merged["height"]),
        width=int(merged["width"]),
        resize_mode=merged.get("resize_mode", "fit"),
        cross_view_source_views=merged.get("cross_view_source_views", "0,1"),
        cross_view_target_view=int(merged.get("cross_view_target_view", 2)),
        cross_view_placeholder_mode=merged.get(
            "cross_view_placeholder_mode",
            "zeros",
        ),
        cross_view_source_loss_weight=float(
            merged.get("cross_view_source_loss_weight", 0.1)
        ),
        cross_view_old_branch_dropout=float(
            merged.get("cross_view_old_branch_dropout", 0.0)
        ),
        cross_view_projector_hidden_dim=int(
            merged.get("cross_view_projector_hidden_dim", 512)
        ),
        cross_view_source_injection_mode=merged.get(
            "cross_view_source_injection_mode",
            "temporal_local",
        ),
        cross_view_source_window_radius=int(
            merged.get("cross_view_source_window_radius", 1)
        ),
        cross_view_temp_loss_weight=float(
            merged.get("cross_view_temp_loss_weight", 0.1)
        ),
        cross_view_state_loss_weight=float(
            merged.get("cross_view_state_loss_weight", 0.05)
        ),
        cross_view_old_branch_dropout_schedule=merged.get(
            "cross_view_old_branch_dropout_schedule",
            "linear_warmup_to_high",
        ),
        cross_view_legacy_branch_schedule=merged.get(
            "cross_view_legacy_branch_schedule",
            None,
        ),
        cross_view_disable_legacy_image_branch=int(
            merged.get("cross_view_disable_legacy_image_branch", 0)
        ),
        anchor_bank_root=anchor_bank_root,
        anchor_condition_cache_path=anchor_condition_cache_path,
        cross_view_3d_noise_prior_mode=(
            args.cross_view_3d_noise_prior_mode
            if args.cross_view_3d_noise_prior_mode is not None
            else merged.get("cross_view_3d_noise_prior_mode", "none")
        ),
        cross_view_3d_noise_prior_weight=float(
            args.cross_view_3d_noise_prior_weight
            if args.cross_view_3d_noise_prior_weight is not None
            else merged.get("cross_view_3d_noise_prior_weight", 0.1)
        ),
        cross_view_3d_noise_anchor_attenuation=float(
            args.cross_view_3d_noise_anchor_attenuation
            if args.cross_view_3d_noise_anchor_attenuation is not None
            else merged.get("cross_view_3d_noise_anchor_attenuation", 1.0)
        ),
        scene_token_checkpoint=merged.get("scene_token_checkpoint", None),
        scene_token_pool_size=int(merged.get("scene_token_pool_size", 512)),
        geometry_sidecar_cache_path=(
            args.geometry_sidecar_cache_path
            if args.geometry_sidecar_cache_path is not None
            else merged.get("geometry_sidecar_cache_path", None)
        ),
        geometry_use_camera_tokens=int(merged.get("geometry_use_camera_tokens", 0)),
        geometry_target_camera_mode=merged.get("geometry_target_camera_mode", "none"),
        geometry_scene_token_source=merged.get(
            "geometry_scene_token_source",
            "cached_zero_cam",
        ),
        task=merged["task"],
    )


def initialize_model(config: InferenceConfig) -> WanTrainingModule:
    runtime = prepare_wan_runtime(
        config.model_paths,
        config.load_modules,
        ["video", config.condition_key, "prompt_emb"],
    )
    if config.anchor_condition_cache_path not in (None, ""):
        condition_config = AnchorConditionCache(
            config.anchor_condition_cache_path
        ).config
        validate_model_asset_sha256(
            condition_config,
            wan_model_asset_sha256(runtime),
            context="Anchor condition cache config",
        )
        for key, expected in (("num_frames", config.num_frames),):
            if int(condition_config[key]) != int(expected):
                raise ValueError(
                    f"Anchor condition cache {key}={condition_config[key]!r} "
                    f"does not match inference value {expected!r}."
                )
    trainable_models = [
        "dit",
        "action_encoder",
        "target_state_head",
    ]
    if config.cross_view_source_injection_mode != "none":
        trainable_models.append("source_video_projector")
    if config.geometry_target_camera_mode == "add_time_mlp":
        trainable_models.append("target_camera_encoder")
    if config.scene_token_checkpoint is not None:
        trainable_models.append("scene_token_adapter")
    if (
        config.cross_view_3d_noise_prior_mode != "none"
        and config.cross_view_3d_noise_prior_weight > 0
    ):
        trainable_models.append("scene_3d_noise_prior_adapter")
    model = WanTrainingModule(
        model_paths=json.dumps(runtime["model_paths"]),
        tokenizer_path=runtime["tokenizer_path"],
        trainable_models=",".join(dict.fromkeys(trainable_models)),
        modules=runtime["modules"],
        ckpt_path=config.checkpoint_path,
        task=config.task,
        device="cuda",
        num_history_frames=config.num_history_frames,
        cross_view_source_views=config.cross_view_source_views,
        cross_view_target_view=config.cross_view_target_view,
        cross_view_placeholder_mode=config.cross_view_placeholder_mode,
        cross_view_source_loss_weight=config.cross_view_source_loss_weight,
        cross_view_old_branch_dropout=config.cross_view_old_branch_dropout,
        cross_view_projector_hidden_dim=config.cross_view_projector_hidden_dim,
        cross_view_source_injection_mode=config.cross_view_source_injection_mode,
        cross_view_source_window_radius=config.cross_view_source_window_radius,
        cross_view_temp_loss_weight=config.cross_view_temp_loss_weight,
        cross_view_state_loss_weight=config.cross_view_state_loss_weight,
        cross_view_old_branch_dropout_schedule=config.cross_view_old_branch_dropout_schedule,
        cross_view_legacy_branch_schedule=config.cross_view_legacy_branch_schedule,
        cross_view_disable_legacy_image_branch=config.cross_view_disable_legacy_image_branch,
        anchor_bank_root=config.anchor_bank_root,
        anchor_condition_cache_path=config.anchor_condition_cache_path,
        cross_view_3d_noise_prior_mode=config.cross_view_3d_noise_prior_mode,
        cross_view_3d_noise_prior_weight=config.cross_view_3d_noise_prior_weight,
        cross_view_3d_noise_anchor_attenuation=(
            config.cross_view_3d_noise_anchor_attenuation
        ),
        state_type=config.state_type,
        scene_token_checkpoint=config.scene_token_checkpoint,
        scene_token_pool_size=config.scene_token_pool_size,
        geometry_sidecar_cache_path=config.geometry_sidecar_cache_path,
        geometry_use_camera_tokens=config.geometry_use_camera_tokens,
        geometry_target_camera_mode=config.geometry_target_camera_mode,
        geometry_scene_token_source=config.geometry_scene_token_source,
    )
    model.eval()
    model.requires_grad_(False)
    model.pipe.eval()
    return model
