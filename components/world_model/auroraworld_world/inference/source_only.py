from __future__ import annotations

from dataclasses import replace

import torch
from tqdm import tqdm

from auroraworld_world.inference.world_runtime import (
    InferenceConfig,
    initialize_model,
)


def source_only_config(
    config: InferenceConfig,
    *,
    checkpoint_path: str,
    model_paths: str,
    scene_token_checkpoint: str,
    output_dir: str,
    seed: int,
    num_inference_steps: int,
    cfg_scale: float,
) -> InferenceConfig:
    modules = config.load_modules.replace("text:emb", "text")
    return replace(
        config,
        checkpoint_path=checkpoint_path,
        model_paths=model_paths,
        load_modules=modules,
        output_dir=output_dir,
        seed=int(seed),
        num_inference_steps=int(num_inference_steps),
        cfg_scale=float(cfg_scale),
        resize_mode="crop",
        condition_key="pred_state",
        state_stat_path=None,
        anchor_bank_root=None,
        anchor_condition_cache_path=None,
        geometry_sidecar_cache_path=None,
        geometry_scene_token_source="runtime",
        scene_token_checkpoint=scene_token_checkpoint,
    )


@torch.inference_mode()
def generate_source_only(
    model,
    source_video: torch.Tensor,
    pred_state: torch.Tensor,
    row: dict,
    *,
    y: torch.Tensor,
    clip_feature: torch.Tensor,
    source_camera_tokens: torch.Tensor,
    prompt: str,
    config: InferenceConfig,
) -> torch.Tensor:
    if source_video.ndim != 5 or source_video.shape[0] != 2:
        raise ValueError("source_video must have shape (2,C,T,H,W)")
    device = model.pipe.device
    dtype = model.pipe.torch_dtype
    source_video = source_video.to(device=device, dtype=dtype)
    pred_state = pred_state.to(device=device, dtype=dtype)
    if pred_state.ndim == 2:
        pred_state = pred_state.unsqueeze(0)

    target_placeholder = torch.zeros_like(source_video[:1])
    virtual_video = torch.cat([source_video, target_placeholder], dim=0)
    data = {
        **row,
        "__metadata_row__": row,
        "video": virtual_video,
        "pred_state": pred_state,
        "source_cam_tokens": source_camera_tokens.to(device=device, dtype=dtype),
        "prompt": prompt,
    }
    inputs = model.build_cross_view_inputs(data, virtual_video, seed=config.seed)
    inputs_shared, inputs_posi, inputs_nega = inputs
    inputs_shared["cfg_scale"] = config.cfg_scale
    inputs_shared["seed"] = config.seed
    inputs_nega["negative_prompt"] = config.negative_prompt
    for unit in model.iter_cross_view_units(
        include_noise_initializer=False,
        include_legacy_image_branch=False,
    ):
        inputs = model.pipe.unit_runner(unit, model.pipe, *inputs)
    inputs_shared, inputs_posi, inputs_nega = inputs
    inputs_shared["y"] = y.to(device=device, dtype=dtype)
    inputs_shared["clip_feature"] = clip_feature.to(device=device, dtype=dtype)

    source_latents = model.encode_video_latents_by_view(source_video)
    target_shape = tuple(source_latents[0:1].shape)
    condition_sequence = model.get_cross_view_condition_sequence(
        data, num_frames=int(source_video.shape[2])
    )
    inputs_shared.update(
        model.build_cross_view_source_condition(
            condition_sequence=condition_sequence,
            source_latents=source_latents,
        )
    )
    inputs_shared.update(
        model._build_geometry_aware_inputs_from_video(virtual_video, data=data)
    )

    model.pipe.scheduler.set_timesteps(
        config.num_inference_steps,
        denoising_strength=1.0,
        shift=config.sigma_shift,
    )
    gaussian_noise = model.pipe.generate_noise(
        target_shape,
        seed=config.seed,
        rand_device="cpu",
        device=device,
        torch_dtype=dtype,
    )
    inputs_shared["latents"] = model.build_stage2_3d_noise_prior(
        gaussian_noise,
        inputs_shared.get("scene_tokens"),
        condition_sequence,
        inputs_shared["y"],
        source_view_ids=model.cross_view_source_views,
        target_view_id=model.cross_view_target_view,
    )

    model.pipe.load_models_to_device(model.pipe.in_iteration_models)
    models = {name: getattr(model.pipe, name) for name in model.pipe.in_iteration_models}
    for step, timestep in enumerate(tqdm(model.pipe.scheduler.timesteps, desc="wan")):
        timestep = timestep.unsqueeze(0).to(device=device, dtype=dtype)
        positive = model.pipe.model_fn(
            **models, **inputs_shared, **inputs_posi, timestep=timestep
        )
        if config.cfg_scale == 1.0:
            noise_prediction = positive
        else:
            negative = model.pipe.model_fn(
                **models, **inputs_shared, **inputs_nega, timestep=timestep
            )
            noise_prediction = negative + config.cfg_scale * (positive - negative)
        inputs_shared["latents"] = model.pipe.scheduler.step(
            noise_prediction,
            model.pipe.scheduler.timesteps[step],
            inputs_shared["latents"],
        )

    model.pipe.load_models_to_device(["vae"])
    video = model.pipe.vae.decode(
        inputs_shared["latents"], device=device, tiled=False
    )
    return video.detach().cpu()[:, :, : source_video.shape[2]]


__all__ = ["generate_source_only", "initialize_model", "source_only_config"]
