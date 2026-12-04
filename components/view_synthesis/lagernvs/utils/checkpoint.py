# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from lagernvs.utils import misc


def resolve_checkpoint_path(path):
    """Resolve a checkpoint path, downloading from HuggingFace if needed.

    Supports:
    - Local file paths (returned as-is)
    - HuggingFace: "hf://org/repo/filename.pt" -> auto-downloads and caches
    - manifold:// paths (returned as-is, internal only)
    """
    if path.startswith("hf://"):
        parts = path[len("hf://") :].split("/", 2)
        repo_id = f"{parts[0]}/{parts[1]}"
        filename = parts[2] if len(parts) > 2 else "model.pt"
        return hf_hub_download(repo_id, filename=filename)
    return path


def _load_model_from_checkpoint(checkpoint, model, strict):
    """Load model weights from a checkpoint dict."""
    model_dict = checkpoint["model"]
    if hasattr(model, "module"):
        return model.module.load_state_dict(model_dict, strict=strict)
    return model.load_state_dict(model_dict, strict=strict)


def _torch_load_checkpoint(path):
    """Load checkpoints with full pickle support.

    PyTorch 2.6+ defaults torch.load(..., weights_only=True), which breaks our
    training checkpoints because they store optimizer/scheduler state and cfg
    metadata in addition to the model weights.
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def _get_checkpoint_cfg(cfg):
    checkpoint_cfg = cfg.get("checkpoint", None)
    if checkpoint_cfg is None:
        return {}
    return checkpoint_cfg


def _get_explicit_checkpoint_path(cfg):
    checkpoint_cfg = _get_checkpoint_cfg(cfg)
    return checkpoint_cfg.get("path", cfg.get("checkpoint_path", None))


def _get_local_resume_policy(checkpoint_cfg, model_only, reset_iter):
    """Separate local recovery from explicit fine-tuning initialization policy."""
    return (
        checkpoint_cfg.get("local_resume_full_state", not model_only),
        checkpoint_cfg.get("local_resume_reset_iter", reset_iter),
    )


def _validate_partial_load(
    load_result,
    allowed_missing_prefixes,
    allowed_unexpected_prefixes=(),
):
    unexpected_keys = list(load_result.unexpected_keys)
    missing_keys = list(load_result.missing_keys)

    invalid_unexpected = [
        key
        for key in unexpected_keys
        if not any(key.startswith(prefix) for prefix in allowed_unexpected_prefixes)
    ]
    if invalid_unexpected:
        raise RuntimeError(
            "Unexpected keys while partially loading checkpoint: "
            + ", ".join(invalid_unexpected)
        )

    invalid_missing = [
        key
        for key in missing_keys
        if not any(key.startswith(prefix) for prefix in allowed_missing_prefixes)
    ]
    if invalid_missing:
        raise RuntimeError(
            "Checkpoint is missing unexpected parameters: "
            + ", ".join(invalid_missing)
        )
    return missing_keys, unexpected_keys


def save_checkpoint(cfg, model, optimizer, scheduler, iter_idx, only_latest=False):
    """
    Save a checkpoint of the training state.

    Args:
        cfg: Configuration object
        model: Model to save
        optimizer: Optimizer to save
        scheduler: Learning rate scheduler to save
        iter_idx: Current iteration index
    """
    checkpoint_dir = os.path.join(cfg.log_dir, "checkpoints")
    misc.makedirs(checkpoint_dir, exist_ok=True)
    sync_distributed = getattr(cfg, "distributed", False) and misc.is_dist_avail_and_initialized()

    if sync_distributed:
        # Keep ranks aligned during checkpoint I/O so non-main ranks do not
        # enter the next forward pass while rank 0 is still writing to disk.
        torch.distributed.barrier()

    # Get model state dict (handle DistributedDataParallel wrapper)
    if hasattr(model, "module"):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    checkpoint = {
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "iter_idx": iter_idx,
        "cfg": OmegaConf.to_container(cfg, resolve=True),
    }
    if not only_latest:
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iter_idx:07d}.pt")
        misc.save_on_master(iter_idx, checkpoint, checkpoint_path)
        if misc.is_main_process():
            print(f"Saved checkpoint at iteration {iter_idx} to {checkpoint_path}")

    # Save a "latest" checkpoint for easy resuming
    latest_path = os.path.join(checkpoint_dir, "checkpoint_latest.pt")
    misc.save_on_master(iter_idx, checkpoint, latest_path)
    if misc.is_main_process():
        print(f"Saved latest checkpoint at iteration {iter_idx} to {latest_path}")

    if sync_distributed:
        torch.distributed.barrier()


def load_checkpoint(
    cfg,
    model,
    optimizer,
    scheduler,
    test_only=False,
    strict=True,
):
    """
    Load a checkpoint if it exists.

    Priority order:
    1. cfg.checkpoint_path (explicit path, supports hf:// for HuggingFace)
    2. Local checkpoint_latest.pt in log_dir (for preemption recovery)
    3. Start from scratch

    Supports both full checkpoints (with optimizer/scheduler/iter_idx) and
    weights-only checkpoints (just {"model": state_dict}).

    Args:
        cfg: Configuration object
        model: Model to load weights into
        optimizer: Optimizer to load state into
        scheduler: Learning rate scheduler to load state into

    Returns:
        start_iter: Iteration to start from
    """
    # Default starting iteration
    start_iter = 0
    checkpoint_cfg = _get_checkpoint_cfg(cfg)
    load_policy = checkpoint_cfg.get("load_policy", "resume_strict")
    allow_partial_load = checkpoint_cfg.get("allow_partial_load", False)
    allowed_missing_prefixes = checkpoint_cfg.get("allowed_missing_prefixes", [])
    allowed_unexpected_prefixes = checkpoint_cfg.get(
        "allowed_unexpected_prefixes", []
    )
    model_only = checkpoint_cfg.get("model_only", False)
    reset_iter = checkpoint_cfg.get("reset_iter", False)
    local_resume_full_state, local_resume_reset_iter = _get_local_resume_policy(
        checkpoint_cfg,
        model_only,
        reset_iter,
    )

    checkpoint_dir = os.path.join(cfg.log_dir, "checkpoints")
    latest_path = os.path.join(checkpoint_dir, "checkpoint_latest.pt")
    prefer_local_resume = checkpoint_cfg.get("prefer_local_resume", True)
    loaded_from_local = False

    if os.path.exists(latest_path) and prefer_local_resume:
        checkpoint = _torch_load_checkpoint(latest_path)
        _load_model_from_checkpoint(checkpoint, model, strict)
        loaded_from_local = True

        if not test_only and local_resume_full_state:
            if "optimizer" in checkpoint and optimizer is not None:
                optimizer.load_state_dict(checkpoint["optimizer"])
            if "scheduler" in checkpoint and scheduler is not None:
                scheduler.load_state_dict(checkpoint["scheduler"])

        start_iter = (
            0
            if local_resume_reset_iter
            else checkpoint.get("iter_idx", -1) + 1
        )

        if misc.is_main_process():
            print(
                f"Resuming from checkpoint loaded from {latest_path} at iteration {start_iter}"
            )
    # Priority 2: Explicit checkpoint path (e.g., from release configs with hf:// paths)
    explicit_path = _get_explicit_checkpoint_path(cfg)
    if not loaded_from_local and explicit_path is not None:
        resolved_path = resolve_checkpoint_path(explicit_path)
        if misc.is_main_process():
            print(f"Loading checkpoint from {explicit_path}")

        checkpoint = _torch_load_checkpoint(resolved_path)
        if load_policy == "compat_finetune":
            load_result = _load_model_from_checkpoint(checkpoint, model, strict=False)
            if allow_partial_load:
                missing_keys, unexpected_keys = _validate_partial_load(
                    load_result,
                    allowed_missing_prefixes=allowed_missing_prefixes,
                    allowed_unexpected_prefixes=allowed_unexpected_prefixes,
                )
                if misc.is_main_process() and len(missing_keys) > 0:
                    print(
                        "Allowed missing keys while loading checkpoint: "
                        + ", ".join(missing_keys)
                    )
                if misc.is_main_process() and len(unexpected_keys) > 0:
                    print(
                        "Allowed unexpected keys while loading checkpoint: "
                        + ", ".join(unexpected_keys)
                    )
            start_iter = 0 if reset_iter else checkpoint.get("iter_idx", -1) + 1
        else:
            _load_model_from_checkpoint(checkpoint, model, strict)
            start_iter = checkpoint.get("iter_idx", -1) + 1

        if misc.is_main_process():
            print(f"Successfully loaded checkpoint from {explicit_path}")

    elif not loaded_from_local:
        if os.path.exists(latest_path):
            # Priority 3: Load local checkpoint when no explicit path was given
            checkpoint = _torch_load_checkpoint(latest_path)
            _load_model_from_checkpoint(checkpoint, model, strict)

            if not test_only and local_resume_full_state:
                if "optimizer" in checkpoint and optimizer is not None:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                if "scheduler" in checkpoint and scheduler is not None:
                    scheduler.load_state_dict(checkpoint["scheduler"])

            start_iter = (
                0
                if local_resume_reset_iter
                else checkpoint.get("iter_idx", -1) + 1
            )

            if misc.is_main_process():
                print(
                    f"Resuming from checkpoint loaded from {latest_path} at iteration {start_iter}"
                )
        else:
            if misc.is_main_process():
                print("No checkpoint found, starting from scratch")

    # Make sure all processes are in sync
    if cfg.distributed:
        torch.distributed.barrier()

    return start_iter
