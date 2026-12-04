from __future__ import annotations

from typing import Iterable

import torch


SOURCE_CORE_ROLE = "source_core"
SOURCE_ROUTER_ROLE = "source_router"
BACKBONE_ROLE = "backbone"
SCHEDULE_ROLES = (SOURCE_CORE_ROLE, SOURCE_ROUTER_ROLE, BACKBONE_ROLE)


def source_memory_schedule_enabled(args) -> bool:
    warmup_steps = int(getattr(args, "source_memory_warmup_steps", 0))
    if warmup_steps < 0:
        raise ValueError(
            f"source_memory_warmup_steps must be non-negative, got {warmup_steps}."
        )
    return warmup_steps > 0


def _resolve_learning_rate(args, name: str, fallback: float) -> float:
    value = getattr(args, name, None)
    value = fallback if value is None else float(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return value


def _source_schedule_values(args, learning_rate: float) -> dict[str, float | int]:
    warmup_steps = int(getattr(args, "source_memory_warmup_steps", 0))
    if warmup_steps < 0:
        raise ValueError(
            f"source_memory_warmup_steps must be non-negative, got {warmup_steps}."
        )
    source_lr = _resolve_learning_rate(
        args,
        "source_memory_learning_rate",
        learning_rate,
    )
    dit_lr = _resolve_learning_rate(
        args,
        "source_memory_dit_learning_rate",
        learning_rate * 0.1,
    )
    router_lr = _resolve_learning_rate(
        args,
        "source_memory_router_learning_rate",
        dit_lr,
    )
    warmup_alpha = float(getattr(args, "source_memory_warmup_alpha", 0.1))
    min_alpha = float(getattr(args, "source_memory_router_min_alpha", 0.05))
    if not 0.0 <= min_alpha < warmup_alpha < 1.0:
        raise ValueError(
            "Expected 0 <= source_memory_router_min_alpha < "
            "source_memory_warmup_alpha < 1, got "
            f"min_alpha={min_alpha}, warmup_alpha={warmup_alpha}."
        )
    return {
        "warmup_steps": warmup_steps,
        "source_lr": source_lr,
        "dit_lr": dit_lr,
        "router_lr": router_lr,
        "warmup_alpha": warmup_alpha,
        "min_alpha": min_alpha,
    }


def _get_source_memory_dit(model):
    pipe = getattr(model, "pipe", None)
    dit = getattr(pipe, "dit", None)
    if dit is None or not hasattr(dit, "set_source_router_fixed_alpha"):
        raise ValueError(
            "The source-memory automatic schedule requires an enabled WAN DiT "
            "with independent temporal source attention."
        )
    return dit


def _parameter_role(name: str) -> str:
    if ".source_router." in name:
        return SOURCE_ROUTER_ROLE
    if any(
        marker in name
        for marker in (
            ".source_cross_attn.",
            ".source_norm.",
            "source_video_projector.",
        )
    ):
        return SOURCE_CORE_ROLE
    return BACKBONE_ROLE


def build_source_memory_optimizer_groups(
    model,
    args,
    learning_rate: float,
    weight_decay: float,
) -> list[dict]:
    values = _source_schedule_values(args, learning_rate)
    if values["warmup_steps"] <= 0:
        raise ValueError("Source-memory schedule is disabled.")
    if getattr(args, "cross_view_source_injection_mode", None) != "temporal_local":
        raise ValueError(
            "source_memory_warmup_steps requires "
            "cross_view_source_injection_mode=temporal_local."
        )

    dit = _get_source_memory_dit(model)
    dit.set_source_router_min_alpha(values["min_alpha"])
    dit.reset_source_routers(values["warmup_alpha"])
    dit.set_source_router_fixed_alpha(values["warmup_alpha"])
    dit.set_source_memory_context_normalization(True)
    initialized_outputs = dit.initialize_zero_source_outputs_from_base(scale=0.01)
    setattr(model, "source_memory_initialized_output_blocks", initialized_outputs)

    parameters_by_role = {role: [] for role in SCHEDULE_ROLES}
    parameter_ids = set()
    expected_parameter_ids = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        if parameter_id in parameter_ids:
            raise RuntimeError(f"Parameter {name!r} was assigned more than once.")
        parameter_ids.add(parameter_id)
        expected_parameter_ids.add(parameter_id)
        parameters_by_role[_parameter_role(name)].append(parameter)

    for role in SCHEDULE_ROLES:
        if not parameters_by_role[role]:
            raise ValueError(
                f"Source-memory schedule parameter group {role!r} is empty."
            )
    grouped_parameter_ids = {
        id(parameter)
        for parameters in parameters_by_role.values()
        for parameter in parameters
    }
    if grouped_parameter_ids != expected_parameter_ids:
        raise RuntimeError("Source-memory optimizer groups do not cover all parameters.")

    joint_lrs = {
        SOURCE_CORE_ROLE: values["source_lr"],
        SOURCE_ROUTER_ROLE: values["router_lr"],
        BACKBONE_ROLE: values["dit_lr"],
    }
    warmup_lrs = {
        SOURCE_CORE_ROLE: values["source_lr"],
        SOURCE_ROUTER_ROLE: 0.0,
        BACKBONE_ROLE: 0.0,
    }
    groups = []
    for role in SCHEDULE_ROLES:
        groups.append(
            {
                "params": parameters_by_role[role],
                "lr": warmup_lrs[role],
                "weight_decay": 0.0 if role == SOURCE_ROUTER_ROLE else weight_decay,
                "name": role,
                "source_schedule_role": role,
                "warmup_lr": warmup_lrs[role],
                "joint_lr": joint_lrs[role],
            }
        )
    return groups


def apply_source_memory_schedule(
    model,
    optimizer,
    args,
    optimizer_step: int,
) -> str:
    warmup_steps = int(getattr(args, "source_memory_warmup_steps", 0))
    warmup_alpha = float(getattr(args, "source_memory_warmup_alpha", 0.1))
    phase = "warmup" if int(optimizer_step) < warmup_steps else "joint"
    for group in optimizer.param_groups:
        if "source_schedule_role" not in group:
            continue
        group["lr"] = group["warmup_lr"] if phase == "warmup" else group["joint_lr"]

    dit = _get_source_memory_dit(model)
    dit.set_source_router_fixed_alpha(warmup_alpha if phase == "warmup" else None)
    setattr(model, "source_memory_schedule_phase", phase)
    setattr(model, "source_memory_optimizer_step", int(optimizer_step))
    return phase


def clear_inactive_source_memory_grads(optimizer, phase: str):
    if phase != "warmup":
        return
    for group in optimizer.param_groups:
        role = group.get("source_schedule_role")
        if role in (SOURCE_ROUTER_ROLE, BACKBONE_ROLE):
            for parameter in group["params"]:
                parameter.grad = None


def active_source_memory_parameters(optimizer, phase: str) -> Iterable[torch.nn.Parameter]:
    for group in optimizer.param_groups:
        role = group.get("source_schedule_role")
        if phase == "warmup" and role != SOURCE_CORE_ROLE:
            continue
        if float(group["lr"]) <= 0.0:
            continue
        for parameter in group["params"]:
            if parameter.grad is not None:
                yield parameter


def source_memory_schedule_metrics(optimizer, phase: str, optimizer_step: int) -> dict:
    metrics = {
        "source_memory_phase": 0 if phase == "warmup" else 1,
        "source_memory_optimizer_step": int(optimizer_step),
    }
    for group in optimizer.param_groups:
        name = group.get("name")
        if name:
            metrics[f"learning_rate/{name}"] = float(group["lr"])
    return metrics
