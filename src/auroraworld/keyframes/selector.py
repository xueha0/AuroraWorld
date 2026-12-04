from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from auroraworld.contracts import PAPER_ANCHOR_SLOTS

from .config import SelectionConfig


EPS = 1e-8


@dataclass(frozen=True)
class ActionSignals:
    translation_raw: np.ndarray
    rotation_raw: np.ndarray
    gripper_raw: np.ndarray
    translation: np.ndarray
    rotation: np.ndarray
    gripper: np.ndarray
    motion: np.ndarray
    view_delta: np.ndarray
    settledness: np.ndarray
    anchor_quality: np.ndarray


@dataclass(frozen=True)
class SelectionResult:
    scores: np.ndarray
    selected: tuple[int, ...]
    anchor_frames: tuple[int, ...]
    signals: ActionSignals


def normalize_01(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Robust per-clip normalization used by the original implementation."""

    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=np.float32)
    lo = float(np.nanpercentile(values[finite], 5))
    hi = float(np.nanpercentile(values[finite], 95))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < eps:
        lo = float(np.nanmin(values[finite]))
        hi = float(np.nanmax(values[finite]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < eps:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo + eps), 0.0, 1.0).astype(np.float32)


def _smooth_signal(signal: np.ndarray, window: int) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    window = max(1, int(window))
    if window <= 1 or signal.size <= 2:
        return signal
    kernel = np.ones((window,), dtype=np.float32) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(signal, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def _normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    if np.any(norms <= EPS):
        raise ValueError("quat_wxyz contains a zero-norm quaternion")
    return (quaternions / norms).astype(np.float32)


def _quat_geodesic_speed(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = _normalize_quaternions(np.asarray(quat_wxyz, dtype=np.float32))
    dots = np.sum(quat[1:] * quat[:-1], axis=1)
    dots = np.clip(np.abs(dots), 0.0, 1.0)
    angles = 2.0 * np.arccos(dots)
    return np.concatenate([[0.0], angles.astype(np.float32)]).astype(np.float32)


def _quat_pair_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    q0 = np.asarray(q0, dtype=np.float32)
    q1 = np.asarray(q1, dtype=np.float32)
    q0 = q0 / max(float(np.linalg.norm(q0)), EPS)
    q1 = q1 / max(float(np.linalg.norm(q1)), EPS)
    dot = float(np.clip(abs(float(np.dot(q0, q1))), 0.0, 1.0))
    return float(2.0 * np.arccos(dot))


def _validate_action_state(
    action_state: Mapping[str, np.ndarray],
    config: SelectionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = {"position", "quat_wxyz", "gripper"}
    missing = required.difference(action_state)
    if missing:
        raise ValueError(f"action_state is missing keys: {sorted(missing)}")

    position = np.asarray(action_state["position"], dtype=np.float32)
    quaternion = np.asarray(action_state["quat_wxyz"], dtype=np.float32)
    gripper = np.asarray(action_state["gripper"], dtype=np.float32).reshape(-1)
    expected = config.num_frames
    if position.shape != (expected, 3):
        raise ValueError(f"position must have shape ({expected}, 3), got {position.shape}")
    if quaternion.shape != (expected, 4):
        raise ValueError(f"quat_wxyz must have shape ({expected}, 4), got {quaternion.shape}")
    if gripper.shape != (expected,):
        raise ValueError(f"gripper must have shape ({expected},), got {gripper.shape}")
    if not all(np.isfinite(values).all() for values in (position, quaternion, gripper)):
        raise ValueError("action_state contains non-finite values")
    # Preserve the original implementation's operation order: each quaternion
    # distance helper normalizes its own operands.
    if np.any(np.linalg.norm(quaternion, axis=1) <= EPS):
        raise ValueError("quat_wxyz contains a zero-norm quaternion")
    return position, quaternion, gripper


def compute_signals(
    action_state: Mapping[str, np.ndarray],
    config: SelectionConfig | None = None,
) -> ActionSignals:
    """Compute the unchanged view-delta score components from the research code."""

    config = config or SelectionConfig()
    position, quaternion, gripper = _validate_action_state(action_state, config)

    translation = np.concatenate(
        [[0.0], np.linalg.norm(np.diff(position, axis=0), axis=1)]
    ).astype(np.float32)
    rotation = _quat_geodesic_speed(quaternion)
    gripper_delta = np.concatenate([[0.0], np.abs(np.diff(gripper))]).astype(np.float32)
    translation_s = _smooth_signal(translation, config.action_smooth_window)
    rotation_s = _smooth_signal(rotation, config.action_smooth_window)
    gripper_s = _smooth_signal(gripper_delta, config.action_smooth_window)
    translation_n = normalize_01(translation_s)
    rotation_n = normalize_01(rotation_s)
    gripper_n = normalize_01(gripper_s)
    motion = normalize_01(
        config.translation_motion_weight * translation_n
        + config.rotation_motion_weight * rotation_n
    )

    view_delta_raw = np.zeros((config.num_frames,), dtype=np.float32)
    for frame in range(config.num_frames):
        previous = max(0, frame - config.view_delta_window)
        translation_delta = float(np.linalg.norm(position[frame] - position[previous]))
        rotation_delta = _quat_pair_angle(quaternion[previous], quaternion[frame])
        view_delta_raw[frame] = (
            translation_delta + config.rotation_displacement_weight * rotation_delta
        )
    view_delta = normalize_01(view_delta_raw)

    local_motion = np.zeros((config.num_frames,), dtype=np.float32)
    for frame in range(config.num_frames):
        end = min(config.num_frames, frame + config.future_motion_window)
        local_motion[frame] = float(np.mean(motion[frame:end]))
    settledness = 1.0 - normalize_01(local_motion)
    anchor_quality = normalize_01(view_delta * settledness)
    return ActionSignals(
        translation_raw=translation_s.astype(np.float32),
        rotation_raw=rotation_s.astype(np.float32),
        gripper_raw=gripper_s.astype(np.float32),
        translation=translation_n.astype(np.float32),
        rotation=rotation_n.astype(np.float32),
        gripper=gripper_n.astype(np.float32),
        motion=motion.astype(np.float32),
        view_delta=view_delta.astype(np.float32),
        settledness=settledness.astype(np.float32),
        anchor_quality=anchor_quality.astype(np.float32),
    )


def _effective_window(valid_frames: int, config: SelectionConfig) -> tuple[int, int]:
    physical_start = 1
    physical_end = min(int(valid_frames) - 2, config.num_frames - 2)
    start = max(physical_start, int(config.candidate_start))
    end = min(config.candidate_end, physical_end)
    return start, end


def _temporal_nms(
    scores: np.ndarray,
    k: int,
    min_gap: int,
    valid_start: int,
    valid_end: int,
) -> tuple[int, ...]:
    scores = np.asarray(scores, dtype=np.float32).copy()
    mask = np.zeros((scores.shape[0],), dtype=bool)
    lo = max(0, int(valid_start))
    hi = min(scores.shape[0], int(valid_end) + 1)
    if hi > lo:
        mask[lo:hi] = True
    scores[~mask] = -np.inf
    scores[scores <= EPS] = -np.inf

    selected: list[int] = []
    for _ in range(int(k)):
        frame = int(np.argmax(scores))
        if not np.isfinite(scores[frame]):
            break
        selected.append(frame)
        start = max(0, frame - int(min_gap))
        end = min(scores.shape[0], frame + int(min_gap) + 1)
        scores[start:end] = -np.inf
    return tuple(sorted(selected))


def _backfill_keyframes(
    scores: np.ndarray,
    selected: tuple[int, ...],
    k: int,
    valid_start: int,
    valid_end: int,
    valid_frames: int,
) -> tuple[int, ...]:
    """Fill missing NMS slots with temporally diverse valid frames."""

    target = int(k)
    if len(selected) >= target:
        return selected[:target]

    pool_start = max(1, int(valid_start))
    pool_end = min(int(valid_end), int(valid_frames) - 2)
    if pool_end - pool_start + 1 < target:
        pool_start = 1
        pool_end = int(valid_frames) - 2

    chosen = list(dict.fromkeys(int(frame) for frame in selected))
    candidates = [
        frame for frame in range(pool_start, pool_end + 1) if frame not in chosen
    ]
    midpoint = 0.5 * (pool_start + pool_end)
    while len(chosen) < target and candidates:
        if chosen:
            frame = max(
                candidates,
                key=lambda candidate: (
                    min(abs(candidate - existing) for existing in chosen),
                    float(scores[candidate]),
                    -abs(candidate - midpoint),
                    -candidate,
                ),
            )
        else:
            frame = max(
                candidates,
                key=lambda candidate: (
                    float(scores[candidate]),
                    -abs(candidate - midpoint),
                    -candidate,
                ),
            )
        chosen.append(frame)
        candidates.remove(frame)

    return tuple(sorted(chosen))


def _model_anchor_frames(
    selected: tuple[int, ...], config: SelectionConfig
) -> tuple[int, ...]:
    """Place physical events and deterministic fallbacks on the model timeline."""

    events = list(selected)
    fallback_slots = [
        frame
        for frame in PAPER_ANCHOR_SLOTS[1:-1]
        if 0 < frame < config.num_frames - 1
    ]
    fallback_slots.extend(range(1, config.num_frames - 1))
    for frame in fallback_slots:
        if len(events) >= config.k:
            break
        if frame not in events:
            events.append(frame)
    if len(events) != config.k:
        raise ValueError(
            f"Cannot construct {config.k} unique event slots for {config.num_frames} frames"
        )
    return tuple(sorted((0, *events, config.num_frames - 1)))


def select_keyframes(
    action_state: Mapping[str, np.ndarray],
    valid_frames: int,
    config: SelectionConfig | None = None,
) -> SelectionResult:
    """Select physical events and return one unified model-timeline anchor set."""

    config = config or SelectionConfig()
    valid_frames = int(valid_frames)
    if not 1 <= valid_frames <= config.num_frames:
        raise ValueError(f"valid_frames must be between 1 and {config.num_frames}")

    signals = compute_signals(action_state, config)
    valid_start, valid_end = _effective_window(valid_frames, config)
    scores = signals.anchor_quality.astype(np.float32).copy()
    valid_mask = np.zeros_like(scores, dtype=np.float32)
    valid_mask[valid_start : valid_end + 1] = 1.0
    scores = normalize_01(scores * valid_mask)
    selected = _temporal_nms(
        scores,
        config.k,
        config.min_gap,
        valid_start,
        valid_end,
    )
    selected = _backfill_keyframes(
        scores,
        selected,
        config.k,
        valid_start,
        valid_end,
        valid_frames,
    )
    anchor_frames = _model_anchor_frames(selected, config)
    return SelectionResult(
        scores=scores,
        selected=selected,
        anchor_frames=anchor_frames,
        signals=signals,
    )
