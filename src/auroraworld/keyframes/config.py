from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SelectionConfig:
    """Parameters used by the final view-delta selector."""

    num_frames: int = 81
    candidate_start: int = 8
    candidate_end: int = 72
    k: int = 3
    min_gap: int = 12
    action_smooth_window: int = 3
    view_delta_window: int = 8
    future_motion_window: int = 3
    translation_motion_weight: float = 0.50
    rotation_motion_weight: float = 0.50
    rotation_displacement_weight: float = 0.10

    def __post_init__(self) -> None:
        if self.num_frames < 1:
            raise ValueError("num_frames must be positive")
        if not 0 <= self.candidate_start <= self.candidate_end < self.num_frames:
            raise ValueError("candidate range must lie within num_frames")
        if self.k < 0 or self.min_gap < 0:
            raise ValueError("k and min_gap must be non-negative")
        if self.action_smooth_window < 1:
            raise ValueError("action_smooth_window must be positive")
        if self.view_delta_window < 1 or self.future_motion_window < 1:
            raise ValueError("temporal windows must be positive")
        motion_weight = self.translation_motion_weight + self.rotation_motion_weight
        if abs(motion_weight - 1.0) > 1e-6:
            raise ValueError("translation and rotation motion weights must sum to one")
