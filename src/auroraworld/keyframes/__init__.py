"""Source-driven robot event keyframe selection."""

__version__ = "0.1.0"
"""Motion-stabilized event keyframe selection for AuroraWorld."""

from .config import SelectionConfig
from .selector import ActionSignals, SelectionResult, compute_signals, select_keyframes

__all__ = [
    "ActionSignals",
    "SelectionConfig",
    "SelectionResult",
    "compute_signals",
    "select_keyframes",
]
