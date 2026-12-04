"""Public data contracts shared by AuroraWorld components."""

from .anchors import (
    ANCHOR_METHOD,
    MODEL_FRAMES,
    PAPER_ANCHOR_SLOTS,
    SCHEMA_VERSION,
    anchor_signature,
    clip_cache_relative_path,
    effective_source_frame,
    ensure_clip_identity,
    manifest_relative_path,
    resolve_manifest_path,
    validate_anchor_frames,
    validate_clip_row,
)

__all__ = [
    "ANCHOR_METHOD",
    "MODEL_FRAMES",
    "PAPER_ANCHOR_SLOTS",
    "SCHEMA_VERSION",
    "anchor_signature",
    "clip_cache_relative_path",
    "effective_source_frame",
    "ensure_clip_identity",
    "manifest_relative_path",
    "resolve_manifest_path",
    "validate_anchor_frames",
    "validate_clip_row",
]
