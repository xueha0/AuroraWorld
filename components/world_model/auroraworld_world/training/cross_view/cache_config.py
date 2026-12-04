import json
from pathlib import Path
from typing import Mapping

from .anchors import (
    BASE_CACHE_FORMAT_VERSION,
    AnchorConditionCache,
    cache_config_digest,
)
from .model_assets import validate_model_asset_sha256


def parse_cross_view_source_views(value) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        items = [item.strip() for item in str(value).split(",") if item.strip()]
    if len(items) == 0:
        raise ValueError("Expected at least one source view index.")
    return tuple(int(item) for item in items)


def normalize_module_specs(modules) -> list[str]:
    return [str(item).strip().lower() for item in modules if str(item).strip()]


def load_cross_view_cache_config(cache_root: str) -> dict:
    config_path = Path(cache_root) / "cache_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Cache config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Cache config must be a JSON object: {config_path}")
    return config


def validate_cross_view_cache_config(
    cache_config: dict,
    args,
    modules,
    runtime_asset_sha256: Mapping[str, str],
) -> None:
    if not isinstance(cache_config, dict):
        raise TypeError("`cache_config` must be a dict.")
    if cache_config.get("cache_format_version") != BASE_CACHE_FORMAT_VERSION:
        raise ValueError(
            f"Stage2 requires selection-independent base cache format "
            f"{BASE_CACHE_FORMAT_VERSION}; got "
            f"{cache_config.get('cache_format_version')!r}."
        )
    if cache_config.get("selection_independent") is not True:
        raise ValueError("Base cache must declare selection_independent=true.")
    validate_model_asset_sha256(
        cache_config,
        runtime_asset_sha256,
        context="Base cache config",
    )
    condition_root = getattr(args, "anchor_condition_cache_path", None)
    if condition_root not in (None, ""):
        condition_config = AnchorConditionCache(condition_root).config
        validate_model_asset_sha256(
            condition_config,
            runtime_asset_sha256,
            context="Anchor condition cache config",
        )
        actual_digest = cache_config_digest(cache_config)
        if condition_config["base_cache_digest"] != actual_digest:
            raise ValueError(
                "Anchor condition cache was built from a different base cache: "
                f"expected digest {actual_digest!r}, got "
                f"{condition_config['base_cache_digest']!r}."
            )

    expected_pairs = (
        ("num_frames", int(args.num_frames)),
        ("num_history_frames", int(args.num_history_frames)),
        ("width", int(args.width)),
        ("resize_mode", str(args.resize_mode)),
        ("cross_view_target_view", int(args.cross_view_target_view)),
        ("cross_view_placeholder_mode", str(args.cross_view_placeholder_mode)),
        ("state_type", args.state_type),
        ("state_loader", str(args.state_loader)),
    )
    for key, expected in expected_pairs:
        actual = cache_config.get(key)
        if actual != expected:
            raise ValueError(
                f"Cached dataset config mismatch for `{key}`: "
                f"expected {expected!r}, got {actual!r}."
            )

    cached_height = cache_config.get("height")
    if cached_height != int(args.height):
        print(
            "[cache] Warning: cached config height "
            f"{cached_height!r} differs from requested height {int(args.height)!r}; "
            "cached tensor shapes will be treated as the source of truth."
        )

    cached_source_views = parse_cross_view_source_views(
        cache_config.get("cross_view_source_views", ())
    )
    expected_source_views = parse_cross_view_source_views(args.cross_view_source_views)
    if cached_source_views != expected_source_views:
        raise ValueError(
            "Cached dataset config mismatch for `cross_view_source_views`: "
            f"expected {expected_source_views}, got {cached_source_views}."
        )

    cached_modules = tuple(
        normalize_module_specs(cache_config.get("load_modules", ()))
    )
    expected_modules = tuple(normalize_module_specs(modules))
    if cached_modules != expected_modules:
        raise ValueError(
            "Cached dataset config mismatch for `load_modules`: "
            f"expected {expected_modules}, got {cached_modules}."
        )

    uses_geometry_sidecar = (
        getattr(args, "geometry_scene_token_source", "cached_zero_cam")
        == "camera_aware_sidecar"
        and getattr(args, "geometry_sidecar_cache_path", None) not in (None, "")
    )
    if (
        getattr(args, "scene_token_checkpoint", None)
        and not cache_config.get("has_scene_tokens", False)
        and not uses_geometry_sidecar
    ):
        raise ValueError(
            "Cached dataset was built without `--scene_token_checkpoint`, "
            "but training requested scene-token conditioning."
        )
