import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml


_DEFAULT_GROUP_TITLES = {
    "positional arguments",
    "optional arguments",
    "options",
}


class ConfigError(ValueError):
    pass


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"YAML config not found: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.load(handle, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML config {config_path}: {error}") from error
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ConfigError("YAML config root must be a mapping.")
    return config


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a mapping from a JSON or YAML configuration file."""
    config_path = Path(path)
    suffix = config_path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return load_yaml_config(config_path)
    if suffix != ".json":
        raise ConfigError(
            f"Unsupported config format {suffix or '<none>'!r}: {config_path}. "
            "Use a .json, .yaml, or .yml file."
        )
    if not config_path.is_file():
        raise ConfigError(f"JSON config not found: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    except json.JSONDecodeError as error:
        raise ConfigError(f"Invalid JSON config {config_path}: {error}") from error
    if not isinstance(config, dict):
        raise ConfigError("Config root must be a mapping.")
    return config


def flatten_grouped_config(config: dict[str, Any]) -> dict[str, Any]:
    """Flatten parser-grouped configs while also accepting a flat mapping."""
    merged: dict[str, Any] = {}
    for name, value in config.items():
        values = value.items() if isinstance(value, dict) else ((name, value),)
        for field, field_value in values:
            if field in merged:
                raise ConfigError(
                    f"Config field {field!r} is defined more than once."
                )
            merged[field] = field_value
    return merged


def add_checkpoint_config_argument(
    parser: argparse.ArgumentParser,
    *,
    default: str | None = None,
    required: bool = False,
) -> None:
    """Add the preferred inference config flag and its legacy JSON alias."""
    parser.add_argument(
        "--config",
        "--config_json",
        dest="config_json",
        default=default,
        required=required,
        metavar="PATH",
        help=(
            "Path to the checkpoint YAML or JSON config. "
            "--config_json is retained as a legacy alias."
        ),
    )


def _parser_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    return {
        action.dest: action
        for action in parser._actions
        if action.dest not in {"help", argparse.SUPPRESS}
    }


def _parser_group_names(parser: argparse.ArgumentParser) -> set[str]:
    return {
        group.title
        for group in parser._action_groups
        if group.title not in _DEFAULT_GROUP_TITLES
    }


def flatten_yaml_config(
    config: dict[str, Any],
    parser: argparse.ArgumentParser,
) -> dict[str, Any]:
    actions = _parser_actions(parser)
    group_names = _parser_group_names(parser) | {"other"}
    flattened: dict[str, Any] = {}

    def add_value(name: str, value: Any, source: str) -> None:
        if name not in actions:
            raise ConfigError(f"Unknown config field {name!r} in {source}.")
        if name == "config":
            raise ConfigError("The YAML file cannot set the `config` field.")
        if name in flattened:
            raise ConfigError(f"Config field {name!r} is defined more than once.")
        flattened[name] = value

    for name, value in config.items():
        if not isinstance(name, str):
            raise ConfigError(f"Config keys must be strings, got {name!r}.")
        if name in actions:
            add_value(name, value, "the YAML root")
            continue
        if name not in group_names:
            raise ConfigError(f"Unknown config group or field: {name!r}")
        if not isinstance(value, dict):
            raise ConfigError(f"Config group {name!r} must be a mapping.")
        for field, field_value in value.items():
            if not isinstance(field, str):
                raise ConfigError(
                    f"Config keys in group {name!r} must be strings, got {field!r}."
                )
            add_value(field, field_value, f"group {name!r}")
    return flattened


def _convert_yaml_value(action: argparse.Action, value: Any) -> Any:
    if value is None:
        if action.default is None:
            return None
        raise ConfigError(f"Config field {action.dest!r} cannot be null.")
    boolean_actions = (
        argparse.BooleanOptionalAction,
        argparse._StoreTrueAction,
        argparse._StoreFalseAction,
    )
    if isinstance(action, boolean_actions):
        if not isinstance(value, bool):
            raise ConfigError(f"Config field {action.dest!r} must be a boolean.")
        converted = value
    elif action.type is None:
        if isinstance(value, (dict, list, tuple, set)):
            raise ConfigError(f"Config field {action.dest!r} must be a scalar.")
        converted = value
    elif action.type is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"Config field {action.dest!r} must be an integer.")
        converted = value
    elif action.type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"Config field {action.dest!r} must be numeric.")
        converted = float(value)
    else:
        if isinstance(value, (dict, list, tuple, set)):
            raise ConfigError(f"Config field {action.dest!r} must be a scalar.")
        if action.type is str and not isinstance(value, str):
            raise ConfigError(
                f"Config field {action.dest!r} must be quoted as a string."
            )
        try:
            converted = action.type(value)
        except (TypeError, ValueError) as error:
            raise ConfigError(
                f"Invalid value for config field {action.dest!r}: {value!r}"
            ) from error
    if action.choices is not None and converted not in action.choices:
        choices = ", ".join(map(str, action.choices))
        raise ConfigError(
            f"Invalid value for config field {action.dest!r}: {converted!r}; "
            f"choose from {choices}."
        )
    return converted


def parse_args_with_config(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    required_fields: Sequence[str] = (),
):
    argv = list(sys.argv[1:] if argv is None else argv)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=None)
    config_args, _ = config_parser.parse_known_args(argv)

    actions = _parser_actions(parser)
    original_action_defaults = {
        name: action.default for name, action in actions.items()
    }
    original_parser_defaults = parser._defaults.copy()

    if config_args.config:
        try:
            raw_config = load_yaml_config(config_args.config)
            flattened = flatten_yaml_config(raw_config, parser)
            defaults = {
                name: _convert_yaml_value(actions[name], value)
                for name, value in flattened.items()
            }
            parser.set_defaults(**defaults)
        except (ConfigError, OSError) as error:
            parser.error(str(error))

    try:
        args = parser.parse_args(argv)
    finally:
        for name, default in original_action_defaults.items():
            actions[name].default = default
        parser._defaults = original_parser_defaults
    for field in required_fields:
        if getattr(args, field, None) in (None, ""):
            parser.error(
                f"--{field} is required either on the command line or in --config."
            )
    return args
