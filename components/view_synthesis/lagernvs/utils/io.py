# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os
from pathlib import Path

import omegaconf
from auroraworld.config import expand_config_text


def _load_config_file(path):
    path = Path(path).expanduser().resolve()
    text = expand_config_text(path.read_text(encoding="utf-8"), source=str(path))
    return omegaconf.OmegaConf.create(text)


def recursive_merge_configs(
    config, default_key="__default__", base_config_path=None, root_path=None
):
    if default_key in config:
        config_path = Path(str(config[default_key])).expanduser()
        if not config_path.is_absolute():
            cwd_candidate = Path.cwd() / config_path
            root_candidate = None if root_path is None else Path(root_path) / config_path
            if cwd_candidate.is_file():
                config_path = cwd_candidate
            elif root_candidate is not None:
                config_path = root_candidate
        default_config = _load_config_file(config_path)
        del config[default_key]
        merged_config = omegaconf.OmegaConf.merge(default_config, config)
        return recursive_merge_configs(
            merged_config, default_key, base_config_path, root_path
        )
    else:
        if base_config_path is not None:
            if root_path is not None:
                base_config_path = os.path.join(root_path, base_config_path)
            default_config = _load_config_file(base_config_path)
            return omegaconf.OmegaConf.merge(default_config, config)
        else:
            return config


def load_config(path, default_key="__default__", base_config_path=None, root_path=None):
    """
    Load an OmegaConf file and recursively merge other configs when __default__ is a key
    Args:
        path (str): Path to the main OmegaConf file.
        default_key (str): Key to recursively load default config form
        base_config_path (str): Path to the base OmegaConf file.
        root_path (str): Absolute path to the root of the config folder.
    Returns:
        omegaconf.DictConfig: The merged configuration.
    """
    if root_path is not None:
        path = os.path.join(root_path, path)
    config = _load_config_file(path)
    config_cli = omegaconf.OmegaConf.from_cli()

    return omegaconf.OmegaConf.merge(
        recursive_merge_configs(config, default_key, base_config_path, root_path),
        config_cli,
    )
