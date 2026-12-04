import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from gr00t.data.schema import DatasetMetadata


class DroidStatePoseIDMCachedDataset(Dataset):
    """Sharded final-tensor cache for state-pose IDM training or inference."""

    def __init__(
        self,
        cache_path: str | Path,
        cache_lru_size: int = 1,
    ):
        self.cache_path = Path(cache_path)
        config_path = self.cache_path / "cache_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"cache_config.json not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as f:
            self.cache_config: dict[str, Any] = json.load(f)
        if self.cache_config.get("cache_format") != "droid_idm_final_tensor_sharded_pt":
            raise ValueError(
                "Unsupported cache format: "
                f"{self.cache_config.get('cache_format')!r}"
            )

        self.shards = sorted(
            self.cache_config["shards"],
            key=lambda item: int(item["start_index"]),
        )
        self.length = int(self.cache_config["num_chunks"])
        self.cache_lru_size = max(1, int(cache_lru_size))
        self._shard_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self.tag = self.cache_config["metadata"]["embodiment_tag"]
        self.metadata = DatasetMetadata.model_validate(self.cache_config["metadata"])

        self._boundaries: list[tuple[int, int, Path]] = []
        expected_start = 0
        for shard in self.shards:
            start = int(shard["start_index"])
            count = int(shard["num_items"])
            path = self.cache_path / shard["path"]
            if start != expected_start:
                raise RuntimeError(
                    f"Cache shards are incomplete at index {expected_start}; next shard starts at {start}."
                )
            if count <= 0 or not path.is_file():
                raise RuntimeError(f"Invalid or missing cache shard: {path}")
            self._boundaries.append((start, start + count, path))
            expected_start = start + count
        if expected_start != self.length:
            raise RuntimeError(
                f"Cache is incomplete: shards cover {expected_start} of {self.length} items."
            )

    def __len__(self) -> int:
        return self.length

    def _locate(self, index: int) -> tuple[int, int]:
        index = int(index)
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        for shard_idx, (start, end, _) in enumerate(self._boundaries):
            if start <= index < end:
                return shard_idx, index - start
        raise IndexError(index)

    def _load_shard(self, shard_idx: int) -> dict[str, Any]:
        shard = self._shard_cache.get(shard_idx)
        if shard is not None:
            self._shard_cache.move_to_end(shard_idx)
            return shard
        path = self._boundaries[shard_idx][2]
        shard = torch.load(path, map_location="cpu")
        self._shard_cache[shard_idx] = shard
        while len(self._shard_cache) > self.cache_lru_size:
            self._shard_cache.popitem(last=False)
        return shard

    @staticmethod
    def _as_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        shard_idx, offset = self._locate(index)
        shard = self._load_shard(shard_idx)
        item = {}
        for key in (
            "images",
            "view_ids",
            "actions",
            "actions_mask",
            "vl_token_ids",
            "sa_token_ids",
            "vl_attn_mask",
            "embodiment_id",
        ):
            if key not in shard:
                continue
            value = self._as_numpy(shard[key][offset])
            if key == "images":
                value = value.astype(np.float32, copy=False)
            item[key] = value
        return item
