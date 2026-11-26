import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from collections import OrderedDict

class CachedGalaxyDataset(Dataset):

    """Lazy-loading dataset for cached galaxy graphs."""

    def __init__(self, cache_dir, max_cached_batches=1):

        self.cache_dir = Path(cache_dir)
        config_path = self.cache_dir / "config.json"

        if not config_path.exists():
            raise FileNotFoundError(
                f"Cache configuration not found: {config_path}"
            )

        with config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)

        self.galaxy_count = config["galaxy_count"]
        self.batch_size = config["batch_size"]
        self.batch_count = (
            self.galaxy_count + self.batch_size - 1
        ) // self.batch_size

        # Ellenőrizzük, hogy minden batch-fájl létezik
        for batch_id in range(self.batch_count):
            path = self._batch_path(batch_id)
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing cache batch: {path}"
                )

        # Az utoljára betöltött batch gyorsítótárazása
        self._cached_batch_id = None
        self._cached_graphs = None

        if max_cached_batches <= 0:
            raise ValueError("max_cached_batches must be positive")

        self.max_cached_batches = max_cached_batches
        self._batch_cache = OrderedDict()
        self._cache_load_count = 0
        self._cache_hit_count = 0

    def _batch_path(self, batch_id):
        return (
            self.cache_dir
            / f"batch_{batch_id:05d}.pt"
        )

    def __len__(self):
        return self.galaxy_count

    def __getitem__(self, index):

        if not 0 <= index < self.galaxy_count:
            raise IndexError(f"Galaxy index out of range: {index}")

        batch_id = index // self.batch_size
        local_index = index % self.batch_size

        if batch_id in self._batch_cache:
            # Cache hit
            self._cache_hit_count += 1
            # A batch a legutóbb használt lesz
            self._batch_cache.move_to_end(batch_id)

        else:
            # Cache miss
            graphs = torch.load(
                self._batch_path(batch_id), weights_only=False, map_location="cpu"
            )
            self._cache_load_count += 1
            self._batch_cache[batch_id] = graphs

            # A legrégebben használt batch eltávolítása
            if len(self._batch_cache) > self.max_cached_batches:
                self._batch_cache.popitem(last=False)

        return self._batch_cache[batch_id][local_index]

    @property
    def cache_load_count(self):
        """Return the number of cache batch loads."""
        return self._cache_load_count

    @property
    def cache_hit_count(self):
        """Return the number of cache hits."""
        return self._cache_hit_count

    @property
    def cached_batch_ids(self):
        """Return cached batch IDs in LRU order."""
        return tuple(self._batch_cache.keys())
