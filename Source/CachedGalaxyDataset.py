from pathlib import Path

from torch.utils.data import Dataset
from collections import OrderedDict

from Source.GraphCache import load_batch, read_config, require_complete_batches

class CachedGalaxyDataset(Dataset):

    """Lazy-loading dataset for cached galaxy graphs."""

    def __init__(self, cache_dir, max_cached_batches=1, *, expected_fingerprint):
        if max_cached_batches <= 0:
            raise ValueError("max_cached_batches must be positive")
        self.cache_dir = Path(cache_dir)
        self._config = read_config(self.cache_dir, expected_fingerprint)
        self.galaxy_count = self._config["galaxy_count"]
        self.batch_size = self._config["batch_size"]
        self.batch_count = require_complete_batches(self.cache_dir, self._config)
        self.max_cached_batches = max_cached_batches
        self._batch_cache = OrderedDict()
        self._cache_load_count = 0
        self._cache_hit_count = 0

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
            graphs = load_batch(self.cache_dir, self._config, batch_id)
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
