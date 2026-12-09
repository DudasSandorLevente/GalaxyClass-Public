from collections.abc import Callable, Mapping
from copy import deepcopy
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from torch.utils.data import Dataset
from collections import OrderedDict

from source.GraphCache import load_batch, read_config, require_complete_batches

if TYPE_CHECKING:
    from torch_geometric.data import Data


class CacheStats(NamedTuple):
    hits: int
    misses: int
    successful_loads: int
    failed_loads: int

class CachedGalaxyDataset(Dataset):

    """Lazy-loading dataset for cached galaxy graphs."""

    def __init__(self, cache_dir, max_cached_batches=1, *, expected_fingerprint,
                 batch_loader: Callable[[int], list["Data"]] | None = None,
                 copy_samples: bool = False, check_active: Callable[[], None] | None = None,
                 _verified_config: Mapping | None = None):
        if batch_loader is not None:
            if not callable(batch_loader):
                raise TypeError("batch_loader must be callable")
            if isinstance(max_cached_batches, bool) or not isinstance(max_cached_batches, Integral):
                raise TypeError("max_cached_batches must be an integer with a batch loader")
        if max_cached_batches <= 0:
            raise ValueError("max_cached_batches must be positive")
        self.cache_dir = Path(cache_dir)
        if _verified_config is None:
            self._config = read_config(self.cache_dir, expected_fingerprint)
            self.batch_count = require_complete_batches(self.cache_dir, self._config)
        else:
            if batch_loader is None or _verified_config["fingerprint"] != expected_fingerprint:
                raise ValueError("Verified configuration requires a matching fingerprint and batch loader")
            self._config = _verified_config
            size = self._config["batch_size"]
            self.batch_count = (self._config["galaxy_count"] + size - 1) // size
        self.galaxy_count = self._config["galaxy_count"]
        self.batch_size = self._config["batch_size"]
        self.max_cached_batches = max_cached_batches
        self._batch_loader = batch_loader
        self._copy_samples = copy_samples
        self._check_active = check_active
        self._batch_cache = OrderedDict()
        self._cache_load_count = 0
        self._cache_hit_count = 0
        self._cache_miss_count = 0
        self._cache_failed_load_count = 0

    def __len__(self):
        return self.galaxy_count

    def __getitem__(self, index):
        if self._check_active is not None:
            self._check_active()
        if self._batch_loader is not None:
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError("Galaxy index must be an integer")
            index = int(index)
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
            self._cache_miss_count += 1
            try:
                if self._batch_loader is None:
                    graphs = load_batch(self.cache_dir, self._config, batch_id)
                else:
                    graphs = self._batch_loader(batch_id)
                    count = min(self.batch_size, self.galaxy_count - batch_id * self.batch_size)
                    if not isinstance(graphs, list) or len(graphs) != count:
                        raise ValueError(f"Batch loader must return a list of {count} graphs for batch {batch_id}")
            except (Exception, KeyboardInterrupt):
                self._cache_failed_load_count += 1
                raise
            self._batch_cache[batch_id] = graphs
            self._cache_load_count += 1

            # A legrégebben használt batch eltávolítása
            if len(self._batch_cache) > self.max_cached_batches:
                self._batch_cache.popitem(last=False)

        graph = self._batch_cache[batch_id][local_index]
        return deepcopy(graph) if self._copy_samples else graph

    @property
    def cache_stats(self) -> CacheStats:
        """Return cumulative batch-cache counters, independent of sample copying."""
        return CacheStats(self._cache_hit_count, self._cache_miss_count,
                          self._cache_load_count, self._cache_failed_load_count)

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
