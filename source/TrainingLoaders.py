"""Synchronous consumption of authenticated training and validation data."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from source.BatchAwareSampler import BatchAwareSampler
from source.CachedGalaxyDataset import CacheStats
from source.TrainingData import TrainingDataContext, make_training_dataset


_MAX_SEED = 2**64 - 1


def _validated_generator_state(state):
    if (type(state) is not torch.Tensor or state.device.type != "cpu"
            or state.dtype != torch.uint8 or state.layout != torch.strided
            or state.ndim != 1 or not state.is_contiguous()):
        raise ValueError("Expected a contiguous CPU uint8 generator state")
    snapshot = state.clone()
    probe = torch.Generator(device="cpu")
    try:
        probe.set_state(snapshot)
    except RuntimeError as error:
        raise ValueError("Invalid CPU generator state") from error
    if not torch.equal(probe.get_state(), snapshot):
        raise ValueError("Noncanonical CPU generator state")
    return snapshot


def _integer(name, value, minimum, maximum):
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")


@dataclass(frozen=True)
class TrainingLoaderConfig:
    train_batch_size: int = 4
    validation_batch_size: int = 4
    sampler_seed: int = 42
    generator_seed: int = 42
    train_lru_capacity: int = 1
    validation_lru_capacity: int = 1

    def __post_init__(self):
        for name in ("train_batch_size", "validation_batch_size",
                     "train_lru_capacity", "validation_lru_capacity"):
            _integer(name, getattr(self, name), 1, 2**63 - 1)
        _integer("sampler_seed", self.sampler_seed, 0, _MAX_SEED)
        _integer("generator_seed", self.generator_seed, 0, _MAX_SEED - 1)


class _IndexedSamples(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, position):
        return self.dataset[position], position, self.indices[position]


@dataclass(frozen=True)
class SampleIdentity:
    split: str
    position: int
    global_index: int


@dataclass(frozen=True, eq=False)
class DeliveredBatch:
    graphs: Batch
    samples: tuple[SampleIdentity, ...]


class Coverage(NamedTuple):
    expected_samples: int
    delivered_samples: int
    accepted_samples: int
    unique_samples: int
    accepted_batches: int
    missing_samples: int
    complete: bool


class CacheActivity(NamedTuple):
    initial: CacheStats
    final: CacheStats

    @property
    def counts(self) -> CacheStats:
        return CacheStats(*(end - start for start, end in zip(self.initial, self.final, strict=True)))

    @property
    def hit_rate(self) -> float:
        counts = self.counts
        accesses = counts.hits + counts.misses
        return counts.hits / accesses if accesses else 0.0


class EpochPass:
    """Track delivered batches and accept only the latest issued batch once."""

    def __init__(self, context, split, dataset, indices, loader):
        self._context = context
        self._split = split
        self._dataset = dataset
        self._indices = indices
        self._iterator = iter(loader)
        self._initial = dataset.cache_stats
        self._final = None
        self._seen = bytearray(len(indices))
        self._delivered = self._accepted = self._batches = 0
        self._pending = None
        self._exhausted = self._closed = self._complete = False

    @property
    def coverage(self) -> Coverage:
        expected = len(self._seen)
        return Coverage(expected, self._delivered, self._accepted, self._accepted,
                        self._batches, expected - self._accepted, self._complete)

    @property
    def cache_activity(self) -> CacheActivity:
        final = self._dataset.cache_stats if self._final is None else self._final
        return CacheActivity(self._initial, final)

    def _require_active(self):
        self._context._require_active()
        if self._closed:
            raise RuntimeError("Epoch pass is closed")

    def __iter__(self):
        self._require_active()
        return self

    def __next__(self) -> DeliveredBatch:
        self._require_active()
        self._pending = None
        try:
            graphs, positions, indices = next(self._iterator)
        except StopIteration:
            self._exhausted = True
            raise
        except (Exception, KeyboardInterrupt):
            self._close()
            raise
        samples = tuple(SampleIdentity(self._split, pos, idx)
                        for pos, idx in zip(positions.tolist(), indices.tolist(), strict=True))
        self._pending = DeliveredBatch(graphs, samples)
        self._delivered += len(samples)
        return self._pending

    def accept(self, batch: DeliveredBatch) -> None:
        """Record a processed batch. Advancing the iterator expires any unaccepted batch."""
        self._require_active()
        if self._pending is None or batch is not self._pending:
            raise ValueError("Batch is not the pending delivery for this pass")
        if not batch.samples or len(batch.samples) != batch.graphs.num_graphs:
            raise ValueError("Batch identity count does not match the delivered graphs")
        positions = set()
        for sample in batch.samples:
            pos = sample.position
            if sample.split != self._split:
                raise ValueError("Invalid delivered split")
            if type(pos) is not int or not 0 <= pos < len(self._seen):
                raise ValueError(f"Invalid delivered split position: {pos}")
            if type(sample.global_index) is not int or sample.global_index != self._indices[pos]:
                raise ValueError(f"Invalid delivered global index at position {pos}")
            if self._seen[pos] or pos in positions:
                raise ValueError(f"Duplicate delivered split position: {pos}")
            positions.add(pos)
        for pos in positions:
            self._seen[pos] = 1
        self._accepted += len(positions)
        self._batches += 1
        self._pending = None

    def finish(self) -> Coverage:
        """Close the pass and require exhaustion and complete accepted coverage."""
        self._require_active()
        self._complete = self._exhausted and self._accepted == len(self._seen)
        self._close()
        if not self._complete:
            raise ValueError(f"Incomplete {self._split} pass: {self.coverage.missing_samples} missing samples"
                             f", exhausted={self._exhausted}")
        return self.coverage

    def _close(self):
        if not self._closed:
            self._final = self._dataset.cache_stats
            self._pending = self._iterator = None
            self._closed = True


class TrainingLoaders:
    """Authenticated train and validation loaders with separate RNG and cache state."""

    def __init__(self, context: TrainingDataContext, config: TrainingLoaderConfig):
        if not isinstance(config, TrainingLoaderConfig):
            raise TypeError("Expected a TrainingLoaderConfig")
        if not isinstance(context, TrainingDataContext):
            raise TypeError("Expected a TrainingDataContext")
        context._require_active()
        self._context = context
        self._config = config
        self._seed = config.sampler_seed
        self._active_splits = set()
        self._checkpoint_epochs = {"train": 0, "validation": 0}
        self._datasets = {}
        self._indices = {}
        self._generators = {}
        self._loaders = {}
        for split, batch_size, capacity, seed in (
            ("train", config.train_batch_size, config.train_lru_capacity, config.generator_seed),
            ("validation", config.validation_batch_size, config.validation_lru_capacity, config.generator_seed + 1),
        ):
            dataset = make_training_dataset(context, split, max_cached_batches=capacity)
            indices = tuple(context.split_data(split).indices.tolist())
            generator = torch.Generator(device="cpu").manual_seed(seed)
            sampler = None
            if split == "train":
                sampler = self._train_sampler = BatchAwareSampler(dataset, seed=self._seed)
            self._datasets[split] = dataset
            self._indices[split] = indices
            self._generators[split] = generator
            self._loaders[split] = DataLoader(
                _IndexedSamples(dataset, indices), batch_size=batch_size, sampler=sampler,
                generator=generator, shuffle=False, num_workers=0, drop_last=False, pin_memory=False,
            )

    def cache_stats(self, split: str) -> CacheStats:
        return self._datasets[split].cache_stats

    def generator_state(self, split: str) -> torch.Tensor:
        """Return a copy of the split's CPU DataLoader RNG state."""
        return self._generators[split].get_state()

    def restore_generator_states(self, *, train: torch.Tensor, validation: torch.Tensor) -> None:
        """Validate both snapshots before changing either existing generator."""
        self._require_idle()
        snapshots = {"train": _validated_generator_state(train),
                     "validation": _validated_generator_state(validation)}
        for split, snapshot in snapshots.items():
            self._generators[split].set_state(snapshot)
            self._checkpoint_epochs[split] = None

    def _require_idle(self):
        self._context._require_active()
        if self._active_splits:
            raise RuntimeError("Checkpoint state requires no active loader pass")

    def _require_checkpoint_boundary(self, next_epoch):
        self._require_idle()
        if any(count != next_epoch for count in self._checkpoint_epochs.values()):
            raise ValueError("Loader has no matching complete epoch boundary")

    def train_epoch(self, epoch: int):
        _integer("epoch", epoch, 0, _MAX_SEED - self._seed)
        return self._pass("train", epoch)

    def validation_epoch(self):
        return self._pass("validation", None)

    @contextmanager
    def _pass(self, split, epoch):
        self._context._require_active()
        if split in self._active_splits:
            raise RuntimeError(f"A {split} pass is already active")
        self._active_splits.add(split)
        previous = self._checkpoint_epochs[split]
        self._checkpoint_epochs[split] = None
        try:
            if epoch is not None:
                self._train_sampler.set_epoch(epoch)
            current = EpochPass(self._context, split, self._datasets[split],
                                self._indices[split], self._loaders[split])
            try:
                yield current
                if current.coverage.complete and previous is not None and (epoch is None or epoch == previous):
                    self._checkpoint_epochs[split] = previous + 1
            finally:
                current._close()
        finally:
            self._active_splits.remove(split)


def make_training_loaders(context: TrainingDataContext,
                          config: TrainingLoaderConfig = TrainingLoaderConfig()) -> TrainingLoaders:
    """Build lazy, synchronous PyG loaders for the authenticated train and validation splits."""
    return TrainingLoaders(context, config)
