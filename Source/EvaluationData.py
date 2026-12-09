"""Read-only consumption of independently authenticated held-out test graphs."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
import hashlib
from pathlib import Path
import struct
from typing import NamedTuple, TYPE_CHECKING

import torch
from torch_geometric.loader import DataLoader

from scripts import graph_cache_audit as audit
from scripts.graph_cache_integrity import read_snapshot
from scripts.validate_graph_cache import plain_path
from scripts import project_paths
from Source.CachedGalaxyDataset import CachedGalaxyDataset
from Source.TrainingConfig import DataConfig, DataIdentity, _check_identity, _reference_data_identity
from Source.TrainingData import (
    TrainingDataSpec, TrainingSplit, _checked_cache, _freeze, _load_authenticated_batch,
)
from Source.TrainingLoaders import CacheActivity, DeliveredBatch, EpochPass, _IndexedSamples, _integer

if TYPE_CHECKING:
    from torch_geometric.data import Data


@dataclass(frozen=True)
class EvaluationDataSpec:
    root: Path
    references: Path
    reference_sha256: str
    cache_dir: Path = project_paths.CACHE / "graphs_v2_quality_v1"
    quality_dir: Path = project_paths.CACHE / "splits" / "quality_v1"

    def __post_init__(self):
        TrainingDataSpec(self.root, self.references, self.reference_sha256,
                         self.cache_dir, self.quality_dir)


class EvaluationDataContext:
    """Borrowed test data and immutable provenance from a locked preflight."""

    def __init__(self, identity, inputs, records, files, cache_dir, verify_inputs):
        self._active = True
        self._pass_active = False
        self._identity = identity
        self._verify_inputs = verify_inputs
        self._summary = _freeze({
            "cache_dir": cache_dir,
            "splits": {"test": {"batches": identity.test.batches}},
        })
        self._configs = _freeze({"test": inputs["configs"]["test"]})
        test_records = {key: value for key, value in records.items() if value["record"]["split"] == "test"}
        self._records = _freeze(test_records)
        self._batch_identities = _freeze({key: files[key][0][:2] for key in test_records})
        indices, metadata = inputs["active"]["test"]
        self._splits = {"test": TrainingSplit(indices.copy(), inputs["labels"][indices], metadata.copy())}

    @property
    def active(self) -> bool:
        return self._active

    @property
    def data_identity(self) -> DataIdentity:
        return self._identity

    @property
    def summary(self):
        return self._summary

    def _require_active(self):
        if not self._active:
            raise RuntimeError("Evaluation data context is closed")

    def test_data(self) -> TrainingSplit:
        self._require_active()
        data = self._splits["test"]
        return TrainingSplit(data.indices.copy(), data.labels.copy(), data.metadata.copy())

    def verify_inputs(self) -> None:
        """Recheck source stat, cache inventory and authenticated admin bytes under the lock."""
        self._require_active()
        self._verify_inputs()

    def _close(self):
        self._active = False
        self._verify_inputs = None
        self._splits.clear()


def _input_verifier(paths, inputs, identity, files):
    canonical = paths.root / project_paths.CACHE / "splits"
    quality = paths.quality_dir
    admin = (
        (paths.references, identity.reference_sha256),
        (canonical / "dataset_splits.npz", identity.canonical_split_sha256),
        (canonical / "metadata_preprocessing.joblib", identity.canonical_preprocessing_sha256),
        (quality / "dataset_splits.npz", identity.quality_split_sha256),
        (quality / "metadata_preprocessing.joblib", identity.quality_preprocessing_sha256),
        (quality / "dataset_manifest.json", identity.quality_manifest_sha256),
    )
    snapshots = []
    for path, digest in admin:
        stat = plain_path(path.parent, path, "file").lstat()
        snapshots.append((path, digest, stat.st_size, (stat.st_dev, stat.st_ino)))
    lock = inputs["lock_streams"][paths.cache_dir / "_runs/writer.lock"]
    handler = inputs["handler"]

    def verify():
        handler.check_source_unchanged()
        if audit.inventory(paths.cache_dir, lock, hash_batches=False) != files:
            raise ValueError("Evaluation cache inventory changed")
        for path, digest, size, file_id in snapshots:
            read_snapshot(plain_path(path.parent, path, "file"), digest, expected_size=size,
                          bounded=True, expected_identity=file_id)
        handler.check_source_unchanged()

    return verify


@contextmanager
def open_evaluation_data(spec: EvaluationDataSpec, *,
                         expected_identity: DataIdentity | None = None) -> Iterator[EvaluationDataContext]:
    """Authenticate administrative inputs without opening graph payloads."""
    if not isinstance(spec, EvaluationDataSpec):
        raise TypeError("Expected an EvaluationDataSpec")
    if expected_identity is not None:
        if not isinstance(expected_identity, DataIdentity):
            raise TypeError("Expected a training DataIdentity")
        _check_identity(expected_identity)
    with _checked_cache(spec, full_batch_hash=False) as (paths, inputs, records, files):
        locations = DataConfig(str(paths.root), str(paths.references), str(paths.cache_dir),
                               str(paths.quality_dir), False)
        identity = _reference_data_identity(locations, inputs["references"], inputs["reference_digest"])
        if expected_identity is not None:
            # The saved training scan mode is historical, not an evaluator read permission.
            comparable = replace(expected_identity, preflight_mode="inventory_only",
                                 locations=replace(expected_identity.locations, full_batch_hash=False))
            mismatches = [field.name for field in fields(identity)
                          if getattr(identity, field.name) != getattr(comparable, field.name)]
            if mismatches:
                raise ValueError("Evaluation data identity mismatch: " + ", ".join(mismatches))
        context = EvaluationDataContext(identity, inputs, records, files, paths.cache_dir,
                                        _input_verifier(paths, inputs, identity, files))
        try:
            yield context
        finally:
            context._close()


class AuthenticatedTestBatchLoader:
    """Load a complete test batch from one authenticated local snapshot."""

    def __init__(self, context: EvaluationDataContext):
        if not isinstance(context, EvaluationDataContext):
            raise TypeError("Expected an EvaluationDataContext")
        self._context = context

    def load(self, batch_id: int) -> list["Data"]:
        self._context._require_active()
        return _load_authenticated_batch(self._context, "test", batch_id)


def make_evaluation_dataset(context: EvaluationDataContext, *,
                            max_cached_batches: int = 1) -> CachedGalaxyDataset:
    loader = AuthenticatedTestBatchLoader(context)
    context._require_active()
    config = context._configs["test"]
    return CachedGalaxyDataset(
        context.summary["cache_dir"] / "test", max_cached_batches,
        expected_fingerprint=config["fingerprint"], batch_loader=loader.load,
        copy_samples=True, check_active=context._require_active, _verified_config=config,
    )


class TestCoverage(NamedTuple):
    expected_samples: int
    delivered_samples: int
    accepted_samples: int
    expected_batches: int
    accepted_batches: int
    order_sha256: str


class TestPass:
    """Accept test deliveries in canonical order and attest successful exhaustion."""

    def __init__(self, context, dataset, indices, loader):
        self._pass = EpochPass(context, "test", dataset, indices, loader)
        self._sample_count = len(indices)
        self._batch_size = loader.batch_size
        self._expected_batches = len(loader)
        # Wire format: signed LE int64 count, followed by (position, global index) pairs.
        count = struct.pack("<q", len(indices))
        self._order = hashlib.sha256(count)
        expected = hashlib.sha256(count)
        for position, index in enumerate(indices):
            expected.update(struct.pack("<qq", position, index))
        self._expected_order = expected.hexdigest()

    def __iter__(self) -> "TestPass":
        self._pass._require_active()
        return self

    def __next__(self) -> DeliveredBatch:
        return next(self._pass)

    def accept(self, batch: DeliveredBatch) -> None:
        self._pass._require_active()
        if self._pass._pending is None or batch is not self._pass._pending:
            raise ValueError("Batch is not the pending delivery for this pass")
        start = self._pass.coverage.accepted_samples
        stop = min(start + self._batch_size, self._sample_count)
        if tuple(sample.position for sample in batch.samples) != tuple(range(start, stop)):
            raise ValueError("Test delivery is duplicated, incomplete or out of order")
        self._pass.accept(batch)
        for sample in batch.samples:
            self._order.update(struct.pack("<qq", sample.position, sample.global_index))

    @property
    def cache_activity(self) -> CacheActivity:
        return self._pass.cache_activity

    def finish(self) -> TestCoverage:
        coverage = self._pass.finish()
        digest = self._order.hexdigest()
        if coverage.accepted_batches != self._expected_batches or digest != self._expected_order:
            raise ValueError("Test coverage batch count or order digest mismatch")
        return TestCoverage(coverage.expected_samples, coverage.delivered_samples, coverage.accepted_samples,
                            self._expected_batches, coverage.accepted_batches, digest)


@contextmanager
def open_test_pass(context: EvaluationDataContext, *, batch_size: int,
                   max_cached_batches: int = 1) -> Iterator[TestPass]:
    """Open one synchronous ordered pass, with an independent CPU generator."""
    _integer("batch_size", batch_size, 1, 2**63 - 1)
    if not isinstance(context, EvaluationDataContext):
        raise TypeError("Expected an EvaluationDataContext")
    context._require_active()
    if context._pass_active:
        raise RuntimeError("A test pass is already active")
    context._pass_active = True
    try:
        dataset = make_evaluation_dataset(context, max_cached_batches=max_cached_batches)
        indices = tuple(context._splits["test"].indices.tolist())
        loader = DataLoader(
            _IndexedSamples(dataset, indices), batch_size=batch_size,
            generator=torch.Generator(device="cpu").manual_seed(0),
            shuffle=False, num_workers=0, drop_last=False, pin_memory=False,
        )
        current = TestPass(context, dataset, indices, loader)
        try:
            yield current
        finally:
            current._pass._close()
    finally:
        context._pass_active = False
