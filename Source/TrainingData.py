"""Authenticated, read-only preparation of the quality cache for training."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from scripts import graph_cache_audit as audit
from scripts import graph_cache_integrity as integrity
from scripts import validate_graph_cache as validator
from scripts import project_paths
from Source.CachedGalaxyDataset import CachedGalaxyDataset
from Source.GraphCache import batch_path
from Source.GraphDiagnostics import failure_context

if TYPE_CHECKING:
    from torch_geometric.data import Data


@dataclass(frozen=True)
class TrainingDataSpec:
    root: Path
    references: Path
    reference_sha256: str
    cache_dir: Path = project_paths.CACHE / "graphs_v2_quality_v1"
    quality_dir: Path = project_paths.CACHE / "splits" / "quality_v1"
    full_batch_hash: bool = False

    def __post_init__(self):
        for field in ("root", "references", "cache_dir", "quality_dir"):
            if not isinstance(getattr(self, field), Path):
                raise TypeError(f"{field} must be a Path")
        validator.hex_value(self.reference_sha256, "reference SHA-256")
        if type(self.full_batch_hash) is not bool:
            raise TypeError("full_batch_hash must be a bool")


@dataclass(frozen=True)
class TrainingSplit:
    indices: np.ndarray
    labels: np.ndarray
    metadata: np.ndarray


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


class TrainingDataContext:
    """Borrowed access to authenticated records while the cache read lock is held."""

    def __init__(self, paths, ref, digest, inputs, records, files, *, full_batch_hash):
        self._active = True
        self._summary = _freeze({
            "reference_id": ref["reference_id"],
            "reference_sha256": digest,
            "hdf5_sha256": ref["canonical"]["hdf5_sha256"],
            "quality_manifest_sha256": ref["quality_artifacts"]["manifest_sha256"],
            "cache_manifest_sha256": ref["cache"]["manifest_sha256"],
            "ledger_sha256": ref["cache"]["ledger_sha256"],
            "batch_size": ref["cache"]["batch_size"],
            "splits": ref["cache"]["splits"],
            "cache_dir": paths.cache_dir,
            "quality_dir": paths.quality_dir,
            "mode": "full_batch_hash" if full_batch_hash else "inventory_only",
            "checks": {
                "reference": "PASS", "canonical": "PASS", "quality_artifacts": "PASS",
                "cache_provenance": "PASS", "inventory": "PASS",
                "batch_hash": "PASS" if full_batch_hash else "NOT_REQUESTED",
            },
        })
        self._records = _freeze(records)
        self._batch_identities = MappingProxyType({key: files[key][0][:2] for key in records})
        self._configs = _freeze(inputs["configs"])
        self._splits = {}
        for split in ("train", "validation"):
            indices, metadata = inputs["active"][split]
            self._splits[split] = TrainingSplit(
                indices.copy(), inputs["labels"][indices], metadata.copy(),
            )

    @property
    def active(self) -> bool:
        return self._active

    @property
    def summary(self):
        """Immutable provenance and administrative information, also after close."""
        return self._summary

    def _require_active(self):
        if not self._active:
            raise RuntimeError("Training data context is closed")

    def split_data(self, split: str) -> TrainingSplit:
        """Return independent, ordered train or validation arrays."""
        self._require_active()
        data = self._splits[split]
        return TrainingSplit(data.indices.copy(), data.labels.copy(), data.metadata.copy())

    def split_config(self, split: str):
        """Return the immutable authenticated V2 config for a named split."""
        self._require_active()
        return self._configs[split]

    @property
    def batch_records(self):
        """Immutable ledger view for administration, including the test split."""
        self._require_active()
        return self._records

    def _close(self):
        self._active = False
        self._splits.clear()


class AuthenticatedBatchLoader:
    """Load one trusted local batch per call while its training context is active."""

    def __init__(self, context: TrainingDataContext):
        if not isinstance(context, TrainingDataContext):
            raise TypeError("Expected a TrainingDataContext")
        self._context = context

    def load(self, split: str, batch_id: int) -> list["Data"]:
        context = self._context
        context._require_active()
        if not isinstance(split, str) or split not in ("train", "validation"):
            raise ValueError("Expected the train or validation split")
        return _load_authenticated_batch(context, split, batch_id)


def _load_authenticated_batch(context, split, batch_id):
    if type(batch_id) is not int:
        raise TypeError("batch_id must be an int")
    if not 0 <= batch_id < context.summary["splits"][split]["batches"]:
        raise IndexError(f"Batch ID out of range for {split}: {batch_id}")

    config = context._configs[split]
    root = context.summary["cache_dir"]
    key = batch_path(Path(split), batch_id).as_posix()
    record = context._records[key]["record"]
    start = batch_id * config["batch_size"]
    stop = start + record["graph_count"]
    split_data = context._splits[split]

    with failure_context("batch_snapshot", split=split, batch_index=batch_id, batch_path=key):
        if tuple(record["indices"]) != tuple(split_data.indices[start:stop].tolist()):
            raise ValueError(f"Invalid canonical index slice: {key}")
        path = validator.plain_path(root, record["path"], "file")
        snapshot, _ = integrity.read_snapshot(
            path, record["sha256"], expected_size=record["size"], bounded=True,
            expected_identity=context._batch_identities[key],
        )

    def validate_graph(offset, graph, label, row):
        with failure_context("graph", batch_position=offset, split_position=start + offset,
                             hdf5_index=record["indices"][offset]):
            audit._graph_values(graph, label, row, config["graph_params"]["neuron_count"])

    with failure_context("batch_content", split=split, batch_index=batch_id, batch_path=key):
        with BytesIO(snapshot) as stream:
            return integrity.validate_batch(
                path.parent, config, batch_id, split_data.labels[start:stop],
                split_data.metadata[start:stop], stream=stream, validate_graph=validate_graph,
            )


def make_training_dataset(context: TrainingDataContext, split: str, *,
                          max_cached_batches: int = 1) -> CachedGalaxyDataset:
    """Create a lazy train or validation dataset using the active preflight configuration."""
    loader = AuthenticatedBatchLoader(context)
    context._require_active()
    if not isinstance(split, str) or split not in ("train", "validation"):
        raise ValueError("Expected the train or validation split")
    config = context.split_config(split)
    return CachedGalaxyDataset(
        context.summary["cache_dir"] / split, max_cached_batches,
        expected_fingerprint=config["fingerprint"], batch_loader=partial(loader.load, split),
        copy_samples=True, check_active=context._require_active, _verified_config=config,
    )


@contextmanager
def _checked_cache(spec, *, full_batch_hash):
    paths = validator.resolve_paths(SimpleNamespace(
        root=spec.root, references=spec.references, cache_dir=spec.cache_dir, quality_dir=spec.quality_dir,
        historical_cache_dir=None, physical_inventory=None, report_file=None,
    ))
    with validator.checked_inputs(paths, expected_reference_sha256=spec.reference_sha256) as inputs:
        if np.any(inputs["labels"] > 9):
            raise ValueError("Expected HDF5 class labels in the range 0–9")
        lock = inputs["lock_streams"][paths.cache_dir / "_runs/writer.lock"]
        files = audit.inventory(paths.cache_dir, lock, hash_batches=full_batch_hash)
        identities = [signature[:2] for signature, _ in files.values()]
        if any(not inode for _, inode in identities) or len(set(identities)) != len(identities):
            raise ValueError("Cache inventory contains an invalid or aliased file identity")
        records, _, _, _, _ = audit._validate_provenance(paths.cache_dir, inputs, files)
        audit._check_batch_inventory(
            files, {key: entry["record"] for key, entry in records.items()},
            check_hash=full_batch_hash,
        )
        inputs["handler"].check_source_unchanged()
        yield paths, inputs, records, files


@contextmanager
def open_training_data(spec: TrainingDataSpec):
    """Authenticate training inputs and keep their cooperative lock until exit."""
    if not isinstance(spec, TrainingDataSpec):
        raise TypeError("Expected a TrainingDataSpec")
    with _checked_cache(spec, full_batch_hash=spec.full_batch_hash) as (paths, inputs, records, files):
        context = TrainingDataContext(
            paths, inputs["references"], inputs["reference_digest"], inputs, records, files,
            full_batch_hash=spec.full_batch_hash,
        )
        try:
            yield context
        finally:
            context._close()
