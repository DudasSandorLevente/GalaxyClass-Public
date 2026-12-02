"""Authenticated, read-only preparation of the quality cache for training."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np

from scripts import graph_cache_audit as audit
from scripts import validate_graph_cache as validator


@dataclass(frozen=True)
class TrainingDataSpec:
    root: Path
    references: Path
    reference_sha256: str
    cache_dir: Path = Path("Cache/graphs_v2_quality_v1")
    quality_dir: Path = Path("Cache/splits/quality_v1")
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

    def __init__(self, paths, ref, digest, inputs, records, *, full_batch_hash):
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


@contextmanager
def open_training_data(spec: TrainingDataSpec):
    """Authenticate training inputs and keep their cooperative lock until exit."""
    if not isinstance(spec, TrainingDataSpec):
        raise TypeError("Expected a TrainingDataSpec")
    paths = validator.resolve_paths(SimpleNamespace(
        root=spec.root, references=spec.references, cache_dir=spec.cache_dir, quality_dir=spec.quality_dir,
        historical_cache_dir=None, physical_inventory=None, report_file=None,
    ))
    with validator.checked_inputs(paths, expected_reference_sha256=spec.reference_sha256) as inputs:
        if np.any(inputs["labels"] > 9):
            raise ValueError("Expected HDF5 class labels in the range 0–9")
        lock = inputs["lock_streams"][paths.cache_dir / "_runs/writer.lock"]
        files = audit.inventory(paths.cache_dir, lock, hash_batches=spec.full_batch_hash)
        identities = [signature[:2] for signature, _ in files.values()]
        if any(not inode for _, inode in identities) or len(set(identities)) != len(identities):
            raise ValueError("Cache inventory contains an invalid or aliased file identity")
        records, _, _, _, _ = audit._validate_provenance(paths.cache_dir, inputs, files)
        audit._check_batch_inventory(
            files, {key: entry["record"] for key, entry in records.items()},
            check_hash=spec.full_batch_hash,
        )
        inputs["handler"].check_source_unchanged()
        context = TrainingDataContext(
            paths, inputs["references"], inputs["reference_digest"], inputs, records,
            full_batch_hash=spec.full_batch_hash,
        )
        try:
            yield context
        finally:
            context._close()
