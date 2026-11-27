"""Creation and persistence of ordered, stratified GalaxyClass splits."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.model_selection import train_test_split


_SPLITS = ("train", "val", "test")
_KEYS = {f"{split}_{kind}" for split in _SPLITS for kind in ("indices", "metadata")}


def create_stratified_split_indices(labels, *, random_state=160):
    """Return train, validation and test int64 index arrays in sklearn's order."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Expected a non-empty one-dimensional label array")
    train, remaining = train_test_split(
        np.arange(len(labels), dtype=np.int64), test_size=0.30,
        random_state=random_state, stratify=labels,
    )
    val, test = train_test_split(
        remaining, test_size=0.50, random_state=random_state, stratify=labels[remaining],
    )
    return train, val, test


def _validate_splits(splits, dataset_size):
    if set(splits) != _KEYS:
        raise ValueError("Expected exactly the six train/val/test indices and metadata keys")
    if dataset_size is not None and (
        isinstance(dataset_size, (bool, np.bool_))
        or not isinstance(dataset_size, (int, np.integer)) or dataset_size < 0
    ):
        raise ValueError("dataset_size must be a non-negative integer")
    index_arrays = []
    for split in _SPLITS:
        indices = splits[f"{split}_indices"]
        metadata = splits[f"{split}_metadata"]
        if not isinstance(indices, np.ndarray) or indices.ndim != 1 or indices.dtype != np.int64:
            raise ValueError(f"{split}: expected one-dimensional int64 indices")
        if np.any(indices < 0) or (dataset_size is not None and np.any(indices >= dataset_size)):
            raise ValueError(f"{split}: index out of range")
        if np.unique(indices).size != indices.size:
            raise ValueError(f"{split}: duplicate indices")
        if (not isinstance(metadata, np.ndarray) or metadata.shape != (indices.size, 4)
                or metadata.dtype != np.float32 or not np.isfinite(metadata).all()):
            raise ValueError(f"{split}: expected finite float32 metadata of shape ({indices.size}, 4)")
        index_arrays.append(indices)
    joined = np.concatenate(index_arrays)
    unique = np.unique(joined)
    if unique.size != joined.size:
        raise ValueError("Split indices overlap")
    if dataset_size is not None and unique.size != dataset_size:
        raise ValueError("Split indices do not cover the complete dataset")


def load_dataset_splits(path, *, dataset_size=None):
    """Return a dict with the six NPZ arrays, preserving values, dtypes and row order."""
    with np.load(path, allow_pickle=False) as archive:
        splits = dict(archive)
    _validate_splits(splits, dataset_size)
    return splits


def _save_new_artifact(path, write):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Artifact already exists: {path}")
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
        try:
            write(stream)
            stream.close()
            if os.name == "nt":
                staged.rename(path)  # Windows rename fails if the target already exists.
            else:
                path.hardlink_to(staged)  # POSIX rename would replace an existing target.
        finally:
            stream.close()
            staged.unlink(missing_ok=True)


def save_dataset_splits(path, splits, *, dataset_size=None):
    """Validate and save the six arrays as a compressed NPZ without overwriting."""
    _validate_splits(splits, dataset_size)
    _save_new_artifact(path, lambda stream: np.savez_compressed(stream, **splits))
