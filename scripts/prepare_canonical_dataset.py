"""Prepare the unfiltered Galaxy10 DECaLS v1 split and train-only preprocessing."""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from scripts import graph_cache_integrity as integrity, project_paths
from scripts.validate_graph_cache import plain_path


@dataclass(frozen=True)
class _Identity:
    size: int
    sha256: str
    counts: tuple[int, int, int]
    image_shape: tuple[int, int, int]


_V1 = _Identity(2735267419, "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571",
                (12415, 2660, 2661), (256, 256, 3))
_SOURCE = project_paths.GALAXY / "Galaxy10_DECals.h5"
_OUTPUT = project_paths.CACHE / "splits"
_JOB = "metadata_preprocessing.joblib"
_NPZ = "dataset_splits.npz"
_NAMES = (_JOB, _NPZ)


def _identity(path, kind):
    plain_path(path.parent, path, kind)
    stat = path.lstat()
    if not stat.st_ino:
        raise ValueError(f"No physical identity for {path}")
    return stat.st_dev, stat.st_ino


def _check_source(path, expected):
    identity = _identity(path, "file")
    if path.stat().st_size != expected.size:
        raise ValueError(f"Unexpected HDF5 size, expected {expected.size} bytes")
    if integrity.sha256(path) != expected.sha256 or _identity(path, "file") != identity:
        raise ValueError("HDF5 SHA-256 or identity mismatch")

    import h5py

    count = sum(expected.counts)
    with h5py.File(path, "r") as source:
        for name in ("images", "ans", "ra", "dec", "pxscale", "redshift"):
            if not isinstance(source.get(name, getlink=True), h5py.HardLink):
                raise ValueError(f"Missing or linked HDF5 dataset: {name}")
            data = source[name]
            shape = (count, *expected.image_shape) if name == "images" else (count,)
            if (not isinstance(data, h5py.Dataset) or data.shape != shape or data.is_virtual
                    or data.external or data.dtype.kind not in "iuf"
                    or (name == "images" and data.dtype != "uint8")):
                raise ValueError(f"Invalid HDF5 dataset: {name}")
    return identity


def _stage(directory, handler, expected):
    import joblib
    import numpy as np
    from source.DatasetSplits import create_stratified_split_indices, load_dataset_splits, save_dataset_splits
    from source.MetadataPreprocessing import (
        fit_metadata_preprocessing, load_metadata_preprocessing, save_metadata_preprocessing, transform_metadata,
    )

    labels = handler.get_labels()
    if labels.dtype.kind not in "iu" or not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Expected integer Galaxy10 labels 0 through 9")
    raw = handler.get_raw_metadata()
    partitions = create_stratified_split_indices(labels, random_state=160)
    if tuple(map(len, partitions)) != expected.counts:
        raise ValueError("Unexpected canonical split counts")
    preprocessing = fit_metadata_preprocessing(raw[partitions[0]])
    splits = {}
    for key, ids in zip(("train", "val", "test"), partitions, strict=True):
        splits[key + "_indices"] = ids
        splits[key + "_metadata"] = transform_metadata(raw[ids], preprocessing)

    save_dataset_splits(directory / _NPZ, splits, dataset_size=handler.size)
    save_metadata_preprocessing(directory / _JOB, preprocessing)
    # Authenticate the exact joblib bytes against the in-memory fit before unpickling.
    trusted = BytesIO()
    joblib.dump(preprocessing, trusted, compress=3)
    payload, job_hash = integrity.read_snapshot(directory / _JOB, hashlib.sha256(trusted.getvalue()).hexdigest())
    restored = load_metadata_preprocessing(BytesIO(payload))
    payload, npz_hash = integrity.read_snapshot(directory / _NPZ)
    loaded = load_dataset_splits(BytesIO(payload), dataset_size=handler.size)
    for key, ids in zip(("train", "val", "test"), partitions, strict=True):
        if (not np.array_equal(loaded[key + "_indices"], ids)
                or not np.array_equal(loaded[key + "_metadata"], transform_metadata(raw[ids], restored))):
            raise ValueError(f"Canonical readback mismatch: {key}")
    return {_JOB: job_hash, _NPZ: npz_hash}


def _destination(target):
    if integrity.entry_type(target) is None:
        return None
    identity = _identity(target, "directory")
    if any(integrity.entry_type(target / name) is not None for name in _NAMES):
        raise FileExistsError("Existing or partial canonical artifacts; inspect both files before retrying")
    return identity


def _publish(stage, target, previous, hashes, guard):
    # Windows rename is no-replace. Only a new directory has a single publication point.
    guard()
    if _destination(target) != previous or set(stage.iterdir()) != {stage / name for name in _NAMES}:
        raise ValueError("Canonical destination or staging directory changed")
    for name in _NAMES:
        path = stage / name
        integrity.read_snapshot(path, hashes[name])
        with path.open("r+b") as stream:
            integrity._check_reader_handle(path, stream)
            os.fsync(stream.fileno())
    guard()
    if previous is None:
        published = _identity(stage, "directory")
        stage.rename(target)
    else:
        published = previous
        # Keep unrelated entries. A crash may leave joblib alone; never adopt it on retry.
        for name in _NAMES:
            guard()
            if _identity(target, "directory") != previous:
                raise ValueError("Canonical directory changed")
            if name == _NPZ:
                integrity.read_snapshot(target / _JOB, hashes[_JOB])
            integrity.read_snapshot(stage / name, hashes[name])
            (stage / name).rename(target / name)
    if _identity(target, "directory") != published:
        raise ValueError("Published directory changed")
    for name in _NAMES:
        integrity.read_snapshot(target / name, hashes[name])


def _prepare(root, expected):
    if os.name != "nt":
        raise RuntimeError("Canonical publication requires Windows locking and no-replace rename")
    source = root / _SOURCE
    source_id = _check_source(source, expected)
    from source.DataHandler import DataHandler

    cache = root / project_paths.CACHE
    target = root / _OUTPUT
    cache.mkdir(exist_ok=True)
    cache_id = _identity(cache, "directory")
    lock_path = cache / "canonical.lock"
    with integrity.writer_lock(lock_path) as lock, DataHandler(source.parent) as handler:
        previous = _destination(target)
        with TemporaryDirectory(prefix=".canonical-", dir=cache) as tmp:
            stage = Path(tmp)
            stage_id = _identity(stage, "directory")

            def guard():
                handler.check_source_unchanged()
                integrity._check_reader_handle(lock_path, lock)
                if (_identity(source, "file") != source_id or _identity(cache, "directory") != cache_id
                        or _identity(stage, "directory") != stage_id):
                    raise ValueError("Source, cache or staging path changed")

            guard()
            hashes = _stage(stage, handler, expected)
            # First call hashes the handler's open stream again after all transformations.
            if handler.get_source_sha256() != expected.sha256:
                raise ValueError("HDF5 SHA-256 changed before publication")
            _publish(stage, target, previous, hashes, guard)
            handler.check_source_unchanged()
    return dict(result="PASS", dataset="Galaxy10 DECaLS v1" if expected is _V1 else "synthetic",
                source=dict(path=_SOURCE.as_posix(), size_bytes=expected.size, sha256=expected.sha256),
                counts=dict(zip(("train", "validation", "test"), expected.counts, strict=True)),
                artifacts={name: dict(path=(_OUTPUT / name).as_posix(), sha256=digest)
                           for name, digest in hashes.items()})


def _main(argv, expected):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog=f"Run from the project root on Windows. Input: {_SOURCE.as_posix()} "
               f"({_V1.size} bytes, SHA-256 {_V1.sha256}). Outputs: {_OUTPUT.as_posix()}/{_NPZ} "
               f"and {_OUTPUT.as_posix()}/{_JOB}. No download, quality filtering or overwrite. "
               "Keep cache/canonical.lock. Inspect partial results before retrying. "
               "Success prints JSON with counts and SHA-256 hashes. "
               "Exit codes: 0 success, 1 failure, 2 usage, 130 interrupted.")
    parser.add_argument("--execute", action="store_true", required=True,
                        help="Verify the original dataset and create both canonical artifacts.")
    parser.parse_args(argv)
    try:
        print(json.dumps(_prepare(Path.cwd(), expected), sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print("Canonical preparation interrupted; inspect the destination.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Canonical preparation failed: {error}", file=sys.stderr)
        return 1


def main(argv=None):
    return _main(argv, _V1)


if __name__ == "__main__":
    sys.exit(main())
