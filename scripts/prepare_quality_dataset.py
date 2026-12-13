"""Audit every Galaxy10 DECaLS v1 image and publish quality_v1 on Windows."""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from scripts import graph_cache_integrity as integrity
from scripts import prepare_canonical_dataset as canonical
from source import DatasetQuality as quality, QualityArtifacts as artifacts
from source.DataHandler import DataHandler
from source.DatasetSplits import load_dataset_splits


@dataclass(frozen=True)
class _Expectation:
    source: canonical._Identity
    exclusions: tuple[tuple[int, str, int, int], ...]
    retained: tuple[int, int, int]


_V1 = _Expectation(canonical._V1, ((12659, "train", 7634, 7), (11492, "train", 11863, 6),
                                   (15422, "validation", 1079, 8)), (12413, 2659, 2661))
_OUTPUT = canonical._OUTPUT / "quality_v1"
_MANIFEST = "dataset_manifest.json"
_SPLITS = {"train": "train", "validation": "val", "test": "test"}


def _revision(root):
    top, head = subprocess.check_output(
        ["git", "--no-optional-locks", "rev-parse", "--show-toplevel", "HEAD"], cwd=root
    ).decode().splitlines()
    if Path(top) != root:
        raise ValueError("Run from the Git checkout root")
    return head


def _audit(handler, splits, expected):
    labels = handler.get_labels()
    locations = {}
    for split, key in _SPLITS.items():
        for position, index in enumerate(splits[key + "_indices"]):
            locations[int(index)] = (split, position)

    records = []
    for index in range(handler.size):
        image = handler.selectByIndices([index])[0][0]
        rgb = quality.constant_rgb_value(image)
        if rgb is not None:
            split, position = locations[index]
            records.append(quality.ExclusionRecord(index, split, position, int(labels[index]), rgb))
        if (index + 1) % 256 == 0 or index + 1 == handler.size:
            handler.check_source_unchanged()
            print(f"Audited {index + 1}/{handler.size} images", file=sys.stderr, flush=True)

    records = quality.validate_exclusion_records(splits, labels, records)
    actual = tuple((r.global_index, r.split, r.split_position, r.label) for r in records)
    if actual != expected.exclusions:
        raise ValueError(f"Image audit differs from the expected exclusions: {actual}")
    return records


def _check_hashes(directory, hashes):
    if set(directory.iterdir()) != {directory / name for name in hashes}:
        raise ValueError("Unexpected quality artifact inventory")
    for name, digest in hashes.items():
        integrity.read_snapshot(directory / name, digest)


def _verify_set(directory, hashes, handler, inputs, pins):
    _check_hashes(directory, hashes)
    artifacts.load_quality_artifacts(directory, handler, inputs, canonical_sha256=pins,
                                     manifest_sha256=hashes[_MANIFEST])


def _prepare(root, expected):
    if os.name != "nt":
        raise RuntimeError("Quality publication requires Windows locking and no-replace rename")
    inputs = root / canonical._OUTPUT
    target = root / _OUTPUT
    source = root / canonical._SOURCE
    lock_path = inputs.parent / "canonical.lock"
    canonical._identity(lock_path, "file")
    # reader_lock also takes an exclusive, nonblocking byte lock. This serializes
    # both CLI writers and requires the persistent lock created by the A1 writer.
    with integrity.reader_lock(lock_path) as lock:
        if integrity.entry_type(target) is not None:
            raise FileExistsError(f"Quality destination already exists: {_OUTPUT}")
        revision = _revision(root)
        identities = {inputs: canonical._identity(inputs, "directory")}
        for name in canonical._NAMES:
            identities[inputs / name] = canonical._identity(inputs / name, "file")
        identities[source] = canonical._check_source(source, expected.source)

        with DataHandler(source.parent) as handler:
            if handler.get_source_sha256() != expected.source.sha256:
                raise ValueError("Unexpected open HDF5 content")
            # Reproduce A1 in isolation to obtain trusted pins. Never unpickle
            # the supplied joblib or use a digest from the input pair as authority.
            scratch = Path(mkdtemp(prefix=".quality-", dir=inputs.parent))
            identities[scratch] = canonical._identity(scratch, "directory")
            pins = dict(hdf5=expected.source.sha256, **canonical._stage(scratch, handler, expected.source))

            def guard():
                integrity._check_reader_handle(lock_path, lock)
                handler.check_source_unchanged()
                for path, original in identities.items():
                    kind = "directory" if path in (inputs, scratch) else "file"
                    if canonical._identity(path, kind) != original:
                        raise ValueError(f"Input or staging identity changed: {path.name}")
                for name in canonical._NAMES:
                    integrity.read_snapshot(inputs / name, pins[name], bounded=True,
                                            expected_size=(scratch / name).stat().st_size,
                                            expected_identity=identities[inputs / name])
                if _revision(root) != revision:
                    raise ValueError("Git HEAD changed during quality preparation")

            guard()
            payload, _ = integrity.read_snapshot(inputs / canonical._NPZ, pins[canonical._NPZ])
            splits = load_dataset_splits(BytesIO(payload), dataset_size=handler.size)
            records = _audit(handler, splits, expected)
            guard()
            stage = scratch / target.name
            manifest = artifacts.save_quality_artifacts(stage, handler, inputs, records,
                                                       canonical_sha256=pins, creator_revision=revision)
            stage_id = canonical._identity(stage, "directory")
            if manifest["retained_split_counts"] != dict(zip(_SPLITS, expected.retained, strict=True)):
                raise ValueError("Unexpected retained quality population")
            hashes = {**manifest["artifact_sha256"],
                      _MANIFEST: hashlib.sha256(artifacts._json_bytes(manifest)).hexdigest()}
            _verify_set(stage, hashes, handler, inputs, pins)
            for name in hashes:
                path = stage / name
                with path.open("r+b") as stream:
                    integrity._check_reader_handle(path, stream)
                    os.fsync(stream.fileno())

            # DataHandler caches the first digest. Independently rehash the named
            # file after the scan, then recheck its binding to the open handle.
            if integrity.sha256(source) != pins["hdf5"]:
                raise ValueError("HDF5 SHA-256 changed before publication")
            guard()
            if canonical._identity(stage, "directory") != stage_id:
                raise ValueError("Replaced quality staging directory")
            _check_hashes(stage, hashes)
            if integrity.entry_type(target) is not None:
                raise FileExistsError("Quality destination appeared during preparation")
            stage.rename(target)
            if canonical._identity(target, "directory") != stage_id:
                raise ValueError("Replaced quality destination")
            _verify_set(target, hashes, handler, inputs, pins)
            guard()

            # Never recursively remove a failed or unfamiliar staging tree.
            for name in canonical._NAMES:
                integrity.read_snapshot(scratch / name, pins[name])
                (scratch / name).unlink()
            scratch.rmdir()

    return dict(result="PASS", dataset="Galaxy10 DECaLS v1" if expected is _V1 else "synthetic",
                rule=quality.QUALITY_RULE_VERSION, creator_revision=revision,
                source=dict(path=canonical._SOURCE.as_posix(), size_bytes=expected.source.size, sha256=pins["hdf5"]),
                canonical_sha256=pins, audited_images=sum(expected.source.counts), exclusions=manifest["exclusions"],
                original_split_counts=manifest["original_split_counts"], retained_split_counts=manifest["retained_split_counts"],
                original_count=manifest["original_count"], retained_count=manifest["retained_count"],
                artifacts={name: dict(path=(_OUTPUT / name).as_posix(), sha256=digest)
                           for name, digest in hashes.items()})


def _main(argv, expected):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Run from the Git checkout root after scripts.prepare_canonical_dataset --execute. "
               "Requires galaxy/Galaxy10_DECals.h5, cache/canonical.lock and the original A1 "
               "dataset_splits.npz and metadata_preprocessing.joblib in cache/splits/. "
               "Creates a NEW cache/splits/quality_v1/ with the filtered pair and dataset_manifest.json. "
               "No download or overwrite. Progress goes to stderr, final counts and SHA-256 hashes to JSON stdout. "
               "Inspect interrupted cache/.quality-* staging and any existing target before retrying. "
               "Exit codes: 0 success, 1 failure, 2 usage, 130 interrupted.")
    parser.add_argument("--execute", required=True, action="store_true",
                        help="Verify inputs, scan all images for constant-rgb-v1 and publish the verified set.")
    parser.parse_args(argv)
    try:
        print(json.dumps(_prepare(Path.cwd(), expected), sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print("Quality preparation interrupted; inspect staging and destination.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Quality preparation failed: {error}", file=sys.stderr)
        return 1


def main(argv=None):
    return _main(argv, _V1)


if __name__ == "__main__":
    sys.exit(main())
