"""Prepare a review-only quality-v1-generated-v1 graph plan on Windows."""

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp

from scripts import build_graph_cache as build, build_quality_graph_cache as writer
from scripts import graph_cache_integrity as integrity, public_quality, validate_graph_cache as validator
from scripts import prepare_canonical_dataset as canonical, prepare_quality_dataset as quality
from source import QualityArtifacts as artifacts
from source.DataHandler import DataHandler
from source.DatasetSplits import load_dataset_splits


def _destination(root, output):
    if output.parent != Path("cache") or not re.fullmatch(r"plan(?:-[A-Za-z0-9_-]+)?\.json", output.name):
        raise ValueError("Use cache/plan.json or cache/plan-NAME.json")
    return validator.plain_path(root, output, None)


def _creator(root, manifest):
    creator = manifest.get("creator")
    artifacts._validate_creator(creator)
    revision = creator["revision_reference"]

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    if git("cat-file", "-t", revision).strip() != b"commit":
        raise ValueError("Invalid quality creator commit")
    for name, digest in creator["source_sha256"].items():
        raw = git("cat-file", "blob", f"{revision}:source/{name}")
        lf = raw.replace(b"\r\n", b"\n")
        if digest not in {hashlib.sha256(data).hexdigest() for data in (raw, lf, lf.replace(b"\n", b"\r\n"))}:
            raise ValueError(f"Creator source differs from Git: {name}")
    return revision


def _reproduce(root, handler, expected, pins, original, manifest):
    """Derive A2 pins from the audited source before opening any supplied joblib."""
    import joblib
    import numpy as np

    revision = _creator(root, manifest)
    records = quality._audit(handler, original, expected)
    labels, raw = handler.get_labels(), handler.get_raw_metadata()
    retained = artifacts.filter_quality_splits(original, labels, records)
    final, fitted = artifacts.prepare_quality_metadata(retained, original, labels, records, raw)
    reference = artifacts._manifest_fields(original, retained, records, pins)
    if reference["retained_split_counts"] != dict(zip(build.SPLITS, expected.retained, strict=True)):
        raise ValueError("Unexpected quality split counts")
    reference["creator"] = artifacts._creator(revision)
    # Match the two existing stream serializers without trusting on-disk hashes.
    split, job = BytesIO(), BytesIO()
    np.savez_compressed(split, **final)
    joblib.dump(fitted, job, compress=3)
    reference["artifact_sha256"] = {
        canonical._NPZ: hashlib.sha256(split.getbuffer()).hexdigest(),
        canonical._JOB: hashlib.sha256(job.getbuffer()).hexdigest(),
    }
    if not integrity.strict_equal(reference, manifest):
        raise ValueError("Quality manifest differs from the reproduced audit, fit or provenance")
    return hashlib.sha256(artifacts._json_bytes(reference)).hexdigest()


def _plan(args, head, manifest, digest, final, source, production):
    from source.GalaxyGraphBuilder import create_cache_fingerprint

    params = {name: getattr(args, name) for name in build.GRAPH_PARAMS}
    size = validator.integer(args.batch_size, "batch_size", 1)
    pins = manifest["canonical_sha256"]
    splits = {}
    for name, key in build.SPLITS.items():
        ids, rows = final[key + "_indices"], final[key + "_metadata"]
        fingerprint = create_cache_fingerprint(ids, rows, size, params, source_sha256=pins["hdf5"])
        splits[name] = dict(graphs=len(ids), batches=(len(ids) + size - 1) // size, fingerprint=fingerprint)
    if production and size == 25 and tuple(v["batches"] for v in splits.values()) != (497, 107, 107):
        raise ValueError("Unexpected production batch counts")

    def pair(values):
        return dict(split_sha256=values[canonical._NPZ], preprocessing_sha256=values[canonical._JOB])

    plan = dict(
        schema_version=2, profile=validator.PUBLIC_PROFILE, git_commit=head, reference_id=args.reference_id,
        quality=dict(dataset_version=manifest["dataset_version"], rule_version=manifest["quality_rule_version"],
                     excluded_indices=[r["global_index"] for r in manifest["exclusions"]]),
        canonical=dict(graphs=manifest["original_count"], hdf5_size_bytes=source.stat().st_size,
                       hdf5_sha256=pins["hdf5"], **pair(pins)),
        quality_artifacts=dict(manifest_sha256=digest, **pair(manifest["artifact_sha256"])),
        cache=dict(graphs=sum(v["graphs"] for v in splits.values()), batches=sum(v["batches"] for v in splits.values()),
                   batch_size=size, graph_params=params, splits=splits),
    )
    validator.validate_references(plan, plan=True)
    return plan


def _publish(target, plan, scratch, guard):
    data = (json.dumps(plan, indent=2, sort_keys=True) + "\n").replace("\n", os.linesep).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    stage = scratch / "pending.tmp"
    with stage.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    identity = canonical._identity(stage, "file")

    def verify(path):
        raw, _ = integrity.read_snapshot(path, digest, bounded=True, expected_size=len(data),
                                         expected_identity=identity)
        saved = integrity.decode_json_snapshot(raw, path)
        validator.validate_references(saved, plan=True)
        if not integrity.strict_equal(saved, plan):
            raise ValueError("Plan readback mismatch")

    guard()
    verify(stage)
    validator.plain_path(target.parent, target, None)
    stage.rename(target)  # Windows refuses an existing destination.
    verify(target)
    return dict(path=target.relative_to(target.parents[1]).as_posix(), size_bytes=len(data), sha256=digest)


def _prepare(root, args, expected):
    if os.name != "nt":
        raise RuntimeError("Requires Windows locking and no-replace rename")
    target = _destination(root, args.output)
    lock_path = target.parent / "canonical.lock"
    source, inputs, active = root / canonical._SOURCE, root / canonical._OUTPUT, root / quality._OUTPUT
    manifest_path = active / quality._MANIFEST
    settings = build.Settings(root)
    production = expected is quality._V1
    canonical._identity(lock_path, "file")
    with integrity.reader_lock(lock_path) as lock:
        head = quality._revision(root)
        writer.clean_head(settings, head)
        snapshot = head, build.source_hashes(settings)
        public_quality.source_blobs(root, *snapshot)
        build.check_sources(settings, snapshot, check_imports=production)
        directories = {p: canonical._identity(p, "directory") for p in (target.parent, inputs, active)}
        files = [d / name for d in (inputs, active) for name in canonical._NAMES] + [manifest_path]
        identities = {p: canonical._identity(p, "file") for p in files}
        identities[source] = canonical._check_source(source, expected.source)
        initial = {p: integrity.read_snapshot(p)[1] for p in files}
        manifest = integrity.read_verified_json(manifest_path, initial[manifest_path])
        with DataHandler(source.parent) as handler:
            if handler.get_source_sha256() != expected.source.sha256:
                raise ValueError("Unexpected open HDF5")
            scratch = Path(mkdtemp(prefix=".plan-", dir=target.parent))
            directories[scratch] = canonical._identity(scratch, "directory")
            pins = dict(hdf5=expected.source.sha256, **canonical._stage(scratch, handler, expected.source))
            for name in canonical._NAMES:
                integrity.read_snapshot(inputs / name, pins[name])
            payload, _ = integrity.read_snapshot(inputs / canonical._NPZ, pins[canonical._NPZ])
            original = load_dataset_splits(BytesIO(payload), dataset_size=handler.size)
            digest = _reproduce(root, handler, expected, pins, original, manifest)
            final, _, verified = artifacts.load_quality_artifacts(
                active, handler, inputs, canonical_sha256=pins, manifest_sha256=digest)
            plan = _plan(args, head, verified, digest, final, source, production)
            trusted = {inputs / name: pins[name] for name in canonical._NAMES}
            trusted.update({active / name: value for name, value in verified["artifact_sha256"].items()})
            trusted[manifest_path] = digest
            if initial != trusted:
                raise ValueError("Inputs changed during authentication")

            def guard():
                if integrity.sha256(source) != pins["hdf5"]:
                    raise ValueError("HDF5 changed")
                writer.clean_head(settings, head)
                build.check_sources(settings, snapshot, check_imports=production)
                integrity._check_reader_handle(lock_path, lock)
                handler.check_source_unchanged()
                for path, identity in directories.items():
                    if canonical._identity(path, "directory") != identity:
                        raise ValueError(f"Directory changed: {path}")
                for path, identity in identities.items():
                    if canonical._identity(path, "file") != identity:
                        raise ValueError(f"Input replaced: {path}")
                for name in canonical._NAMES:
                    integrity.read_snapshot(inputs / name, trusted[inputs / name])
                quality._check_hashes(active, {p.name: v for p, v in trusted.items() if p.parent == active})

            for name in canonical._NAMES:
                integrity.read_snapshot(scratch / name, pins[name])
                (scratch / name).unlink()
            receipt = _publish(target, plan, scratch, guard)
            scratch.rmdir()
    return dict(result="PASS", human_approval_required=True, plan=receipt,
                source_path=canonical._SOURCE.as_posix(), cache_root=validator.PUBLIC_CACHE.as_posix(),
                creator_revision=verified["creator"]["revision_reference"], **plan)


def _main(argv, expected):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Run from a clean Git root after prepare_canonical_dataset and prepare_quality_dataset. "
               "Requires galaxy/Galaxy10_DECals.h5, cache/canonical.lock and both sets under cache/splits/. "
               "Re-audits all images. No overwrite or graph generation. Inspect cache/.plan-* after interruption. "
               "Review the JSON plan and configuration, retain the approved SHA-256 separately, then supply "
               "--plan and --plan-sha256 to scripts.build_quality_graph_cache. stdout: JSON, stderr: progress. "
               "Exit: 0 success, 1 failure, 2 usage, 130 interrupted.")
    parser.add_argument("--execute", action="store_true", required=True, help="Verify inputs and prepare a plan")
    parser.add_argument("--output", type=Path, required=True, help="New cache/plan.json or cache/plan-NAME.json")
    parser.add_argument("--reference-id", required=True, help="Nonblank public plan identifier")
    parser.add_argument("--batch-size", type=int, default=25, help="Graphs per cache batch (positive integer)")
    for name, hint in zip(build.GRAPH_PARAMS, ("at least 2", "positive odd", "0..254", "above bottom, up to 255",
                                              "positive", "positive"), strict=True):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=build.GRAPH_PARAMS[name], help=hint)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(_prepare(Path.cwd(), args, expected), sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Inspect staging and destination before retry.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Plan preparation failed: {error}", file=sys.stderr)
        return 1


def main(argv=None):
    return _main(argv, quality._V1)


if __name__ == "__main__":
    sys.exit(main())
