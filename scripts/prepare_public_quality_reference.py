"""Audit a trusted local quality-v1-generated-v1 cache and issue a review candidate on Windows."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from scripts import build_graph_cache as build, build_quality_graph_cache as writer
from scripts import graph_cache_audit as audit, graph_cache_integrity as integrity
from scripts import prepare_canonical_dataset as canonical, prepare_quality_dataset as quality
from scripts import public_quality as public, validate_graph_cache as validator


def _destination(root, output):
    if output.parent != Path("cache") or not re.fullmatch(r"reference-candidate(?:-[A-Za-z0-9_-]+)?\.json",
                                                         output.name):
        raise ValueError("Use cache/reference-candidate.json or cache/reference-candidate-NAME.json")
    return validator.plain_path(root, output, None)


def _publish(target, candidate, guard):
    data = (json.dumps(candidate, indent=2, sort_keys=True) + "\n").replace("\n", os.linesep).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    with NamedTemporaryFile(dir=target.parent, prefix=".candidate-", delete=False) as stream:
        stage = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        identity = integrity._check_reader_handle(stage, stream)[:2]

    def verify(path):
        payload, _ = integrity.read_snapshot(path, digest, bounded=True, expected_size=len(data),
                                             expected_identity=identity)
        saved = integrity.decode_json_snapshot(payload, path)
        validator.validate_references(saved)
        if not integrity.strict_equal(saved, candidate):
            raise ValueError("Candidate readback mismatch")

    guard()
    verify(stage)
    validator.plain_path(target.parent, target, None)
    stage.rename(target)  # Windows refuses replacement, including a concurrent publication.
    verify(target)
    return dict(path=target.relative_to(target.parents[1]).as_posix(), size_bytes=len(data), sha256=digest)


def _population(inputs, expected):
    manifest = inputs["quality_manifest"]
    counts = tuple(len(inputs["original"][key + "_indices"]) for key in build.SPLITS.values())
    sizes = {name: len(inputs["active"][name][0]) for name in build.SPLITS}
    exclusions = tuple((r["global_index"], r["split"], r["split_position"], r["label"])
                       for r in manifest["exclusions"])
    if counts != expected.source.counts or tuple(sizes.values()) != expected.retained or exclusions != expected.exclusions:
        raise ValueError("Unexpected quality population or exclusions")
    batches = []
    for name, count in sizes.items():
        size = inputs["configs"][name]["batch_size"]
        batches.append((count + size - 1) // size)
        if batches[-1] != inputs["references"]["cache"]["splits"][name]["batches"]:
            raise ValueError(f"Unexpected batch count: {name}")
    if expected is quality._V1 and size == 25 and batches != [497, 107, 107]:
        raise ValueError("Unexpected production batch counts")
    return dict(canonical_size=sum(counts), active_size=sum(sizes.values()), split_sizes=sizes,
                excluded_indices=[r[0] for r in exclusions])


def _audit(paths, inputs, ledger, manifest, digest, lock, expected):
    configs = inputs["configs"]
    plan = inputs["references"]
    settings = public.settings_for(paths.root, plan)
    verified = public.manifest_for(settings, plan, configs, manifest.get("writer"))
    if not integrity.strict_equal(verified, manifest):
        raise ValueError("Writer manifest differs from verified inputs")
    runs = public.check_ledger(ledger, digest, inputs, _population(inputs, expected), complete=True)
    records = ledger["batches"]
    print(f"Hashing {len(records)} batches", file=sys.stderr, flush=True)
    files = audit.inventory(paths.cache_dir, lock)
    public.check_layout(paths.cache_dir, files, configs, records)
    audit._check_batch_inventory(files, {key: entry["record"] for key, entry in records.items()})

    # Complete hash coverage before the first trusted PyG load. Reauthenticate
    # each bounded snapshot and pass only those bytes to the existing validator.
    for index, key in enumerate(public.batch_order(configs), 1):
        record = records[key]["record"]
        payload, _ = integrity.read_snapshot(paths.cache_dir / key, record["sha256"], bounded=True,
                                             expected_size=record["size"], expected_identity=files[key][0][:2])
        writer.verify_graphs(paths.cache_dir, inputs, record, payload)
        del payload
        print(f"Verified {index}/{len(records)}: {key}", file=sys.stderr, flush=True)
    return files, runs


def _prepare(root, args, expected):
    if os.name != "nt":
        raise RuntimeError("Requires Windows locking and no-replace rename")
    validator.hex_value(args.plan_sha256, "plan SHA-256")
    validator.hex_value(args.ledger_sha256, "final ledger SHA-256")
    target = _destination(root, args.output)
    cache = validator.plain_path(root, validator.PUBLIC_CACHE, "directory")
    plan_path = validator.plain_path(root, args.plan, "file")
    if plan_path.is_relative_to(cache):
        raise ValueError("Plan must be external to graph cache")
    source = root / canonical._SOURCE
    active = root / quality._OUTPUT
    paths = SimpleNamespace(root=root, cache_dir=cache, quality_dir=active)
    runs = cache / "_runs"
    ledger_path, manifest_path = runs / "batches.json", runs / "manifest.json"
    first, second = root / "cache/canonical.lock", runs / "writer.lock"
    directories = (target.parent, active.parent, active, cache, runs)
    files = [first, second, plan_path, source, ledger_path, manifest_path, active / quality._MANIFEST]
    files.extend(d / name for d in (active.parent, active) for name in canonical._NAMES)
    identities = {p: canonical._identity(p, "directory") for p in directories}
    identities.update({p: canonical._identity(p, "file") for p in files})

    def check_paths():
        for path, identity in identities.items():
            if canonical._identity(path, "directory" if path in directories else "file") != identity:
                raise ValueError(f"Physical identity changed: {path}")

    with integrity.reader_lock(first) as data_lock, integrity.reader_lock(second) as cache_lock:
        check_paths()
        plan = integrity.read_verified_json(plan_path, args.plan_sha256)
        validator.validate_references(plan, plan=True)
        if (plan["canonical"]["hdf5_sha256"] != expected.source.sha256
                or plan["canonical"]["hdf5_size_bytes"] != expected.source.size):
            raise ValueError("Wrong source identity in plan")
        ledger = integrity.read_verified_json(ledger_path, args.ledger_sha256)
        validator.fields(ledger, "schema_version profile manifest_sha256 batches pending")
        validator.integer(ledger["schema_version"], "ledger schema", 3, 3)
        if ledger["profile"] != plan["profile"] or ledger["pending"] is not None:
            raise ValueError("Wrong ledger profile or pending publication")
        digest = ledger["manifest_sha256"]
        validator.hex_value(digest, "manifest SHA-256")
        manifest = integrity.read_verified_json(manifest_path, digest)
        if not integrity.strict_equal(manifest.get("plan"), plan):
            raise ValueError("Manifest does not bind the approved plan")
        settings = public.settings_for(root, plan)
        head = quality._revision(root)
        writer.clean_head(settings, head)
        snapshot = head, build.source_hashes(settings)
        public.source_blobs(root, *snapshot)
        build.check_sources(settings, snapshot, check_imports=expected is quality._V1)
        canonical._check_source(source, expected.source)
        with validator.checked_dataset(paths, plan) as inputs:
            inventory, run_ids = _audit(paths, inputs, ledger, manifest, digest, cache_lock, expected)
            candidate = dict(plan, cache=dict(plan["cache"], manifest_sha256=digest,
                                              ledger_sha256=args.ledger_sha256, run_ids=run_ids))
            validator.validate_references(candidate)

            def guard():
                if audit.inventory(cache, cache_lock) != inventory:
                    raise ValueError("Cache changed during audit")
                if integrity.sha256(source) != expected.source.sha256:
                    raise ValueError("HDF5 changed during audit")
                writer.clean_head(settings, head)
                build.check_sources(settings, snapshot, check_imports=expected is quality._V1)
                writer.check_inputs(paths, plan, inputs)
                integrity.read_snapshot(plan_path, args.plan_sha256)
                integrity.read_snapshot(ledger_path, args.ledger_sha256)
                integrity.read_snapshot(manifest_path, digest)
                integrity._check_reader_handle(first, data_lock)
                integrity._check_reader_handle(second, cache_lock)
                check_paths()

            receipt = _publish(target, candidate, guard)
            creator = inputs["quality_manifest"]["creator"]["revision_reference"]
    return dict(result="PASS", human_approval_required=True, candidate=receipt, audit_commit=head,
                creator_revision=creator, plan=dict(path=args.plan.as_posix(), sha256=args.plan_sha256),
                ledger_sha256_verified=True, ledger_sha256=args.ledger_sha256, graph_recomputation=False,
                checks=["sources", "artifacts", "fingerprints", "manifest", "ledger", "all_batch_bytes",
                        "ordered_population", "labels", "metadata", "graph_structure", "numeric_values"],
                **candidate)


def _main(argv, expected):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Run from a clean Git root after a trusted local writer with verified Git provenance. "
               "Requires the original HDF5, both split sets and complete cache/graphs_v2_quality_v1_public. "
               "Retain the final ledger-sha256 from the successful writer separately. Never substitute a "
               "local rehash or a hash bundled with unknown files. Trusted weights_only=False loads only. "
               "Hashes verify bytes, not custody or scientific correctness. No graph recomputation. "
               "Review candidate and JSON summary before approval. Keep the approved reference SHA-256 "
               "separate from both cache and reference. No overwrite. Inspect cache/.candidate-* and "
               "destination after interruption. Progress on stderr. Exit 0 success, 1 error, 2 usage, 130 interrupt.")
    parser.add_argument("--execute", action="store_true", required=True, help="Audit and issue a review candidate")
    parser.add_argument("--plan", type=Path, required=True, help="Approved plan, e.g. cache/plan.json")
    parser.add_argument("--plan-sha256", required=True, help="Separately retained approved plan digest")
    parser.add_argument("--ledger-sha256", required=True, help="Separately retained final writer ledger digest")
    parser.add_argument("--output", type=Path, required=True,
                        help="New cache/reference-candidate.json or cache/reference-candidate-NAME.json")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(_prepare(Path.cwd(), args, expected), sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Inspect staging and destination before retry.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Reference audit failed: {error}", file=sys.stderr)
        return 1


def main(argv=None):
    return _main(argv, quality._V1)


if __name__ == "__main__":
    sys.exit(main())
