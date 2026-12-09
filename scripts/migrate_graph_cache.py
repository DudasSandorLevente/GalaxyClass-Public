"""Publish verified historical graphs into a separate quality V2 cache."""

import argparse
from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import traceback
from uuid import uuid4

from scripts import project_paths
from scripts import build_graph_cache as build
from scripts import graph_cache_integrity as integrity
from scripts import graph_cache_migration as migration
from Source.DatasetSplits import _save_new_artifact
from Source.GraphDiagnostics import failure_context, read_failure_context


@dataclass(frozen=True)
class Target:
    cache: Path
    min_ram: int
    min_disk: int

    @property
    def runs(self):
        return self.cache / "_runs"


def _publish_new(path, contents):
    _save_new_artifact(path, lambda stream: stream.write(contents))


def _json_new(path, value):
    import json

    _publish_new(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _read_target(target, manifest, configs, active, labels, historical, population, settings,
                 original, source_configs):
    if integrity.entry_type(target.runs) not in (None, "directory"):
        raise ValueError(f"Expected plain quality administration directory: {target.runs}")
    paths = {path.name: path for path in target.runs.iterdir()} if target.runs.exists() else {}
    for name, path in paths.items():
        if (integrity.entry_type(path) != "file" or
                name not in {"manifest.json", "batches.json", "writer.lock"}
                and not (name.startswith("run-") and name.endswith(".json"))):
            raise ValueError(f"Unexpected quality administration entry: {path}")
    if ("manifest.json" in paths) != ("batches.json" in paths):
        raise ValueError("Incomplete quality administration")
    if target.cache.exists():
        for path in target.cache.iterdir():
            if path.name not in {"_runs", *configs} or integrity.entry_type(path) != "directory":
                raise ValueError(f"Unexpected quality cache entry: {path}")
    runs = {}
    if "manifest.json" in paths:
        migration.validate_quality_manifest(integrity.read_record(paths["manifest.json"]), manifest)
        digest = integrity.sha256(paths["manifest.json"])
        ledger = integrity.read_record(paths["batches.json"])
        for name, path in paths.items():
            if name.startswith("run-"):
                run = integrity.read_record(path)
                migration.validate_quality_run(run, digest, manifest["writer"])
                if name != f"run-{run['run_id']}.json":
                    raise ValueError(f"Run identity does not match filename: {path}")
                runs[run["run_id"]] = run["kind"]
        migration.validate_migration_ledger(
            ledger, digest, population, configs, active, population["canonical_size"],
            population["excluded_indices"], historical, runs)
        batches = ledger["batches"]
    else:
        if any(name.startswith("run-") for name in paths) or any(
                (target.cache / split).exists() for split in configs):
            raise ValueError("Quality cache entries exist without administration")
        digest, batches = None, {}
    records = {name: item["record"] for name, item in batches.items()}
    for split, config in configs.items():
        indices, rows = active[split]
        integrity.inspect_split(target.cache, split, config, indices, labels, rows, records)
    for key in batches.keys() & historical.keys():
        _verify_migrated_target(target, key, historical[key], configs, active, labels,
                                settings, original, source_configs, records[key])
    return digest, batches


def _verify_migrated_target(target, key, source, configs, active, labels, settings, original,
                            source_configs, record):
    from io import BytesIO
    import torch

    split, batch_id = source["split"], source["batch_id"]
    size = configs[split]["batch_size"]
    section = slice(batch_id * size, (batch_id + 1) * size)
    indices, rows = active[split]
    expected = migration.prepare_migrated_batch(
        settings.cache / split, source, source_configs[split], configs[split],
        labels[indices[section]], original[split][1][section], rows[section])
    target_bytes = build.verified_bytes(target.cache / key, record["sha256"])
    current = integrity.validate_batch(target.cache / split, configs[split], batch_id,
                                       labels[indices[section]], rows[section], stream=target_bytes)
    migration._verify_preserved_fields(
        torch.load(BytesIO(expected), weights_only=False, map_location="cpu"), current)


def _migrate(settings, target, quality, refs, action, resume, report):
    from contextlib import nullcontext

    migration._check_paths(settings, target.cache, quality)
    if integrity.entry_type(target.runs) not in (None, "directory"):
        raise ValueError(f"Expected plain quality administration directory: {target.runs}")
    writing = action in {"migrate", "build"}
    if writing:
        target.runs.mkdir(parents=True, exist_ok=True)
    lock = integrity.writer_lock(target.runs / "writer.lock") if writing else nullcontext()
    with lock, migration.checked_migration(settings, target, quality, refs) as checked:
        handler, original, source_configs, active, configs, dataset, historical, records = checked
        source_snapshot = build.capture_sources(settings)
        writer = build.provenance(settings, configs, source_snapshot)
        writer.pop("diagnostics")
        labels = handler.get_labels()
        population = {"canonical_size": handler.size, "active_size": dataset["retained_count"],
                      "split_sizes": dataset["retained_split_counts"],
                      "excluded_indices": [item["global_index"] for item in dataset["exclusions"]]}
        manifest = migration.quality_manifest(configs, population, dataset, historical, refs, writer)
        digest, batches = _read_target(target, manifest, configs, active, labels, records, population,
                                       settings, original, source_configs)
        if not writing:
            report(f"{action}: {len(records)} historical batches, {len(batches)} verified target batches")
            return
        if digest is not None and not resume:
            raise ValueError("Target already initialized; use --resume")
        if action == "build" and not records.keys() <= batches.keys():
            raise ValueError("Complete the reserved historical migration before quality build")
        if digest is None:
            path = target.runs / "manifest.json"
            _json_new(path, manifest)
            digest = integrity.sha256(path)
            _json_new(target.runs / "batches.json",
                      {"schema_version": 2, "manifest_sha256": digest, "batches": {}})
        run_id = uuid4().hex
        kind = "migrated" if action == "migrate" else "generated"
        run = {"schema_version": 1, "manifest_sha256": digest, "run_id": run_id,
               "kind": kind, "writer": writer}
        _json_new(target.runs / f"run-{run_id}.json", run)
        if action == "migrate":
            work = records
        else:
            work = {
                f"{split}/batch_{batch_id:05d}.pt": {"split": split, "batch_id": batch_id}
                for split, config in configs.items()
                for batch_id in range((config["galaxy_count"] + config["batch_size"] - 1)
                                      // config["batch_size"])
                if f"{split}/batch_{batch_id:05d}.pt" not in records
            }
        for key, source in work.items():
            if key in batches:
                continue
            split, batch_id = source["split"], source["batch_id"]
            with failure_context("quality_cache_batch", split=split, batch_id=batch_id, run_id=run_id):
                size = configs[split]["batch_size"]
                section = slice(batch_id * size, (batch_id + 1) * size)
                indices, rows = active[split]
                if kind == "migrated":
                    data = migration.prepare_migrated_batch(
                        settings.cache / split, source, source_configs[split], configs[split],
                        labels[indices[section]], original[split][1][section], rows[section])
                else:
                    data = _generate_batch(handler, indices[section], labels, rows[section], configs[split])
                directory = target.cache / split
                directory.mkdir(exist_ok=True)
                integrity.validate_batch(directory, configs[split], batch_id, labels[indices[section]],
                                         rows[section], stream=BytesIO(data))
                config_path = directory / "config.json"
                if integrity.entry_type(config_path) is None:
                    _json_new(config_path, configs[split])
                handler.check_source_unchanged()
                build.check_sources(settings, source_snapshot)
                migration._check_paths(settings, target.cache, quality)
                _recheck_inputs(settings, quality, refs, dataset)
                build.verified_bytes(target.runs / "manifest.json", digest)
                if not integrity.strict_equal(integrity.read_record(config_path), configs[split]):
                    raise ValueError(f"Quality configuration changed before publication: {config_path}")
                if (kind == "migrated"
                        and len(build.verified_bytes(settings.cache / key, source["sha256"]).getbuffer())
                        != source["size"]):
                    raise ValueError(f"Historical batch size changed before publication: {key}")
                path = target.cache / key
                _publish_new(path, data)
                record = integrity.batch_record(target.cache, split, batch_id, configs[split],
                                                indices, labels, rows)
                if record["sha256"] != hashlib.sha256(data).hexdigest():
                    raise ValueError(f"Published batch bytes differ: {key}")
                origin = {"kind": kind, "run_id": run_id}
                if kind == "migrated":
                    origin.update(source=source, migration_version=migration.MIGRATION_VERSION,
                                  compatibility_version=migration.COMPATIBILITY_VERSION)
                batches[key] = {"record": record, "origin": origin}
                integrity.atomic_json(target.runs / "batches.json",
                                      {"schema_version": 2, "manifest_sha256": digest, "batches": batches})
                report(f"{kind}: {key} ({record['graph_count']} graphs)")


def _recheck_inputs(settings, quality, refs, dataset):
    snapshots = {
        settings.runs / "manifest.json": refs.historical_manifest,
        settings.runs / "batches.json": refs.historical_ledger,
        quality / "dataset_manifest.json": refs.quality_manifest,
        **{quality / name: digest for name, digest in dataset["artifact_sha256"].items()},
        **{settings.root / project_paths.CACHE / "splits" / name: digest
           for name, digest in settings.artifact_hashes.items()},
    }
    for path, digest in snapshots.items():
        build.verified_bytes(path, digest)


def _generate_batch(handler, indices, labels, rows, config):
    from io import BytesIO
    import numpy as np
    import torch
    from Source.GalaxyGraphBuilder import build_galaxy_dataset

    images, selected_labels, *_ = handler.selectByIndices(indices)
    if not np.array_equal(selected_labels, labels[indices]):
        raise ValueError("Generated batch labels differ from the canonical source")
    graphs = build_galaxy_dataset(images, selected_labels, rows, **config["graph_params"])
    buffer = BytesIO()
    torch.save(graphs, buffer)
    return buffer.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "preflight", "migrate", "build"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--historical-manifest-sha256", required=True)
    parser.add_argument("--historical-ledger-sha256", required=True)
    parser.add_argument("--quality-manifest-sha256", required=True)
    parser.add_argument("--hdf5-sha256")
    parser.add_argument("--split-sha256")
    parser.add_argument("--preprocessing-sha256")
    parser.add_argument("--split-counts", type=int, nargs=3, metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    writing = args.action in {"migrate", "build"}
    if writing != args.execute or args.resume and not writing:
        parser.error("Writer actions require --execute; --resume applies only to writer actions")
    settings = build.Settings(args.root.absolute())
    if args.split_counts is not None and any(count <= 0 for count in args.split_counts):
        parser.error("--split-counts must be positive")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    artifacts = settings.artifact_hashes.copy()
    for name, digest in (("dataset_splits.npz", args.split_sha256),
                         ("metadata_preprocessing.joblib", args.preprocessing_sha256)):
        if digest is not None:
            artifacts[name] = digest
    settings = replace(
        settings, artifact_hashes=artifacts, source_hash=args.hdf5_sha256 or settings.source_hash,
        counts=dict(zip(build.SPLITS, args.split_counts, strict=True))
        if args.split_counts is not None else settings.counts,
        batch_size=args.batch_size if args.batch_size is not None else settings.batch_size,
    )
    target = Target(settings.root / project_paths.CACHE / "graphs_v2_quality_v1", settings.min_ram, settings.min_disk)
    refs = migration.References(args.historical_manifest_sha256, args.historical_ledger_sha256,
                                args.quality_manifest_sha256)
    try:
        _migrate(settings, target, settings.root / project_paths.CACHE / "splits" / "quality_v1", refs,
                 args.action, args.resume, print)
    except KeyboardInterrupt:
        print("Interrupted; verified progress is recorded in the batch ledger.", file=sys.stderr)
        return 130
    except Exception as error:
        print(read_failure_context(error), file=sys.stderr)
        traceback.print_exception(error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
