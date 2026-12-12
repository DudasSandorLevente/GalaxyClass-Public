"""Generate a fresh public quality cache from an independently pinned input plan."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from uuid import uuid4

from scripts import build_graph_cache as build
from scripts import graph_cache_audit as audit
from scripts import graph_cache_integrity as integrity
from scripts import migrate_graph_cache as generation
from scripts import public_quality as public
from scripts import validate_graph_cache as validator


def clean_head(settings, expected):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=settings.root).decode().strip()

    if (Path(git("rev-parse", "--show-toplevel")) != settings.root
            or git("rev-parse", "HEAD") != expected):
        raise ValueError("Writer Git root or HEAD differs from plan")
    if git("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"):
        raise ValueError("Dirty writer checkout")


def check_inputs(paths, plan, inputs):
    inputs["handler"].check_source_unchanged()
    for directory, pins in ((paths.quality_dir.parent, plan["canonical"]),
                            (paths.quality_dir, plan["quality_artifacts"])):
        for name, key in (("dataset_splits.npz", "split_sha256"),
                          ("metadata_preprocessing.joblib", "preprocessing_sha256"),
                          ("dataset_manifest.json", "manifest_sha256")):
            if key in pins:
                integrity.read_snapshot(validator.plain_path(directory, name, "file"), pins[key])


def publish_ledger(path, ledger, previous):
    # Log the intended checkpoint before rename, so an external supervisor can retain both pins.
    data = (json.dumps(ledger, indent=2, sort_keys=True) + "\n").replace("\n", os.linesep).encode()
    digest = hashlib.sha256(data).hexdigest()
    print(f"next-ledger-sha256={digest}", flush=True)
    if previous is None:
        generation._publish_new(path, data)
    else:
        integrity.read_snapshot(path, previous)
        integrity.atomic_json(path, ledger)
    integrity.read_snapshot(path, digest)
    print(f"ledger-sha256={digest}", flush=True)
    return digest


def verify_graphs(root, inputs, record, data):
    split, batch_id = record["split"], record["batch_id"]
    cfg = inputs["configs"][split]
    indices, rows = inputs["active"][split]
    start = batch_id * cfg["batch_size"]
    section = slice(start, start + record["graph_count"])
    integrity.validate_batch(root / split, cfg, batch_id, inputs["labels"][indices[section]], rows[section],
                             stream=BytesIO(data), validate_graph=lambda _, graph, label, row:
                             audit._graph_values(graph, label, row, cfg["graph_params"]["neuron_count"]))


def verify_state(paths, inputs, manifest, population, pin, lock, *, complete=False):
    root = paths.cache_dir
    files = audit.inventory(root, lock)
    digest = files.get("_runs/manifest.json", (None, None))[1]
    if not digest:
        raise ValueError("Non-resumable cache: missing writer manifest")
    if files.get("_runs/batches.json", (None, None))[1] != pin:
        raise ValueError("Non-resumable ledger: missing or untrusted SHA-256")
    saved = integrity.read_verified_json(root / "_runs/manifest.json", digest)
    if not integrity.strict_equal(saved, manifest):
        raise ValueError("Non-resumable writer provenance or manifest mismatch")
    ledger = integrity.read_verified_json(root / "_runs/batches.json", pin)
    public.check_ledger(ledger, digest, inputs, population, complete=complete)
    accepted = dict(ledger["batches"])
    pending = ledger["pending"]
    if pending is not None and pending["record"]["path"] in files:
        accepted[pending["record"]["path"]] = pending
    public.check_layout(root, files, inputs["configs"], accepted)
    for key, entry in accepted.items():
        record = entry["record"]
        data, _ = integrity.read_snapshot(root / key, record["sha256"], expected_size=record["size"], bounded=True)
        verify_graphs(root, inputs, record, data)
    if audit.inventory(root, lock) != files:
        raise ValueError("Cache changed during writer verification")
    return ledger, accepted, digest


def generate(paths, plan, settings, lock, resume_pin):
    root = paths.cache_dir
    runs = root / "_runs"
    ledger_path = runs / "batches.json"
    clean_head(settings, plan["git_commit"])
    snapshot = build.capture_sources(settings)
    with validator.checked_dataset(paths, plan) as inputs:
        configs = inputs["configs"]
        writer = build.provenance(settings, configs, snapshot)
        writer["diagnostics"].update(origins={})
        manifest = public.manifest_for(settings, plan, configs, writer)
        population = dict(canonical_size=inputs["handler"].size, active_size=plan["cache"]["graphs"],
                          split_sizes={s: c["galaxy_count"] for s, c in configs.items()},
                          excluded_indices=plan["quality"]["excluded_indices"])

        def guard():
            validator.plain_path(paths.root, runs, "directory")
            integrity._check_reader_handle(runs / "writer.lock", lock)
            clean_head(settings, snapshot[0])
            build.check_sources(settings, snapshot)
            check_inputs(paths, plan, inputs)
            if integrity.entry_type(runs / "manifest.json") != "file":
                raise ValueError("Non-resumable cache: missing writer manifest")
            if not integrity.strict_equal(integrity.read_record(runs / "manifest.json"), manifest):
                raise ValueError("Writer manifest changed")
            for split, config in configs.items():
                path = validator.plain_path(root, Path(split) / "config.json", "file")
                if not integrity.strict_equal(integrity.read_record(path), config):
                    raise ValueError(f"Configuration changed: {split}")

        build.check_sources(settings, snapshot)
        clean_head(settings, snapshot[0])
        if resume_pin is None:
            if set(root.iterdir()) != {runs} or set(runs.iterdir()) != {runs / "writer.lock"}:
                raise ValueError("Cache already initialized or non-resumable; explicit --resume required")
            for split, config in configs.items():
                (root / split).mkdir()
                generation._json_new(root / split / "config.json", config)
            # The immutable manifest commits initialization after configs and the empty ledger.
            raw = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
            digest = hashlib.sha256(raw).hexdigest()
            resume_pin = publish_ledger(ledger_path, dict(schema_version=3, profile=validator.PUBLIC_PROFILE,
                                         manifest_sha256=digest, batches={}, pending=None), None)
            generation._publish_new(runs / "manifest.json", raw)
        guard()
        ledger, accepted, digest = verify_state(paths, inputs, manifest, population, resume_pin, lock)
        pin = resume_pin
        if ledger["pending"] is not None:
            # Only a pinned, fully verified publication can be promoted. Missing bytes are regenerated.
            guard()
            ledger.update(batches=accepted, pending=None)
            pin = publish_ledger(ledger_path, ledger, pin)
        run_id = uuid4().hex
        for key in public.batch_order(configs):
            if key in ledger["batches"]:
                continue
            build.resources(generation.Target(root, settings.min_ram, settings.min_disk))
            split, filename = key.split("/")
            batch_id = int(Path(filename).stem.split("_")[1])
            config = configs[split]
            indices, rows = inputs["active"][split]
            size = config["batch_size"]
            section = slice(batch_id * size, (batch_id + 1) * size)
            data = generation._generate_batch(inputs["handler"], indices[section], inputs["labels"], rows[section], config)
            record = dict(split=split, batch_id=batch_id, path=key, size=len(data),
                          sha256=hashlib.sha256(data).hexdigest(), graph_count=len(indices[section]),
                          indices=indices[section].tolist(), fingerprint=config["fingerprint"])
            verify_graphs(root, inputs, record, data)
            guard()
            integrity.read_snapshot(runs / "manifest.json", digest)
            validator.plain_path(root, key, None)
            entry = dict(record=record, origin=dict(kind="generated", run_id=run_id))
            print(f"publishing {key} run={run_id}", flush=True)
            ledger["pending"] = entry
            pin = publish_ledger(ledger_path, ledger, pin)
            validator.plain_path(root, key, None)
            generation._publish_new(root / key, data)
            integrity.read_snapshot(root / key, record["sha256"], expected_size=len(data), bounded=True)
            integrity._check_reader_handle(runs / "writer.lock", lock)
            integrity.read_snapshot(runs / "manifest.json", digest)
            ledger["pending"] = None
            ledger["batches"][key] = entry
            pin = publish_ledger(ledger_path, ledger, pin)
            print(f"generated {key} run={run_id}", flush=True)
        guard()
        verify_state(paths, inputs, manifest, population, pin, lock, complete=True)
        guard()
        print(f"verified {len(ledger['batches'])} batches; ledger-sha256={pin}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--resume", metavar="TRUSTED_LEDGER_SHA256")
    args = parser.parse_args(argv)
    root = Path.cwd()
    cache = root / validator.PUBLIC_CACHE
    path = validator.plain_path(root, args.plan, "file")
    if path.is_relative_to(cache):
        raise ValueError("Plan must be external to cache")
    validator.hex_value(args.plan_sha256, "plan SHA-256")
    plan = integrity.read_verified_json(path, args.plan_sha256)
    validator.validate_references(plan, plan=True)
    settings = public.settings_for(root, plan)
    clean_head(settings, plan["git_commit"])
    paths = SimpleNamespace(root=root, cache_dir=cache,
                            quality_dir=validator.plain_path(root, "cache/splits/quality_v1", "directory"))
    if args.resume is not None:
        validator.hex_value(args.resume, "resume ledger SHA-256")
        validator.plain_path(cache, "_runs/writer.lock", "file")
    else:
        validator.plain_path(root, cache.parent, "directory")
        if integrity.entry_type(cache) is None:
            cache.mkdir()
        validator.plain_path(root, cache, "directory")
        if any(cache.iterdir()):
            raise ValueError("Nonempty public cache requires explicit --resume and trusted ledger SHA-256")
        (cache / "_runs").mkdir()
    with integrity.writer_lock(cache / "_runs/writer.lock") as lock:
        generate(paths, plan, settings, lock, args.resume)


if __name__ == "__main__":
    main()
