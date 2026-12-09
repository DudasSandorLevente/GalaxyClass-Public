"""Build persistent V2 caches. Exit codes: 0 success, 1 failure, 2 usage, 130 interrupted."""

import argparse
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
import hashlib
import io
import importlib.metadata
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from uuid import uuid4

from scripts import project_paths
from source.GraphDiagnostics import add_failure_context, failure_context, read_failure_context


SPLITS = {"train": "train", "validation": "val", "test": "test"}
ARTIFACT_HASHES = {
    "dataset_splits.npz": "bb5659dca33e18281273e19cf022a4434d155458d281aa1fd5c9a9de7c44c375",
    "metadata_preprocessing.joblib": "d6e1ae4e4c2f4bd792b6500571f831f0a460734f94b387cc503c8212937935bd",
}
SOURCE_HASH = "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571"
GRAPH_PARAMS = dict(neuron_count=80, blur=5, bottom=50, top=255,
                    window_half_size=4, density_window=4)
DEPENDENCIES = ("numpy", "scipy", "opencv-python", "h5py", "torch",
                "torch-geometric", "scikit-learn", "joblib", "matplotlib")
IMPORTED_PACKAGES = ("numpy", "scipy", "cv2", "h5py", "torch", "torch_geometric",
                     "sklearn", "joblib", "matplotlib", "IPython", "psutil")


@dataclass(frozen=True)
class Settings:
    root: Path
    artifact_hashes: dict = field(default_factory=lambda: ARTIFACT_HASHES.copy())
    source_hash: str = SOURCE_HASH
    counts: dict = field(default_factory=lambda: dict(train=12415, validation=2660, test=2661))
    graph_params: dict = field(default_factory=lambda: GRAPH_PARAMS.copy())
    batch_size: int = 25
    min_ram: int = 2 * 1024**3
    min_disk: int = 256 * 1024**2

    @property
    def cache(self):
        return self.root / project_paths.CACHE / "graphs_v2"

    @property
    def runs(self):
        return self.cache / "_runs"


def selected_splits(split):
    return tuple(SPLITS) if split == "all" else (split,)


def resources(settings):
    import psutil

    target = next(path for path in (settings.cache, *settings.cache.parents) if path.exists())
    available = psutil.virtual_memory().available
    free = shutil.disk_usage(target).free
    if available < settings.min_ram or free < settings.min_disk:
        raise RuntimeError(f"Insufficient resources: RAM {available}/{settings.min_ram}, "
                           f"disk {free}/{settings.min_disk} bytes")
    return available, free


def check_directories(settings):
    from scripts.graph_cache_integrity import entry_type

    for path in (settings.root, settings.root / project_paths.CACHE, settings.cache, settings.runs):
        if entry_type(path) not in (None, "directory"):
            raise ValueError(f"Expected directory: {path}")


def status(settings, split="all"):
    """Inspect administrative data only. A concurrent writer can change the snapshot.

    This and preflight do not write cache files. Use Python -B to suppress bytecode files.
    """
    from scripts.graph_cache_integrity import entry_type, inspect_split

    print("Status snapshot only; a concurrent writer may be active. No HDF5 or batch hashes or contents checked.")
    manifest_present = ledger_present = False
    errors = []
    try:
        check_directories(settings)
        manifest_present = entry_type(settings.runs / "manifest.json") == "file"
        ledger_present = entry_type(settings.runs / "batches.json") == "file"
        manifest, ledger = read_admin(settings)
    except (ValueError, OSError) as error:
        errors.append(str(error))
        manifest = ledger = None

    for name in selected_splits(split):
        directory = settings.cache / name
        count = (settings.counts[name] + settings.batch_size - 1) // settings.batch_size
        expected = {f"batch_{i:05d}.pt" for i in range(count)}
        local_errors = errors.copy()
        entries = {}
        try:
            kind = entry_type(directory)
            if kind == "directory":
                entries = {path.name: entry_type(path) for path in directory.iterdir()}
            elif kind is not None:
                raise ValueError(f"Invalid split directory: {directory}")
            if manifest is not None:
                inspect_split(settings.cache, name, manifest["splits"][name], None, None, None,
                              ledger["batches"])
        except (ValueError, OSError) as error:
            local_errors.append(str(error))
        present = {key for key in expected if entries.get(key) == "file"}
        config = entries.get("config.json") == "file"
        anomalies = set(entries) - present - ({"config.json"} if config else set())
        if local_errors or anomalies or (entries and not (config and manifest_present and ledger_present)):
            state = "possible intervention required (recheck without an active writer)"
        elif not entries:
            state = "not started"
        elif len(present) != count:
            state = "apparently partial"
        else:
            state = "all batch files present; contents unchecked"
        print(f"{name}: {state}; galaxies={settings.counts[name]}, batches={len(present)}/{count}, "
              f"missing={count-len(present)}, config={config}, manifest={manifest_present}, "
              f"ledger={ledger_present}, unexpected={sorted(anomalies)}, diagnostics={local_errors}")
    if not errors and entry_type(settings.runs / "validation.json") == "file":
        print("Prior validation record present; its contents and applicability were not checked.")


def verified_bytes(path, expected):
    from scripts.graph_cache_integrity import entry_type

    if entry_type(path) != "file":
        raise ValueError(f"Missing artifact: {path}")
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Artifact SHA-256 mismatch: {path}")
    return io.BytesIO(contents)


def source_hashes(settings):
    from scripts.graph_cache_integrity import entry_type

    hashes = {}
    for area in ("source", "scripts"):
        directory = settings.root / area
        if entry_type(directory) not in (None, "directory"):
            raise ValueError(f"Invalid source directory: {directory}")
        for path in sorted(directory.rglob("*.py")):
            if entry_type(path) != "file" or path.resolve() != path:
                raise ValueError(f"Invalid source path: {path}")
            hashes[path.relative_to(settings.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def capture_sources(settings):
    """Verify the actual source bytes against HEAD using Git's clean filters."""
    def git(*args, **kwargs):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=settings.root, **kwargs)

    commit = git("rev-parse", "HEAD").decode().strip()
    head = {}
    for entry in git("ls-tree", "-rz", commit, "--", "source", "scripts").decode().split("\0"):
        if entry:
            description, name = entry.split("\t", 1)
            if name.endswith(".py"):
                mode, kind, blob = description.split()
                if kind != "blob" or mode not in ("100644", "100755"):
                    raise ValueError(f"Invalid HEAD source: {name}")
                head[name] = blob
    hashes = source_hashes(settings)
    if hashes.keys() != head.keys():
        raise ValueError("Missing or untracked Python source in source or scripts")
    if git("diff", "--cached", "--name-only", commit, "--", "source", "scripts"):
        raise ValueError("Commit staged generation source changes before building a persistent cache")
    for name, expected in head.items():
        contents = (settings.root / name).read_bytes()
        blob = git("hash-object", f"--path={name}", "--stdin", input=contents).decode().strip()
        if blob != expected or hashlib.sha256(contents).hexdigest() != hashes[name]:
            raise ValueError(f"Commit generation source changes before building a persistent cache: {name}")
    return commit, hashes


def check_sources(settings, snapshot, *, check_imports=True):
    _, hashes = snapshot
    if source_hashes(settings) != hashes:
        raise ValueError("Generation source files changed during execution")
    if check_imports:
        for name, module in tuple(sys.modules.items()):
            if name.startswith(("source.", "scripts.")):
                origin = getattr(module, "__file__", None)
                relative = name.replace(".", "/") + ".py"
                if origin is None or relative not in hashes or Path(origin).resolve() != settings.root / relative:
                    raise ValueError(f"Unexpected import origin for {name}: {origin}")
        if Path(__file__).resolve() != settings.root / "scripts/build_graph_cache.py":
            raise ValueError("CLI loaded outside the project")


def provenance(settings, configs, snapshot):
    import cv2
    import h5py
    import psutil
    import torch

    commit, hashes = snapshot
    return {
        "schema_version": 2, "git_commit": commit, "source_files": hashes,
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "platform": platform.platform(), "architecture": platform.machine(),
        "dependencies": {p: importlib.metadata.version(p) for p in (*DEPENDENCIES, "ipython")},
        "native": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                   "hip": torch.version.hip, "hdf5": h5py.version.hdf5_version,
                   "opencv": cv2.__version__,
                   "opencv_build_sha256": hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest()},
        "diagnostics": {"psutil": psutil.__version__,
                        "origins": {name: str(getattr(sys.modules.get(name), "__file__", ""))
                                    for name in IMPORTED_PACKAGES if name in sys.modules}},
        "source_sha256": settings.source_hash, "artifact_sha256": settings.artifact_hashes,
        "splits": configs,
    }


@contextmanager
def checked_inputs(settings):
    from source.DataHandler import DataHandler
    from source.DatasetSplits import load_dataset_splits
    from source.MetadataPreprocessing import load_metadata_preprocessing, transform_metadata
    from source.GalaxyGraphBuilder import create_cache_fingerprint, _effective_graph_params
    from source.GraphCache import FORMAT_VERSION
    import numpy as np

    with failure_context("resource_check"):
        resources(settings)
    base = settings.root / project_paths.CACHE / "splits"
    with failure_context("canonical_artifact_check"):
        artifacts = {name: verified_bytes(base / name, digest)
                     for name, digest in settings.artifact_hashes.items()}
    with DataHandler(settings.root / project_paths.GALAXY) as handler:
        digest = handler.get_source_sha256()
        if digest != settings.source_hash:
            raise ValueError("HDF5 SHA-256 mismatch")
        splits = load_dataset_splits(artifacts["dataset_splits.npz"], dataset_size=handler.size)
        preprocessing = load_metadata_preprocessing(artifacts["metadata_preprocessing.joblib"])
        raw = handler.get_raw_metadata()
        configs, arrays = {}, {}
        params = _effective_graph_params(settings.graph_params)
        for name, key in SPLITS.items():
            indices, metadata = splits[key + "_indices"], splits[key + "_metadata"]
            if len(indices) != settings.counts[name]:
                raise ValueError(f"{name}: unexpected split size")
            if not np.array_equal(transform_metadata(raw[indices], preprocessing), metadata):
                raise ValueError(f"{name}: transformed metadata mismatch")
            arrays[name] = (indices, metadata)
            configs[name] = dict(format_version=FORMAT_VERSION, source_sha256=digest,
                                 batch_size=settings.batch_size, graph_params=params,
                                 galaxy_count=len(indices), fingerprint=create_cache_fingerprint(
                                     indices, metadata, settings.batch_size, params, source_sha256=digest))
        handler.check_source_unchanged()
        yield handler, arrays, configs


def validate_manifest(settings, value, *, historical_source_keys=False):
    from scripts.graph_cache_integrity import strict_equal
    from source.GraphCache import validate_sha256
    import re

    fields = {"schema_version", "git_commit", "source_files", "python", "implementation",
              "platform", "architecture", "dependencies", "native", "diagnostics",
              "source_sha256", "artifact_sha256", "splits"}
    if (value.keys() != fields or type(value["schema_version"]) is not int
            or value["schema_version"] != 2):
        raise ValueError("Invalid provenance manifest schema")
    for key in ("git_commit", "python", "implementation", "platform", "architecture"):
        if not isinstance(value[key], str) or not value[key]:
            raise ValueError(f"Invalid provenance field: {key}")
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", value["git_commit"]):
        raise ValueError("Invalid provenance Git commit")
    for field in ("source_files", "artifact_sha256", "dependencies", "native", "diagnostics", "splits"):
        if not isinstance(value[field], dict):
            raise ValueError(f"Invalid provenance field: {field}")
    if not value["source_files"]:
        raise ValueError("Missing provenance source files")
    source_directory = "Source" if historical_source_keys else "source"
    for name, digest in value["source_files"].items():
        path = Path(name)
        if (not path.parts or path.as_posix() != name or path.is_absolute() or path.drive
                or path.parts[0] not in (source_directory, "scripts") or ".." in path.parts
                or path.suffix != ".py"):
            raise ValueError(f"Invalid provenance source path: {name}")
        validate_sha256(digest, name)
    if (value["dependencies"].keys() != set(DEPENDENCIES) | {"ipython"}
            or any(not isinstance(v, str) or not v for v in value["dependencies"].values())):
        raise ValueError("Invalid provenance dependencies")
    native = value["native"]
    if (native.keys() != {"torch", "cuda", "hip", "hdf5", "opencv", "opencv_build_sha256"}
            or any(not isinstance(native[k], str) or not native[k]
                   for k in ("torch", "hdf5", "opencv"))
            or any(native[k] is not None and not isinstance(native[k], str) for k in ("cuda", "hip"))):
        raise ValueError("Invalid native runtime provenance")
    validate_sha256(native["opencv_build_sha256"], "OpenCV build")
    diagnostic = value["diagnostics"]
    if (diagnostic.keys() != {"psutil", "origins"} or not isinstance(diagnostic["psutil"], str)
            or not isinstance(diagnostic["origins"], dict)
            or any(k not in IMPORTED_PACKAGES or not isinstance(v, str)
                   for k, v in diagnostic["origins"].items())):
        raise ValueError("Invalid runtime diagnostics")
    if (value["source_sha256"] != settings.source_hash
            or value["artifact_sha256"] != settings.artifact_hashes or value["splits"].keys() != SPLITS.keys()):
        raise ValueError("Incompatible provenance input references")
    from source.GalaxyGraphBuilder import _effective_graph_params
    from source.GraphCache import FORMAT_VERSION

    params = _effective_graph_params(settings.graph_params)
    for name, config in value["splits"].items():
        if not isinstance(config, dict):
            raise ValueError(f"Invalid manifest config: {name}")
        fingerprint = validate_sha256(config.get("fingerprint"), f"{name} fingerprint")
        expected = dict(format_version=FORMAT_VERSION, source_sha256=settings.source_hash,
                        fingerprint=fingerprint, batch_size=settings.batch_size,
                        graph_params=params, galaxy_count=settings.counts[name])
        if not strict_equal(config, expected):
            raise ValueError(f"Invalid manifest config: {name}")


def read_admin(settings):
    from scripts.graph_cache_integrity import entry_type, read_record, sha256, validate_records

    manifest_path = settings.runs / "manifest.json"
    ledger_path = settings.runs / "batches.json"
    for directory in (settings.cache, settings.runs):
        if directory.is_dir():
            for path in directory.iterdir():
                kind = entry_type(path)
                if directory == settings.cache:
                    if path.name not in {*SPLITS, "_runs"} or kind != "directory":
                        raise ValueError(f"Unexpected cache entry: {path}")
                elif kind != "file" or not (
                    path.name in {"manifest.json", "batches.json", "writer.lock", "validation.json"}
                    or path.name.startswith("run-") and path.suffix == ".log"
                ):
                    raise ValueError(f"Unexpected run entry: {path}")
    if entry_type(manifest_path) is None:
        if any((settings.cache / name).exists() for name in SPLITS) or entry_type(ledger_path) is not None:
            raise ValueError("Missing provenance manifest for existing cache")
        return None, None
    manifest = read_record(manifest_path)
    from scripts.graph_cache_migration import HISTORICAL_REVISION

    validate_manifest(settings, manifest, historical_source_keys=manifest.get("git_commit") == HISTORICAL_REVISION)
    ledger = read_record(ledger_path)
    if (set(ledger) != {"schema_version", "manifest_sha256", "batches"}
            or type(ledger["schema_version"]) is not int or ledger["schema_version"] != 1
            or ledger["manifest_sha256"] != sha256(manifest_path)):
        raise ValueError("Invalid or incompatible batch ledger")
    validate_records(ledger["batches"], manifest["splits"])
    return manifest, ledger


def inspect_cache(settings, names, manifest, arrays, configs, labels):
    from scripts.graph_cache_integrity import inspect_split, strict_equal, validate_records

    saved, ledger = read_admin(settings)
    records = {} if ledger is None else ledger["batches"]
    if saved is not None:
        ignored = {"git_commit", "diagnostics"}
        if not strict_equal({k: v for k, v in saved.items() if k not in ignored},
                            {k: v for k, v in manifest.items() if k not in ignored}):
            raise ValueError("Incompatible provenance manifest")
        validate_records(records, configs, arrays)
    for name in names:
        indices, metadata = arrays[name]
        inspect_split(settings.cache, name, configs[name], indices, labels, metadata, records)
    return ledger


@contextmanager
def run_log(settings):
    run_id = uuid4().hex
    logger = logging.Logger(run_id, level=logging.INFO)
    handler = logging.FileHandler(settings.runs / f"run-{run_id}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter(f"%(asctime)s {run_id} %(message)s"))
    logger.addHandler(handler)

    def report(message):
        print(message)
        logger.info(message)

    try:
        yield report
    except Exception as error:
        add_failure_context(error, run_id=run_id)
        try:
            logger.error("Build failed", exc_info=True)
        except Exception:
            # The CLI still reports the original exception to stderr.
            pass
        raise
    finally:
        original_error = sys.exception()
        try:
            try:
                logger.removeHandler(handler)
            finally:
                handler.close()
        except Exception as error:
            if original_error is None:
                raise
            with suppress(Exception):
                add_failure_context(original_error, log_close_error=str(error))


def note_batch_state(error, settings):
    """Best-effort file/ledger diagnosis, without loading graphs or replacing the error."""
    try:
        from source.GraphCache import batch_path

        context = read_failure_context(error)
        if "batch_path" not in context:
            return
        path = Path(context["batch_path"])
        parts = path.relative_to(settings.cache).parts
        if len(parts) != 2 or parts[0] not in SPLITS:
            return
        split, name = parts
        if not name.startswith("batch_") or not name.endswith(".pt") or not name[6:-3].isascii():
            return
        if not name[6:-3].isdecimal():
            return
        batch_id = int(name[6:-3])
        if (path != batch_path(settings.cache / split, batch_id)
                or context.get("split", split) != split
                or type(context.get("batch_index", batch_id)) is not int
                or context.get("batch_index", batch_id) != batch_id):
            return
        try:
            state = _observed_batch_state(settings, path, split, batch_id)
        except Exception:
            state = "unknown"
        add_failure_context(error, batch_state=state)
    except Exception:
        # Even custom exception accessors or a failing note writer are diagnostic only.
        pass


def _observed_batch_state(settings, path, split, batch_id):
    from source.GraphCache import validate_sha256
    from scripts.graph_cache_integrity import entry_type, file_signature

    def signature():
        kind = entry_type(path)
        if kind is None:
            return None
        if kind != "file":
            raise ValueError("Expected a regular batch file")
        return file_signature(path.stat())

    before = signature()
    _, ledger = read_admin(settings)
    records = {} if ledger is None else ledger["batches"]
    key = path.relative_to(settings.cache).as_posix()
    if signature() != before:
        return "unknown"
    if key not in records:
        return "not_published" if before is None else "published_not_ledgered"
    record = records[key]
    if (before is None or record["split"] != split or type(record["batch_id"]) is not int
            or record["batch_id"] != batch_id or record["path"] != key
            or type(record["size"]) is not int or record["size"] != before[2]):
        return "unknown"
    expected_digest = validate_sha256(record["sha256"], "Batch digest")
    with path.open("rb") as stream:
        opened = file_signature(os.fstat(stream.fileno()))
        # As in batch_record, Windows can report different ctime for path and handle.
        if opened[:4] != before[:4]:
            return "unknown"
        actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_digest != expected_digest or file_signature(os.fstat(stream.fileno())) != opened:
            return "unknown"
    return "published_and_ledgered" if signature() == before else "unknown"


def build_batches(settings, handler, names, arrays, configs, labels, ledger, report, guard, completed):
    from source.GalaxyGraphBuilder import build_and_cache_dataset
    from scripts.graph_cache_integrity import atomic_json, batch_record

    records = ledger["batches"]
    prior = [r for key, r in records.items() if key.split("/")[0] in names]
    previous_graphs = sum(r["graph_count"] for r in prior)
    total_graphs = sum(settings.counts[name] for name in names)
    total_batches = sum((settings.counts[name]+settings.batch_size-1)//settings.batch_size for name in names)
    started = time.perf_counter()
    new_graphs, new_batches = 0, 0
    for name in names:
        report(f"{name}: verified existing batches={sum(r['split'] == name for r in prior)}")
    for name in names:
        indices, metadata = arrays[name]
        cfg = configs[name]

        def before(batch_id, size, path):
            with failure_context("resource_check"):
                resources(settings)
            guard()

        def progress(batch_id, size, status, path):
            nonlocal new_graphs, new_batches
            if status == "existing":
                return
            guard()
            with failure_context("published_batch_validation"):
                record = batch_record(settings.cache, name, batch_id, cfg, indices, labels, metadata)
            guard()
            updated = {**records, record["path"]: record}
            with failure_context("ledger_update"):
                atomic_json(settings.runs / "batches.json", {**ledger, "batches": updated})
            records[record["path"]] = record
            new_batches += 1
            new_graphs += size
            completed.append(record["path"])
            last = record["path"]
            elapsed = time.perf_counter() - started
            done_graphs = previous_graphs + new_graphs
            rate = new_graphs / elapsed
            eta = f"{(total_graphs-done_graphs)/rate:.1f}s" if new_batches >= 2 else "pending"
            local = [r for r in records.values() if r["split"] == name]
            report(f"{name}: verified {last}; split graphs "
                   f"{sum(r['graph_count'] for r in local)}/{len(indices)}, batches "
                   f"{len(local)}/{(len(indices)+settings.batch_size-1)//settings.batch_size}; "
                   f"total graphs {done_graphs}/{total_graphs} ({done_graphs/total_graphs:.1%}), "
                   f"batches {len(prior)+new_batches}/{total_batches}; "
                   f"existing/new batches {len(prior)}/{new_batches}; "
                   f"elapsed {elapsed:.1f}s, {rate:.2f} new graphs/s, ETA {eta}")

        with failure_context("split_build", split=name):
            build_and_cache_dataset(handler, indices, metadata, settings.cache / name,
                                    batch_size=settings.batch_size, before_batch=before, split_name=name,
                                    before_publish=lambda *_: guard(), progress_callback=progress, **cfg["graph_params"])
    report(f"Build complete: verified {previous_graphs+new_graphs}/{total_graphs} graphs, "
           f"{len(prior)+new_batches}/{total_batches} batches, {new_batches} new; "
           f"{time.perf_counter()-started:.1f}s. Full validation is separate.")


def interruption_summary(settings, names, initial, completed, ledger, started, report):
    records = {k: v for k, v in ledger["batches"].items() if v["split"] in names}
    new_keys = records.keys() - initial
    pending = new_keys - set(completed)
    last = next(iter(pending)) if len(pending) == 1 else (
        completed[-1] if completed and not pending else "unknown" if new_keys else "none")
    total_graphs = total_batches = done_graphs = prior_graphs = 0
    for name in names:
        local = {k: v for k, v in records.items() if v["split"] == name}
        done = sum(v["graph_count"] for v in local.values())
        prior = sum(v["graph_count"] for k, v in local.items() if k in initial)
        size = settings.counts[name]
        batches = (size + settings.batch_size - 1) // settings.batch_size
        new = len(local.keys() - initial)
        report(f"{name}: {done}/{size} verified graphs ({prior} prior, {done-prior} new), "
               f"{len(local)}/{batches} verified batches ({len(local)-new} prior, {new} new); "
               f"{size-done} graphs and {batches-len(local)} batches remaining")
        total_graphs += size
        total_batches += batches
        done_graphs += done
        prior_graphs += prior
    report(f"Interrupted: {done_graphs}/{total_graphs} verified graphs "
           f"({prior_graphs} prior, {done_graphs-prior_graphs} new), "
           f"{len(records)}/{total_batches} verified batches "
           f"({len(records)-len(new_keys)} prior, {len(new_keys)} new); "
           f"remaining {total_graphs-done_graphs} graphs and {total_batches-len(records)} batches; "
           f"last newly verified batch={last}; {time.perf_counter()-started:.1f}s")


def execute(settings, action, split="all", resume=False):
    from scripts.graph_cache_integrity import atomic_json, sha256, writer_lock

    if action == "status":
        return status(settings, split)
    names = selected_splits(split)
    with failure_context("directory_check", action=action, requested_split=split):
        check_directories(settings)

    def prepare(report):
        with failure_context("provenance_check"):
            snapshot = capture_sources(settings)

        def guard():
            with failure_context("provenance_check"):
                check_sources(settings, snapshot)

        with checked_inputs(settings) as (handler, arrays, configs):
            guard()
            with failure_context("provenance_check"):
                manifest = provenance(settings, configs, snapshot)
            guard()
            with failure_context("hdf5_labels"):
                labels = handler.get_labels()
            with failure_context("manifest_and_cache_check"):
                ledger = inspect_cache(settings, names, manifest, arrays, configs, labels)
            report(f"Preflight OK: {', '.join(names)}; HDF5={settings.source_hash}; "
                   f"fingerprints={ {name: configs[name]['fingerprint'] for name in names} }")
            if action == "preflight":
                return
            if ledger is not None and not resume:
                raise ValueError("Existing generation requires explicit --resume")
            if ledger is None and resume:
                raise ValueError("No existing generation to resume")
            if ledger is None:
                path = settings.runs / "manifest.json"
                with failure_context("manifest_publication"):
                    atomic_json(path, manifest)
                    ledger = {"schema_version": 1, "manifest_sha256": sha256(path), "batches": {}}
                    atomic_json(settings.runs / "batches.json", ledger)
            report(f"Manifest SHA-256={ledger['manifest_sha256']}; resume={resume}; "
                   f"ledger entries={len(ledger['batches'])}")
            initial = set(ledger["batches"])
            completed = []
            started = time.perf_counter()
            try:
                build_batches(settings, handler, names, arrays, configs, labels, ledger, report,
                              guard, completed)
            except KeyboardInterrupt:
                try:
                    actual = inspect_cache(settings, names, manifest, arrays, configs, labels)
                    if actual is None:
                        raise ValueError("Generation records are missing")
                    interruption_summary(settings, names, initial, completed, actual, started, report)
                except (Exception, KeyboardInterrupt) as error:
                    with suppress(Exception):
                        report(f"Interrupted. Verified totals unavailable; inspect before resume: {error}")
                else:
                    with suppress(Exception):
                        report("Resume after a new preflight: "
                               f".\\.venv\\Scripts\\python.exe -m scripts.build_graph_cache build --split {split} --resume")
                raise

    if action == "preflight":
        with failure_context("preflight", action=action, requested_split=split):
            return prepare(print)
    with failure_context("build_setup", action=action, requested_split=split):
        settings.runs.mkdir(parents=True, exist_ok=True)
        with writer_lock(settings.runs / "writer.lock"), run_log(settings) as report:
            with failure_context("build", action=action, requested_split=split):
                try:
                    report(f"build split={split} resume={resume}")
                    return prepare(report)
                except KeyboardInterrupt:
                    with suppress(Exception):
                        report("Interrupted. Inspect the cache before running a conditional --resume.")
                    raise
                except Exception as error:
                    note_batch_state(error, settings)
                    raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for action in ("status", "preflight", "build"):
        command = subcommands.add_parser(action)
        command.add_argument("--split", choices=("all", *SPLITS), default="all")
        if action == "build":
            command.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        execute(Settings(Path(__file__).resolve().parents[1]), args.action, args.split,
                getattr(args, "resume", False))
    except KeyboardInterrupt:
        with suppress(Exception):
            print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        add_failure_context(error, stage=args.action, action=args.action, requested_split=args.split)
        try:
            traceback.print_exception(error, file=sys.stderr)
        except Exception:
            if sys.__stderr__ is not sys.stderr:
                with suppress(Exception):
                    traceback.print_exception(error, file=sys.__stderr__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
