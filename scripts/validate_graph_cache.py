"""Read-only input preparation for the graph cache validator."""

import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
from io import BytesIO
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import warnings

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import graph_cache_integrity as integrity, project_paths
from scripts.build_graph_cache import SPLITS
from source.GraphDiagnostics import failure_context


def fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names.split()):
        raise ValueError(f"Expected reference fields: {names}")


def integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid integer reference: {name}")
    return value


def hex_value(value, name, length=64):
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{length}}}", value) is None:
        raise ValueError(f"Invalid hexadecimal reference: {name}")


PUBLIC_PROFILE = "quality-v1-generated-v1"
PUBLIC_CACHE = project_paths.CACHE / "graphs_v2_quality_v1_public"


def validate_references(ref, *, plan=False):
    if not isinstance(ref, dict):
        raise ValueError("Invalid reference")
    public = ref.get("profile") == PUBLIC_PROFILE
    if public:
        fields(ref, "schema_version profile git_commit reference_id quality canonical quality_artifacts cache")
        integer(ref["schema_version"], "schema_version", 2, 2)
        hex_value(ref["git_commit"], "public writer commit", 40)
    elif plan or "profile" in ref:
        raise ValueError("Unsupported provenance profile")
    else:
        fields(ref, "schema_version reference_id quality canonical quality_artifacts cache historical")
        integer(ref["schema_version"], "schema_version", 1, 1)
    if not isinstance(ref["reference_id"], str) or not ref["reference_id"].strip():
        raise ValueError("Invalid reference_id")
    quality, canonical, artifacts, cache = (
        ref[key] for key in ("quality", "canonical", "quality_artifacts", "cache")
    )
    fields(quality, "dataset_version rule_version excluded_indices")
    if quality["dataset_version"] != "quality_v1" or quality["rule_version"] != "constant-rgb-v1":
        raise ValueError("Unsupported quality dataset or rule")
    fields(canonical, "graphs hdf5_size_bytes hdf5_sha256 split_sha256 preprocessing_sha256")
    population = integer(canonical["graphs"], "canonical.graphs", 1)
    integer(canonical["hdf5_size_bytes"], "hdf5_size_bytes", 1)
    excluded = quality["excluded_indices"]
    if not isinstance(excluded, list):
        raise ValueError("Expected excluded_indices list")
    for index in excluded:
        integer(index, "excluded index", 0, population - 1)
    if len(set(excluded)) != len(excluded):
        raise ValueError("Duplicate excluded index")

    fields(artifacts, "manifest_sha256 split_sha256 preprocessing_sha256")
    if public:
        fields(cache, "graphs batches batch_size graph_params splits" +
               ("" if plan else " manifest_sha256 ledger_sha256 run_ids"))
        if not plan:
            runs = cache["run_ids"]
            if not isinstance(runs, list) or not runs:
                raise ValueError("Missing generation runs")
            for run in runs:
                hex_value(run, "generated run", 32)
            if sorted(set(runs)) != runs:
                raise ValueError("Invalid generation run inventory")
        history = {}
    else:
        history = ref["historical"]
        fields(cache, "manifest_sha256 ledger_sha256 graphs batches batch_size graph_params splits origins")
        fields(history, "commit manifest_sha256 ledger_sha256 migrated_ranges")
    for section in (canonical, artifacts, cache, history):
        for key in section:
            if key.endswith("_sha256"):
                hex_value(section[key], key)
    if not public:
        hex_value(history["commit"], "historical.commit", 40)
    batch_size = integer(cache["batch_size"], "batch_size", 1)
    totals = tuple(integer(cache[key], f"cache.{key}", 1) for key in ("graphs", "batches"))
    if totals[0] != population - len(excluded):
        raise ValueError("Canonical and active populations differ from exclusions")
    params = cache["graph_params"]
    fields(params, "neuron_count blur bottom top window_half_size density_window")
    integer(params["neuron_count"], "neuron_count", 2)
    if integer(params["blur"], "blur", 1) % 2 == 0:
        raise ValueError("Blur must be odd")
    bottom = integer(params["bottom"], "bottom", 0, 254)
    integer(params["top"], "top", bottom + 1, 255)
    for key in ("window_half_size", "density_window"):
        integer(params[key], key, 1)

    splits = cache["splits"]
    fields(splits, "train validation test")
    for name, split in splits.items():
        fields(split, "graphs batches fingerprint")
        graphs = integer(split["graphs"], f"{name}.graphs", 1)
        batches = integer(split["batches"], f"{name}.batches", 1)
        if batches != (graphs + batch_size - 1) // batch_size:
            raise ValueError(f"Incorrect batch count: {name}")
        hex_value(split["fingerprint"], f"{name}.fingerprint")
    if public:
        if tuple(sum(item[key] for item in splits.values()) for key in ("graphs", "batches")) != totals:
            raise ValueError("Public split totals do not match cache totals")
        return
    origins = cache["origins"]
    fields(origins, "migrated generated")
    for name, origin in origins.items():
        fields(origin, "graphs batches run_id commit")
        for key in ("graphs", "batches"):
            integer(origin[key], f"{name}.{key}")
        hex_value(origin["commit"], f"{name}.commit", 40)
        hex_value(origin["run_id"], f"{name}.run_id", 32)
    for group in (splits, origins):
        if tuple(sum(item[key] for item in group.values()) for key in ("graphs", "batches")) != totals:
            raise ValueError("Split or origin totals do not match cache totals")

    ranges = history["migrated_ranges"]
    if not isinstance(ranges, list):
        raise ValueError("Expected migrated_ranges list")
    previous = (-1, -1)
    migrated_graphs = migrated_batches = 0
    for span in ranges:
        fields(span, "split first_batch last_batch source_fingerprint")
        name = span["split"]
        if not isinstance(name, str) or name not in splits:
            raise ValueError("Unknown migrated split")
        order = tuple(SPLITS).index(name)
        first = integer(span["first_batch"], "first_batch", 0, splits[name]["batches"] - 1)
        last = integer(span["last_batch"], "last_batch", first, splits[name]["batches"] - 1)
        if (order, first) <= previous:
            raise ValueError("Migrated ranges overlap or are out of order")
        previous = (order, last)
        hex_value(span["source_fingerprint"], "source_fingerprint")
        migrated_batches += last - first + 1
        migrated_graphs += min(splits[name]["graphs"], (last + 1) * batch_size) - first * batch_size
    if (migrated_graphs, migrated_batches) != tuple(origins["migrated"][key] for key in ("graphs", "batches")):
        raise ValueError("Migrated ranges do not match origin totals")


def load_references(path, *, expected_sha256=None):
    """Return the validated reference and the digest of the parsed bytes."""
    if expected_sha256 is not None:
        hex_value(expected_sha256, "reference SHA-256")
    data, digest = integrity.read_snapshot(path, expected_sha256)
    ref = integrity.decode_json_snapshot(data, path)
    validate_references(ref)
    if "profile" in ref and expected_sha256 is None:
        raise ValueError("Public profile requires an independent reference SHA-256")
    return ref, digest


def plain_path(base, value, kind, *, missing_is_unavailable=False):
    path = Path(value)
    if path.anchor.startswith(("\\\\?\\", "\\\\.\\")) or (path.anchor and not path.is_absolute()) or any(
        part == ".." or part.endswith((".", " ")) or ":" in part or os.path.isreserved(part)
        for part in path.parts if part != path.anchor
    ):
        raise ValueError(f"Unsafe path: {value}")
    path = base / path
    for parent in reversed(path.parents):
        entry = integrity.entry_type(parent)
        if entry is None and missing_is_unavailable:
            raise FileNotFoundError(f"Missing requested directory: {parent}")
        if entry != "directory":
            raise ValueError(f"Missing or invalid parent: {parent}")
    entry = integrity.entry_type(path)
    if entry != kind:
        if entry is None and missing_is_unavailable:
            raise FileNotFoundError(f"Missing requested input: {path}")
        raise ValueError(f"Unexpected path type or existence: {path}")
    existing = path.parent if kind is None else path
    if os.path.normcase(str(existing.resolve(strict=True))) != os.path.normcase(str(existing)):
        raise ValueError(f"Aliased path: {path}")
    return path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--reference-sha256")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path, default=project_paths.CACHE / "graphs_v2_quality_v1")
    parser.add_argument("--quality-dir", type=Path, default=project_paths.CACHE / "splits" / "quality_v1")
    parser.add_argument("--historical-cache-dir", type=Path)
    parser.add_argument("--physical-inventory", type=Path)
    parser.add_argument("--physical-inventory-sha256")
    parser.add_argument("--report-file", type=Path)
    args = parser.parse_args(argv)
    if (args.physical_inventory is None) != (args.physical_inventory_sha256 is None):
        parser.error("--physical-inventory and --physical-inventory-sha256 must be supplied together")
    if args.physical_inventory_sha256 is not None:
        try:
            hex_value(args.physical_inventory_sha256, "physical inventory")
        except ValueError as error:
            parser.error(str(error))
    return args


def resolve_paths(args):
    root = plain_path(Path.cwd(), args.root, "directory")
    args.root = root
    for name, kind in (
        ("references", "file"), ("cache_dir", "directory"), ("quality_dir", "directory"),
        ("historical_cache_dir", "directory"), ("physical_inventory", "file"), ("report_file", None),
    ):
        value = getattr(args, name)
        if value is not None:
            stage = {"historical_cache_dir": "historical_comparison",
                     "physical_inventory": "physical_continuity"}.get(name)
            if stage is None:
                setattr(args, name, plain_path(root, value, kind))
            else:
                with failure_context(stage):
                    setattr(args, name, plain_path(root, value, kind, missing_is_unavailable=True))
    caches = [args.cache_dir, args.quality_dir]
    if args.historical_cache_dir is not None:
        caches.append(args.historical_cache_dir)
    for offset, path in enumerate(caches):
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in caches[:offset]):
            raise ValueError(f"Overlapping artifact directories: {path}")
    galaxy, canonical = root / project_paths.GALAXY, root / project_paths.CACHE / "splits"
    for path in caches:
        if galaxy.is_relative_to(path) or path.is_relative_to(galaxy) or canonical.is_relative_to(path):
            raise ValueError(f"Artifact directory overlaps canonical inputs: {path}")
        if path != args.quality_dir and path.is_relative_to(canonical):
            raise ValueError(f"Cache directory overlaps canonical splits: {path}")
    protected = [galaxy, canonical, *caches]
    if args.report_file is not None and any(args.report_file.is_relative_to(path) for path in protected):
        raise ValueError(f"Report path overlaps protected artifacts: {args.report_file}")
    return args


@contextmanager
def cache_reader_locks(paths, *, historical_lock=None):
    paths = sorted(paths, key=lambda path: os.path.normcase(str(path)))
    if len(set(paths)) != len(paths):
        raise ValueError("Alias or duplicate cache locks")
    with ExitStack() as stack:
        streams = {}
        for path in paths:
            historical = path == historical_lock
            with failure_context("historical_comparison" if historical else "quality_lock"):
                name = plain_path(path.parent, path, "file", missing_is_unavailable=historical)
                streams[path] = stack.enter_context(integrity.reader_lock(name))
        yield streams


def _cache_documents(directory, reference):
    return {
        name: integrity.read_verified_json(plain_path(directory, filename, "file"), reference[key])
        for name, filename, key in (
            ("manifest", "manifest.json", "manifest_sha256"),
            ("ledger", "batches.json", "ledger_sha256"),
        )
    }


@contextmanager
def checked_inputs(paths, ref=None, *, expected_reference_sha256=None):
    """Yield authenticated inputs with the source and cooperative locks still open."""
    if (ref is None) == (expected_reference_sha256 is None):
        raise ValueError("Provide either parsed references or an expected reference SHA-256")
    runs = paths.cache_dir / "_runs"
    historical = paths.historical_cache_dir
    history_lock = historical / "_runs/writer.lock" if historical is not None else None
    locks = [runs / "writer.lock"] if history_lock is None else [runs / "writer.lock", history_lock]
    with cache_reader_locks(locks, historical_lock=history_lock) as lock_streams:
        reference_digest = None
        if ref is None:
            ref, reference_digest = load_references(paths.references, expected_sha256=expected_reference_sha256)
        if "profile" in ref:
            if reference_digest is None:
                raise ValueError("Public profile requires an independent reference SHA-256")
            if (paths.cache_dir != paths.root / PUBLIC_CACHE or historical is not None
                    or paths.physical_inventory is not None or paths.references.is_relative_to(paths.cache_dir)):
                raise ValueError("Mixed public and legacy profile or embedded reference")
        elif paths.cache_dir == paths.root / PUBLIC_CACHE:
            raise ValueError("Legacy reference cannot authenticate public cache")
        cache = _cache_documents(runs, ref["cache"])
        history = physical = None
        if historical is not None:
            with failure_context("historical_comparison"):
                history = _cache_documents(historical / "_runs", ref["historical"])
        if paths.physical_inventory is not None:
            with failure_context("physical_continuity"):
                physical = integrity.read_verified_json(paths.physical_inventory, paths.physical_inventory_sha256)
        with checked_dataset(paths, ref) as dataset:
            yield dict(dataset, cache=cache, historical=history, physical_inventory=physical,
                       lock_streams=lock_streams, reference_digest=reference_digest)


@contextmanager
def checked_dataset(paths, ref):
    """Authenticate canonical and quality inputs independently of cache existence."""
    import numpy as np
    from source.DataHandler import DataHandler
    from source.DatasetSplits import load_dataset_splits
    from source.GalaxyGraphBuilder import create_cache_fingerprint
    from source.GraphCache import FORMAT_VERSION
    from source.MetadataPreprocessing import load_metadata_preprocessing, transform_metadata
    from source.QualityArtifacts import load_quality_artifacts

    canonical, quality = ref["canonical"], ref["quality_artifacts"]
    canonical_dir = paths.root / project_paths.CACHE / "splits"
    names = {"dataset_splits.npz": "split_sha256", "metadata_preprocessing.joblib": "preprocessing_sha256"}
    canonical_hashes = {"hdf5": canonical["hdf5_sha256"], **{name: canonical[key] for name, key in names.items()}}
    quality_manifest = integrity.read_verified_json(
        plain_path(paths.quality_dir, "dataset_manifest.json", "file"), quality["manifest_sha256"],
    )
    if quality_manifest.get("artifact_sha256") != {name: quality[key] for name, key in names.items()}:
        raise ValueError("Quality manifest artifact digests differ from independent references")
    originals = {}
    for name in names:
        plain_path(paths.quality_dir, name, "file")
        data, _ = integrity.read_snapshot(plain_path(canonical_dir, name, "file"), canonical_hashes[name])
        originals[name] = BytesIO(data)
    source = plain_path(paths.root, project_paths.GALAXY / "Galaxy10_DECals.h5", "file")
    if source.stat().st_size != canonical["hdf5_size_bytes"]:
        raise ValueError("HDF5 source size mismatch")
    with DataHandler(source.parent) as handler:
        digest = handler.get_source_sha256()
        if digest != canonical["hdf5_sha256"] or handler.size != canonical["graphs"]:
            raise ValueError("HDF5 SHA-256 or population mismatch")
        original = load_dataset_splits(originals["dataset_splits.npz"], dataset_size=handler.size)
        final, preprocessing, manifest = load_quality_artifacts(
            paths.quality_dir, handler, canonical_dir, canonical_sha256=canonical_hashes,
            manifest_sha256=quality["manifest_sha256"],
        )
        previous_preprocessing = load_metadata_preprocessing(originals["metadata_preprocessing.joblib"])
        if [record["global_index"] for record in manifest["exclusions"]] != ref["quality"]["excluded_indices"]:
            raise ValueError("Quality exclusions differ from references")
        raw = handler.get_raw_metadata()
        active, configs = {}, {}
        params, batch_size = ref["cache"]["graph_params"], ref["cache"]["batch_size"]
        for name, key in SPLITS.items():
            previous_indices = original[key + "_indices"]
            if not np.array_equal(transform_metadata(raw[previous_indices], previous_preprocessing),
                                  original[key + "_metadata"]):
                raise ValueError(f"Canonical transformed metadata mismatch: {name}")
            indices = final[key + "_indices"]
            metadata = transform_metadata(raw[indices], preprocessing)
            expected = ref["cache"]["splits"][name]
            if len(indices) != expected["graphs"] or not np.array_equal(metadata, final[key + "_metadata"]):
                raise ValueError(f"Quality split size or metadata mismatch: {name}")
            fingerprint = create_cache_fingerprint(indices, metadata, batch_size, params, source_sha256=digest)
            if fingerprint != expected["fingerprint"]:
                raise ValueError(f"Independent fingerprint mismatch: {name}")
            active[name] = (indices, metadata)
            configs[name] = dict(format_version=FORMAT_VERSION, source_sha256=digest, batch_size=batch_size,
                                 graph_params=params, galaxy_count=len(indices), fingerprint=fingerprint)
        handler.check_source_unchanged()
        try:
            yield dict(handler=handler, labels=handler.get_labels(), original=original, active=active,
                       configs=configs, quality_manifest=manifest, references=ref)
        except (Exception, KeyboardInterrupt) as error:
            try:
                handler.check_source_unchanged()
            except (Exception, KeyboardInterrupt) as preservation_error:
                error.add_note(f"Final HDF5 preservation check also failed: {preservation_error}")
            raise
        else:
            handler.check_source_unchanged()


@dataclass
class _CLIState:
    report: dict | None = None
    stage: str = "arguments"
    publication: str = "NOT_ATTEMPTED"
    stdout_started: bool = False


def _finalize_report(state, paths=None, *, timing_start=None, caught=()):
    from scripts.graph_cache_report import encode_report, publish_report, record_error

    report = state.report
    state.stage = "report_finalization"
    if timing_start is not None:
        report["warnings"] = [{"category": item.category.__name__, "message": str(item.message)} for item in caught]
        report["timings_seconds"]["total_before_publication"] = perf_counter() - timing_start
    if paths is not None and paths.report_file is not None:
        state.stage = "report_publication"
        state.publication = "UNCONFIRMED"
        try:
            publish_report(paths, report, resolve_paths)
        except Exception as error:
            state.publication = "FAILED"
            report.update(result="FAIL", full_cache_accepted=False, exit_code=1)
            record_error(report, error, state.stage)
        else:
            state.publication = "PUBLISHED"

    state.stage = "stderr_diagnostics"
    for error in report["errors"]:
        sys.stderr.write(error["traceback"])
    state.stage = "stdout_serialization"
    payload = encode_report(report)
    state.stage = "stdout_write"
    stdout = sys.stdout
    write = stdout.write
    # From this boundary onward a partial stdout transfer cannot be ruled out.
    state.stdout_started = True
    write(payload)
    state.stage = "stdout_flush"
    stdout.flush()
    state.stage = "stdout_complete"
    return report["exit_code"]


def _report_interrupt(state, error):
    from scripts.graph_cache_report import encode_report, new_report, record_error

    report = state.report if state.report is not None else new_report(None)
    report.update(result="BLOCKED", full_cache_accepted=False, exit_code=130)
    record_error(report, error, state.stage)
    diagnostic = report["errors"][-1]
    diagnostic["context"].update(report_publication=state.publication, stdout_write_started=state.stdout_started)
    sys.stderr.write(f"Interrupted during {state.stage} (report publication: {state.publication}).\n")
    for item in report["errors"]:
        sys.stderr.write(item["traceback"])
    if not state.stdout_started:
        sys.stdout.write(encode_report(report))
        sys.stdout.flush()
    return 130


def main(argv=None, *, _exit_process=False):
    state = None
    try:
        state = _CLIState()
        code = _run_cli(state, argv)
        if _exit_process:
            raise SystemExit(code)
        return code
    except KeyboardInterrupt as error:
        code = _report_interrupt(state if state is not None else _CLIState(), error)
        if _exit_process:
            raise SystemExit(code)
        return code


def _run_cli(state, argv):
    from scripts.graph_cache_audit import audit_cache
    from scripts.graph_cache_consumer import probe_consumers, validate_consumer_result
    from scripts.graph_cache_report import git_head, new_report, record_error
    from source.GraphDiagnostics import read_failure_context

    start = perf_counter()
    try:
        args = parse_arguments(argv)
    except SystemExit as error:
        if error.code == 0:  # Conventional --help.
            return 0
        report = state.report = new_report(None)
        report.update(result="FAIL", exit_code=2)
        record_error(report, error, "arguments")
        return _finalize_report(state)

    state.publication = "NOT_ATTEMPTED" if args.report_file is not None else "NOT_REQUESTED"
    state.stage = "report_initialization"
    report = state.report = new_report(args)
    paths = None
    state.stage = "paths"
    with warnings.catch_warnings(record=True) as caught, redirect_stdout(sys.stderr):
        try:
            import psutil

            process = psutil.Process()

            def sample_rss():
                memory = report["memory_bytes"]
                rss = process.memory_info().rss
                memory["sampled_max"] = max(memory["sampled_max"] or 0, rss)
                return rss

            def sample_consumer_rss():
                memory = report["memory_bytes"]
                memory["consumer_sampled_max"] = max(memory["consumer_sampled_max"] or 0, sample_rss())

            paths = resolve_paths(args)
            report["validator"]["git_head"] = git_head(paths.root)
            state.stage = "inputs"
            sample_rss()
            pin = args.reference_sha256
            ref, digest = (load_references(paths.references) if pin is None else
                           load_references(paths.references, expected_sha256=pin))
            report["references"] = {"reference_id": ref["reference_id"], "sha256": digest}
            before_inputs = perf_counter()
            context = (checked_inputs(paths, ref) if pin is None else
                       checked_inputs(paths, expected_reference_sha256=pin))
            with context as inputs:
                report["timings_seconds"]["inputs"] = perf_counter() - before_inputs
                sample_rss()
                state.stage = "audit"
                consumer = None

                def check_consumers(checked):
                    nonlocal consumer
                    with failure_context("consumer_integration"):
                        sample_consumer_rss()
                        consumer, duration = probe_consumers(paths, checked, sample_consumer_rss)
                        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
                            raise ValueError("Invalid consumer timing evidence")
                        report["timings_seconds"]["consumer"] = duration

                audit_cache(paths, inputs, report, sample_rss, before_final_check=check_consumers)
                state.stage = "input_finalization"
                with failure_context("consumer_integration"):
                    validate_consumer_result(consumer, inputs)
                for split, detail in consumer.items():
                    report["splits"][split]["consumer"] = detail
                report["checks"]["consumer_integration"] = "PASS"
            state.stage = "audit_complete"
            if all(report["checks"][name] == ("PASS" if requested else "NOT_REQUESTED")
                   for name, requested in report["requested_checks"].items()):
                report.update(result="PASS", full_cache_accepted=True, exit_code=0)
        except Exception as error:
            context = read_failure_context(error)
            failed_stage = context.get("stage", state.stage)
            check = failed_stage if failed_stage in (
                "historical_comparison", "physical_continuity", "consumer_integration"
            ) else "quality_content"
            if state.stage == "input_finalization":
                for key, value in report["checks"].items():
                    if value == "PASS":
                        report["checks"][key] = "BLOCKED"
            if isinstance(error, FileNotFoundError) and check != "quality_content":
                report["checks"][check] = "NOT_AVAILABLE"
            else:
                report["checks"][check] = "FAIL"
                report["result"] = "FAIL"
            record_error(report, error, state.stage)
    return _finalize_report(state, paths,
                            timing_start=start, caught=caught)


if __name__ == "__main__":
    main(_exit_process=True)
