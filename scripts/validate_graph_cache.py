"""Read-only input preparation for the graph cache validator."""

import argparse
from contextlib import ExitStack, contextmanager
from io import BytesIO
import os
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import graph_cache_integrity as integrity
from scripts.build_graph_cache import SPLITS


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


def validate_references(ref):
    fields(ref, "schema_version reference_id quality canonical quality_artifacts cache historical")
    integer(ref["schema_version"], "schema_version", 1, 1)
    if not isinstance(ref["reference_id"], str) or not ref["reference_id"].strip():
        raise ValueError("Invalid reference_id")
    quality, canonical, artifacts, cache, history = (
        ref[key] for key in ("quality", "canonical", "quality_artifacts", "cache", "historical")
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
    fields(cache, "manifest_sha256 ledger_sha256 graphs batches batch_size graph_params splits origins")
    fields(history, "commit manifest_sha256 ledger_sha256 migrated_ranges")
    for section in (canonical, artifacts, cache, history):
        for key in section:
            if key.endswith("_sha256"):
                hex_value(section[key], key)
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

    splits, origins = cache["splits"], cache["origins"]
    fields(splits, "train validation test")
    fields(origins, "migrated generated")
    for name, split in splits.items():
        fields(split, "graphs batches fingerprint")
        graphs = integer(split["graphs"], f"{name}.graphs", 1)
        batches = integer(split["batches"], f"{name}.batches", 1)
        if batches != (graphs + batch_size - 1) // batch_size:
            raise ValueError(f"Incorrect batch count: {name}")
        hex_value(split["fingerprint"], f"{name}.fingerprint")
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


def load_references(path):
    """Return the validated reference and the digest of the parsed bytes."""
    data, digest = integrity.read_snapshot(path)
    ref = integrity.decode_json_snapshot(data, path)
    validate_references(ref)
    return ref, digest


def plain_path(base, value, kind):
    path = Path(value)
    if path.anchor.startswith(("\\\\?\\", "\\\\.\\")) or (path.anchor and not path.is_absolute()) or any(
        part == ".." or part.endswith((".", " ")) or ":" in part or os.path.isreserved(part)
        for part in path.parts if part != path.anchor
    ):
        raise ValueError(f"Unsafe path: {value}")
    path = base / path
    for parent in reversed(path.parents):
        if integrity.entry_type(parent) != "directory":
            raise ValueError(f"Missing or invalid parent: {parent}")
    if integrity.entry_type(path) != kind:
        raise ValueError(f"Unexpected path type or existence: {path}")
    existing = path.parent if kind is None else path
    if os.path.normcase(str(existing.resolve(strict=True))) != os.path.normcase(str(existing)):
        raise ValueError(f"Aliased path: {path}")
    return path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--cache-dir", type=Path, default=Path("Cache/graphs_v2_quality_v1"))
    parser.add_argument("--quality-dir", type=Path, default=Path("Cache/splits/quality_v1"))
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
            setattr(args, name, plain_path(root, value, kind))
    caches = [args.cache_dir, args.quality_dir]
    if args.historical_cache_dir is not None:
        caches.append(args.historical_cache_dir)
    for offset, path in enumerate(caches):
        if any(path.is_relative_to(other) or other.is_relative_to(path) for other in caches[:offset]):
            raise ValueError(f"Overlapping artifact directories: {path}")
    galaxy, canonical = root / "Galaxy", root / "Cache/splits"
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
def cache_reader_locks(paths):
    paths = sorted(paths, key=lambda path: os.path.normcase(str(path)))
    if len(set(paths)) != len(paths):
        raise ValueError("Alias or duplicate cache locks")
    with ExitStack() as stack:
        for path in paths:
            stack.enter_context(integrity.reader_lock(plain_path(path.parent, path, "file")))
        yield


def _cache_documents(directory, reference):
    return {
        name: integrity.read_verified_json(plain_path(directory, filename, "file"), reference[key])
        for name, filename, key in (
            ("manifest", "manifest.json", "manifest_sha256"),
            ("ledger", "batches.json", "ledger_sha256"),
        )
    }


@contextmanager
def checked_inputs(paths, ref):
    """Yield authenticated inputs with the source and cooperative locks still open."""
    import numpy as np
    from Source.DataHandler import DataHandler
    from Source.DatasetSplits import load_dataset_splits
    from Source.GalaxyGraphBuilder import create_cache_fingerprint
    from Source.GraphCache import FORMAT_VERSION
    from Source.MetadataPreprocessing import load_metadata_preprocessing, transform_metadata
    from Source.QualityArtifacts import load_quality_artifacts

    runs = paths.cache_dir / "_runs"
    historical = paths.historical_cache_dir
    locks = [runs / "writer.lock"]
    if historical is not None:
        locks.append(historical / "_runs/writer.lock")
    with cache_reader_locks(locks):
        cache = _cache_documents(runs, ref["cache"])
        history = _cache_documents(historical / "_runs", ref["historical"]) if historical else None
        physical = (integrity.read_verified_json(paths.physical_inventory, paths.physical_inventory_sha256)
                    if paths.physical_inventory is not None else None)
        canonical, quality = ref["canonical"], ref["quality_artifacts"]
        canonical_dir = paths.root / "Cache/splits"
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
        source = plain_path(paths.root, "Galaxy/Galaxy10_DECals.h5", "file")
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
                           configs=configs, quality_manifest=manifest, cache=cache, historical=history,
                           physical_inventory=physical, references=ref)
            finally:
                handler.check_source_unchanged()


def main(argv=None):
    args = parse_arguments(argv)
    try:
        paths = resolve_paths(args)
        ref, digest = load_references(paths.references)
        with checked_inputs(paths, ref) as inputs:
            for split, config in inputs["configs"].items():
                print(f"{split}: {config['fingerprint']}")
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Input validation blocked: {error}", file=sys.stderr)
        return 1
    print(f"Verified input preparation. Reference snapshot SHA-256: {digest}")
    print("full_cache_accepted=false (full validation is pending)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
