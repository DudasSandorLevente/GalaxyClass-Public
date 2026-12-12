"""Read-only preparation for a quality V2 cache migration."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess

from scripts import project_paths
from scripts.build_graph_cache import SPLITS, checked_inputs, resources, validate_manifest, verified_bytes
from scripts.graph_cache_integrity import (
    entry_type, finite_float, invalid_constant, strict_equal, unique_keys, validate_batch,
    validate_records,
    validate_quality_records,
)


COMPATIBILITY_VERSION = "quality-v1-historical-graph-v1"
HISTORICAL_REVISION = "bf701dedd13da9bd858ad67179915b5d01b47eb9"
APPROVED_BUILDER_REVISION = "ac46919e37f80fda48bae2bf465369622b2de966"
MIGRATION_VERSION = "replace-metadata-v1"
QUALITY_LEDGER_VERSION = 2
UNCHANGED_ALGORITHM_FILES = (
    "Source/FeatureExtraction.py", "Source/GraphDataset.py", "Source/GraphProcessing.py",
    "Source/ImageProcess.py", "Source/NeuralGas.py",
)


# Exact 60504 file contents after only the reviewed import spelling changes.
# Compare LF/CRLF representations consistently with the historical checkout audit.
APPROVED_ALGORITHM_SHA256 = {
    "FeatureExtraction.py": (
        "418cc23ad48a7815d2c68f19f2cabbeeaefe4d744acfacf4c19b9d082bfda5ac",
        "3c31898f88dca7e7c5018d7dff75652494633ac9a4a2a3e662f3036d24d54aea",
    ),
    "GraphDataset.py": (
        "f669d80d8729cf0197059349e08b34121f2b8b7e2d0c99203db5249359857d3d",
        "f669d80d8729cf0197059349e08b34121f2b8b7e2d0c99203db5249359857d3d",
    ),
    "GraphProcessing.py": (
        "57202fdd0aaa3be89693b499f1c25b756c36a370134528f2ce79e939dc33da9c",
        "57202fdd0aaa3be89693b499f1c25b756c36a370134528f2ce79e939dc33da9c",
    ),
    "ImageProcess.py": (
        "3056572839348c82139d0e4940be0004c54242c13785bd82e95af289511ef0fb",
        "3056572839348c82139d0e4940be0004c54242c13785bd82e95af289511ef0fb",
    ),
    "NeuralGas.py": (
        "d6e902bd7be6891d46812d7266d46da19d435549755a421e3a3b3e057f167f3b",
        "d0423e5cc4c798f337ccd3d80292c08dc7bab025fb3c9169dca2a935cbfd7165",
    ),
    "GalaxyGraphBuilder.py": (
        "eefb7476c0f3d6e71ca8460348fac143437604662d9fbc44c3051c6d9c9c730c",
        "e5abdce2dc02c16ef5e7febab9d672b323571adde26f4e0f3a1b16f3809f51f0",
    ),
}


@dataclass(frozen=True)
class References:
    historical_manifest: str
    historical_ledger: str
    quality_manifest: str


def _git(root, *args):
    try:
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=root)
    except subprocess.CalledProcessError as error:
        if args[0] in ("ls-tree", "cat-file", "show"):
            error.add_note("Legacy migration requires readable historical Git objects.")
        raise


def _historical_sources(root, manifest):
    if manifest["git_commit"] != HISTORICAL_REVISION:
        raise ValueError("Historical revision is outside the approved compatibility rule")
    entries = _git(root, "ls-tree", "-rz", HISTORICAL_REVISION, "--", "Source", "scripts")
    names = {}
    for entry in entries.decode("utf-8").split("\0"):
        if entry:
            description, name = entry.split("\t", 1)
            if name.endswith(".py"):
                mode, kind, blob = description.split()
                if kind != "blob" or mode not in ("100644", "100755"):
                    raise ValueError(f"Unexpected historical source entry: {name}")
                names[name] = blob
    if names.keys() != manifest["source_files"].keys():
        raise ValueError("Historical source inventory mismatch")
    for name, blob in names.items():
        source = _git(root, "cat-file", "blob", blob)
        variants = (source, source.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        if not any(hashlib.sha256(data).hexdigest() == manifest["source_files"][name]
                   for data in variants):
            raise ValueError(f"Historical source digest mismatch: {name}")
    for name, (historical_digest, active_digest) in APPROVED_ALGORITHM_SHA256.items():
        revision = APPROVED_BUILDER_REVISION if name == "GalaxyGraphBuilder.py" else HISTORICAL_REVISION
        historical = _git(root, "show", f"{revision}:Source/{name}")
        if hashlib.sha256(historical.replace(b"\r\n", b"\n")).hexdigest() != historical_digest:
            raise ValueError(f"Unverified approved historical algorithm: Source/{name}")
        path = root / "source" / name
        if entry_type(path) != "file":
            raise ValueError(f"Missing approved active algorithm source: source/{name}")
        raw = path.read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        if raw not in (lf, lf.replace(b"\n", b"\r\n")) or hashlib.sha256(lf).hexdigest() != active_digest:
            raise ValueError(f"Graph algorithm is outside the approved compatibility rule: source/{name}")


def _trusted_json(path, digest):
    with verified_bytes(path, digest) as stream:
        value = json.load(stream, object_pairs_hook=unique_keys,
                          parse_constant=invalid_constant, parse_float=finite_float)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _check_paths(settings, target, quality):
    for path in (settings.root, settings.cache, settings.runs, target, quality,
                 settings.root / project_paths.CACHE / "splits", settings.root / project_paths.GALAXY):
        if not path.is_absolute() or path.resolve() != path:
            raise ValueError(f"Expected a canonical absolute directory: {path}")
        for ancestor in reversed((path, *path.parents)):
            if entry_type(ancestor) not in (None, "directory"):
                raise ValueError(f"Unexpected directory: {ancestor}")
    for protected in (settings.cache, settings.root / project_paths.CACHE / "splits", settings.root / project_paths.GALAXY, quality):
        if target.is_relative_to(protected) or protected.is_relative_to(target):
            raise ValueError(f"The target overlaps a protected directory: {protected}")


def _historical_inventory(settings, configs, records):
    for split, config in configs.items():
        directory = settings.cache / split
        expected = {Path(key).name for key in records if records[key]["split"] == split}
        if entry_type(directory) is None and not expected:
            continue
        if entry_type(directory) != "directory":
            raise ValueError(f"Missing historical split: {directory}")
        if {path.name for path in directory.iterdir()} != expected | {"config.json"}:
            raise ValueError(f"Unexpected historical split inventory: {directory}")
        path = directory / "config.json"
        if entry_type(path) != "file":
            raise ValueError(f"Expected a plain historical configuration file: {path}")
        with path.open("rb") as stream:
            if not strict_equal(json.load(
                    stream, object_pairs_hook=unique_keys, parse_constant=invalid_constant,
                    parse_float=finite_float), config):
                raise ValueError(f"Historical configuration mismatch: {path}")
        for name in expected:
            record = records[f"{split}/{name}"]
            snapshot = verified_bytes(directory / name, record["sha256"])
            if len(snapshot.getbuffer()) != record["size"]:
                raise ValueError(f"Historical batch size mismatch: {directory / name}")


@contextmanager
def checked_migration(settings, target_settings, quality, references):
    """Yield verified inputs and independently computed V2 configs without publishing files."""
    from source.GalaxyGraphBuilder import create_cache_fingerprint
    from source.GraphCache import validate_sha256
    from source.QualityArtifacts import load_quality_artifacts

    for name, digest in vars(references).items():
        if validate_sha256(digest, name) != digest:
            raise ValueError(f"Expected lowercase SHA-256 for {name}")
    _check_paths(settings, target_settings.cache, quality)
    resources(target_settings)
    manifest = _trusted_json(settings.runs / "manifest.json", references.historical_manifest)
    validate_manifest(settings, manifest, historical_source_keys=True)
    _historical_sources(settings.root, manifest)
    ledger = _trusted_json(settings.runs / "batches.json", references.historical_ledger)
    expected = {"schema_version": 1, "manifest_sha256": references.historical_manifest}
    if not strict_equal({key: value for key, value in ledger.items() if key != "batches"}, expected):
        raise ValueError("Historical ledger does not identify the verified manifest")
    records = ledger.get("batches")
    with checked_inputs(settings) as (handler, original, configs):
        if not strict_equal(manifest["splits"], configs):
            raise ValueError("Independently calculated historical cache configuration mismatch")
        validate_records(records, configs, original)
        _historical_inventory(settings, configs, records)
        final, _, quality_manifest = load_quality_artifacts(
            quality, handler, settings.root / project_paths.CACHE / "splits",
            canonical_sha256={"hdf5": settings.source_hash, **settings.artifact_hashes},
            manifest_sha256=references.quality_manifest,
        )
        active = {split: (final[f"{key}_indices"], final[f"{key}_metadata"])
                  for split, key in SPLITS.items()}
        target_configs = {}
        for split, (indices, metadata) in active.items():
            config = configs[split]
            batch_size, params = config["batch_size"], config["graph_params"]
            target_configs[split] = {
                **config, "galaxy_count": len(indices),
                "fingerprint": create_cache_fingerprint(
                    indices, metadata, batch_size, params, source_sha256=settings.source_hash),
            }
        for key, record in records.items():
            split = record["split"]
            batch_size = configs[split]["batch_size"]
            start = record["batch_id"] * batch_size
            if active[split][0][start:start + batch_size].tolist() != record["indices"]:
                raise ValueError(f"Historical and quality ordered index slices differ: {key}")
        handler.check_source_unchanged()
        yield handler, original, configs, active, target_configs, quality_manifest, manifest, records


def _verify_preserved_fields(source, restored):
    import torch

    for offset, (old, new) in enumerate(zip(source, restored, strict=True)):
        if set(old.keys()) != set(new.keys()):
            raise ValueError(f"Graph {offset}: fields changed")
        for name in sorted(set(old.keys()) - {"metadata"}):
            left, right = old[name], new[name]
            if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
                equal = (left.layout == right.layout == torch.strided
                         and left.dtype == right.dtype and left.shape == right.shape
                         and left.stride() == right.stride()
                         and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                                         right.contiguous().reshape(-1).view(torch.uint8)))
            elif type(left) in (str, int, bool, type(None)) and type(left) is type(right):
                equal = left == right
            else:
                raise ValueError(f"Graph {offset}: cannot safely compare field {name!r}")
            if not equal:
                raise ValueError(f"Graph {offset}: preserved field changed: {name}")


def prepare_migrated_batch(source_directory, record, source_config, target_config,
                           labels, original_metadata, target_metadata):
    """Return verified serialized batch bytes, changing only metadata."""
    import torch

    from source.GraphCache import batch_path
    from source.GraphDiagnostics import failure_context

    batch_id = record["batch_id"]
    path = batch_path(source_directory, batch_id)
    with failure_context("migration_source_validation", split=record["split"], batch_id=batch_id):
        snapshot = verified_bytes(path, record["sha256"])
        if len(snapshot.getbuffer()) != record["size"]:
            raise ValueError(f"Historical batch size mismatch: {path}")
        source = validate_batch(source_directory, source_config, batch_id,
                                labels, original_metadata, stream=snapshot)
        for offset, graph in enumerate(source):
            if not (graph.x[1:, :2] != graph.x[0, :2]).any():
                raise ValueError(f"{path}, graph {offset}: degenerate spatial coordinates")
    with failure_context("migration_metadata_replacement", split=record["split"], batch_id=batch_id):
        graphs = deepcopy(source)
        for graph, metadata in zip(graphs, target_metadata, strict=True):
            graph.metadata = torch.from_numpy(metadata.copy()).unsqueeze(0)
        buffer = BytesIO()
        torch.save(graphs, buffer)
        buffer.seek(0)
        restored = validate_batch(source_directory, target_config, batch_id,
                                  labels, target_metadata, stream=buffer)
        _verify_preserved_fields(source, restored)
        return buffer.getvalue()


def validate_migration_ledger(ledger, manifest_digest, population, configs, active,
                              canonical_size, excluded, historical_records, runs):
    """Validate the quality ledger and resolve each batch to trusted run and source records."""
    if (not isinstance(ledger, dict)
            or ledger.keys() != {"schema_version", "manifest_sha256", "batches"}
            or type(ledger["schema_version"]) is not int
            or ledger["schema_version"] != QUALITY_LEDGER_VERSION
            or ledger["manifest_sha256"] != manifest_digest
            or not isinstance(ledger["batches"], dict)):
        raise ValueError("Invalid quality ledger schema or manifest association")
    records = {}
    for key, entry in ledger["batches"].items():
        if not isinstance(entry, dict) or entry.keys() != {"record", "origin"}:
            raise ValueError(f"Invalid quality ledger entry: {key}")
        records[key] = entry["record"]
    validate_quality_records(records, configs, active, canonical_size, excluded, population)
    for key, entry in ledger["batches"].items():
        origin = entry["origin"]
        if not isinstance(origin, dict) or type(origin.get("run_id")) is not str:
            raise ValueError(f"Invalid quality batch origin: {key}")
        run_id = origin["run_id"]
        kind = origin.get("kind")
        if kind not in ("migrated", "generated") or runs.get(run_id) != kind:
            raise ValueError(f"Unrecognized quality run for batch: {key}")
        if (key in historical_records) != (kind == "migrated"):
            raise ValueError(f"Batch origin conflicts with the verified migration allocation: {key}")
        expected = {"kind": kind, "run_id": run_id}
        if kind == "migrated":
            historical = historical_records.get(key)
            if historical is None or historical["indices"] != records[key]["indices"]:
                raise ValueError(f"Invalid historical batch association: {key}")
            expected.update(source=historical, migration_version=MIGRATION_VERSION,
                            compatibility_version=COMPATIBILITY_VERSION)
        if not strict_equal(origin, expected):
            raise ValueError(f"Quality batch origin mismatch: {key}")


def quality_manifest(configs, population, dataset, historical, references, writer):
    """Bind the cache configuration and writer provenance to verified inputs."""
    return {
        "schema_version": 3,
        "dataset_version": "quality_v1",
        "population": population,
        "splits": configs,
        "quality": {"manifest_sha256": references.quality_manifest,
                    "artifact_sha256": dataset["artifact_sha256"]},
        "historical": {"manifest_sha256": references.historical_manifest,
                       "ledger_sha256": references.historical_ledger, "provenance": historical},
        "writer": writer,
        "compatibility_version": COMPATIBILITY_VERSION,
        "migration_version": MIGRATION_VERSION,
    }


def validate_quality_manifest(saved, expected):
    """Reject any administrative manifest not matching independently verified inputs."""
    if not isinstance(saved, dict) or not strict_equal(saved, expected):
        raise ValueError("Quality cache manifest differs from verified provenance or configuration")


def validate_quality_run(record, manifest_digest, writer):
    """Validate a run before using its identity to interpret batch provenance."""
    import re

    if (not isinstance(record, dict)
            or record.keys() != {"schema_version", "manifest_sha256", "run_id", "kind", "writer"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 1
            or record["manifest_sha256"] != manifest_digest
            or not isinstance(record["run_id"], str)
            or re.fullmatch(r"[0-9a-f]{32}", record["run_id"]) is None
            or record["kind"] not in ("migrated", "generated")
            or not strict_equal(record["writer"], writer)):
        raise ValueError("Quality run differs from verified writer provenance")
