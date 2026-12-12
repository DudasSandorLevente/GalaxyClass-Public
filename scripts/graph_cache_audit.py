"""Read-only, batch-streamed audit of authenticated V2 cache inputs."""
from collections import Counter
from dataclasses import replace
import hashlib
import math
import re
from time import perf_counter

from scripts import build_graph_cache as build
from scripts import graph_cache_integrity as integrity
from scripts import graph_cache_migration as migration
from source.GraphDiagnostics import failure_context


class AuditError(ValueError):
    def __init__(self, invariant, expected, actual):
        super().__init__(f"{invariant}: expected {expected!r}, got {actual!r}")
        self.invariant, self.expected, self.actual = invariant, expected, actual


def require(condition, invariant, expected, actual):
    if not condition:
        raise AuditError(invariant, expected, actual)


def _equal(left, right, invariant):
    require(integrity.strict_equal(left, right), invariant, right, left)


def inventory(root, lock_stream=None, *, hash_batches=True):
    """Snapshot ordinary entries. A blank digest denotes an unhashed file."""
    result = {}
    if integrity.entry_type(root) != "directory":
        raise ValueError(f"Expected plain cache directory: {root}")

    def digest_file(path, stream):
        before = integrity._check_reader_handle(path, stream)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if before != integrity._check_reader_handle(path, stream):
            raise ValueError(f"Cache file changed during hashing: {path}")
        return digest

    def visit(directory):
        for path in sorted(directory.iterdir()):
            name = path.relative_to(root).as_posix()
            kind = integrity.entry_type(path)
            before = path.lstat()
            if kind == "directory":
                digest = None
                visit(path)
            elif name == "_runs/writer.lock" and lock_stream is not None:
                # Windows denies reads of the locked range through a second handle.
                digest = digest_file(path, lock_stream)
            elif kind == "file":
                administrative = re.fullmatch(
                    r"_runs/(?:manifest\.json|batches\.json|run-[a-f0-9]{32}\.json)"
                    r"|(?:train|validation|test)/config\.json", name,
                )
                digest = ""
                if hash_batches or administrative:
                    with path.open("rb") as stream:
                        digest = digest_file(path, stream)
            else:
                raise ValueError(f"Cache entry disappeared: {path}")
            signature = integrity.file_signature(before)
            if signature != integrity.file_signature(path.lstat()):
                raise ValueError(f"Cache entry changed during inventory: {path}")
            result[name] = (signature, digest)

    before = integrity.file_signature(root.lstat())
    visit(root)
    if before != integrity.file_signature(root.lstat()):
        raise ValueError(f"Cache root changed during inventory: {root}")
    result["."] = (before, None)
    return result


def _check_file_set(files, keys, configs, *, historical=False):
    required = {".", "_runs", "_runs/manifest.json", "_runs/batches.json", "_runs/writer.lock",
                *configs, *(f"{split}/config.json" for split in configs), *keys}
    missing = required - files.keys()
    pattern = r"_runs/run-[a-f0-9]{32}\." + ("log" if historical else "json")
    unexpected = {name for name in files.keys() - required if not re.fullmatch(pattern, name)}
    require(not missing and not unexpected, "cache_file_set", "exact cache entries",
            {"missing": sorted(missing), "unexpected": sorted(unexpected)})
    directories = {".", "_runs", *configs}
    for name, (_, digest) in files.items():
        require((digest is None) == (name in directories), "entry_type",
                "directory" if name in directories else "file", name)


def _read_config(root, files, split, config):
    name = f"{split}/config.json"
    _, digest = files[name]
    _equal(integrity.read_verified_json(root / name, digest), config, f"{split}.config")


def _batch_keys(configs):
    return {f"{split}/batch_{batch_id:05d}.pt"
            for split, cfg in configs.items()
            for batch_id in range((cfg["galaxy_count"] + cfg["batch_size"] - 1) // cfg["batch_size"])}


def _verify_admin_snapshot(files, reference):
    for filename, key in (("manifest.json", "manifest_sha256"), ("batches.json", "ledger_sha256")):
        name = f"_runs/{filename}"
        actual = files.get(name, (None, None))[1]
        require(actual == reference[key], "authenticated_admin_snapshot", reference[key], actual)


def _historical_configs(inputs, manifest):
    from source.GalaxyGraphBuilder import create_cache_fingerprint

    arrays, configs = {}, {}
    for split, key in build.SPLITS.items():
        indices = inputs["original"][f"{key}_indices"]
        rows = inputs["original"][f"{key}_metadata"]
        cfg = inputs["configs"][split]
        fingerprint = create_cache_fingerprint(indices, rows, cfg["batch_size"], cfg["graph_params"],
                                               source_sha256=cfg["source_sha256"])
        configs[split] = dict(cfg, galaxy_count=len(indices), fingerprint=fingerprint)
        arrays[split] = (indices, rows)
    _equal(manifest.get("splits"), configs, "historical_manifest_configs")
    return arrays, configs


def _validate_provenance(root, inputs, files):
    ref = inputs["references"]
    manifest, ledger = inputs["cache"]["manifest"], inputs["cache"]["ledger"]
    configs, active = inputs["configs"], inputs["active"]
    _verify_admin_snapshot(files, ref["cache"])
    population = {"canonical_size": ref["canonical"]["graphs"], "active_size": ref["cache"]["graphs"],
                  "split_sizes": {name: len(indices) for name, (indices, _) in active.items()},
                  "excluded_indices": ref["quality"]["excluded_indices"]}
    if "profile" in ref:
        from scripts.public_quality import validate_public
        return validate_public(root, inputs, files, population)
    digests = migration.References(ref["historical"]["manifest_sha256"], ref["historical"]["ledger_sha256"],
                                  ref["quality_artifacts"]["manifest_sha256"])
    if not isinstance(manifest.get("historical"), dict):
        raise ValueError("Missing historical provenance")
    historical = manifest["historical"].get("provenance")
    writer = manifest.get("writer")
    if not isinstance(historical, dict) or not isinstance(writer, dict):
        raise ValueError("Invalid writer or historical provenance")
    original, source_configs = _historical_configs(inputs, historical)
    artifact_hashes = inputs["quality_manifest"]["canonical_sha256"]
    settings = build.Settings(root, {k: v for k, v in artifact_hashes.items() if k != "hdf5"},
                              artifact_hashes["hdf5"],
                              {name: len(indices) for name, (indices, _) in original.items()},
                              graph_params=ref["cache"]["graph_params"], batch_size=ref["cache"]["batch_size"])
    build.validate_manifest(settings, historical, historical_source_keys=True)
    _equal(historical["git_commit"], ref["historical"]["commit"], "historical_writer_commit")
    _equal(writer.get("splits"), configs, "quality_writer_configs")
    require("diagnostics" not in writer, "quality_writer_fields", "portable writer provenance", sorted(writer))
    # Only the independently pinned production manifest carries the old writer keys.
    legacy_writer = ref["cache"]["manifest_sha256"] == (
        "6f7f7a970ad7e6d268c3847fd1287ebb0c52a7f8c0eecbb4634b9a210e47349a"
    )
    build.validate_manifest(replace(settings, counts=population["split_sizes"]),
                            dict(writer, diagnostics={"psutil": "", "origins": {}}),
                            historical_source_keys=legacy_writer)
    for origin in ref["cache"]["origins"].values():
        _equal(writer["git_commit"], origin["commit"], "quality_writer_commit")
    expected = migration.quality_manifest(configs, population, inputs["quality_manifest"], historical, digests, writer)
    migration.validate_quality_manifest(manifest, expected)

    expected_keys = _batch_keys(configs)
    _check_file_set(files, expected_keys, configs)
    for split, config in configs.items():
        _read_config(root, files, split, config)
    records = ledger.get("batches")
    require(isinstance(records, dict) and records.keys() == expected_keys, "ledger_batch_set", "all expected batches",
            sorted(set(records or ()) ^ expected_keys) if isinstance(records, dict) else type(records).__name__)
    runs = {}
    for name, (_, digest) in files.items():
        if re.fullmatch(r"_runs/run-[a-f0-9]{32}\.json", name):
            run = integrity.read_verified_json(root / name, digest)
            migration.validate_quality_run(run, ref["cache"]["manifest_sha256"], writer)
            _equal(name, f"_runs/run-{run['run_id']}.json", "run_filename")
            runs[run["run_id"]] = run["kind"]

    sources = {}
    for span in ref["historical"]["migrated_ranges"]:
        split = span["split"]
        _equal(source_configs[split]["fingerprint"], span["source_fingerprint"], "source_fingerprint")
        for batch_id in range(span["first_batch"], span["last_batch"] + 1):
            key = f"{split}/batch_{batch_id:05d}.pt"
            entry = records[key]
            if not isinstance(entry, dict) or not isinstance(entry.get("origin"), dict):
                raise ValueError(f"Invalid origin: {key}")
            sources[key] = entry["origin"].get("source")
    integrity.validate_records(sources, source_configs, original)
    migration.validate_migration_ledger(ledger, ref["cache"]["manifest_sha256"], population, configs, active,
                                        population["canonical_size"], population["excluded_indices"], sources, runs)
    summary = {kind: {"batches": 0, "graphs": 0, "run_id": value["run_id"], "commit": value["commit"]}
               for kind, value in ref["cache"]["origins"].items()}
    for key, entry in records.items():
        origin = entry["origin"]
        info = summary[origin["kind"]]
        _equal(origin["run_id"], info["run_id"], "batch_run_id")
        info["batches"] += 1
        info["graphs"] += entry["record"]["graph_count"]
    _equal(summary, ref["cache"]["origins"], "origin_totals")
    return records, sources, original, source_configs, summary


def _check_history(root, files, inputs, sources, original, configs):
    ref = inputs["references"]["historical"]
    _verify_admin_snapshot(files, ref)
    manifest, ledger = inputs["historical"]["manifest"], inputs["historical"]["ledger"]
    _equal(manifest, inputs["cache"]["manifest"]["historical"]["provenance"], "historical_manifest")
    records = ledger.get("batches")
    if not isinstance(records, dict):
        raise ValueError("Invalid historical ledger records")
    _equal(ledger, {"schema_version": 1, "manifest_sha256": ref["manifest_sha256"], "batches": records},
           "historical_ledger_schema")
    _equal(records, sources, "historical_ledger_association")
    present_configs = {split: configs[split] for split in configs if any(key.startswith(split + "/") for key in records)}
    _check_file_set(files, records.keys(), present_configs, historical=True)
    for split, config in present_configs.items():
        _read_config(root, files, split, config)
    integrity.validate_records(records, configs, original)


def _check_physical(inputs, files, sources):
    physical = inputs["physical_inventory"]
    base_fields = {"head", "scope", "batches"}
    e3_field = "e3_inventory_sha256"
    if physical.keys() not in (base_fields, base_fields | {e3_field}) or not isinstance(physical["scope"], str):
        raise ValueError("Invalid physical inventory schema")
    if e3_field in physical:
        e3_digest = physical[e3_field]
        if not isinstance(e3_digest, str) or re.fullmatch(r"[0-9a-f]{64}", e3_digest) is None:
            raise ValueError(f"Invalid hexadecimal reference: {e3_field}")
    ref = inputs["references"]
    _equal(physical["head"], ref["cache"]["origins"]["migrated"]["commit"], "physical_inventory_commit")
    expected = {}
    for key in sources:
        (_, file_id, size, mtime_ns, _), digest = files[key]
        expected[key] = {"size_bytes": size, "sha256": digest, "file_id": file_id, "mtime_ns": mtime_ns}
    _equal(physical["batches"], expected, "physical_inventory")


def _graph_values(graph, label, row, neuron_count):
    import numpy as np
    import torch
    from torch_geometric.data import Data

    names = {"x", "edge_index", "y", "metadata"}
    require(isinstance(graph, Data) and names <= set(graph.keys()), "attributes", sorted(names), type(graph).__name__)
    x, edge, y, metadata = graph.x, graph.edge_index, graph.y, graph.metadata
    require(all(isinstance(value, torch.Tensor) and value.layout == torch.strided
                for value in (x, edge, y, metadata)), "tensor_layout", "dense tensors", "invalid field")
    require(x.dtype == torch.float32 and x.ndim == 2 and x.shape[1] == 3,
            "node_features", "(N, 3) float32", [list(x.shape), str(x.dtype)])
    nodes = len(x)
    require(0 < nodes <= neuron_count and graph.num_nodes == nodes,
            "node_count", f"1..{neuron_count} and equal to num_nodes", [nodes, graph.num_nodes])
    features = x.detach().numpy()
    require(np.isfinite(features).all(), "node_finite", True, False)
    coordinates, density = features[:, :2], features[:, 2]
    require(((0 <= coordinates) & (coordinates <= 1)).all(), "coordinate_range", [0, 1],
            [float(coordinates.min()), float(coordinates.max())])
    require(((0 <= density) & (density <= 1)).all(), "density_range", [0, 1],
            [float(density.min()), float(density.max())])
    require((coordinates[1:] != coordinates[0]).any(), "spatial_degeneracy", "at least two distinct coordinates", 1)
    require(edge.dtype == torch.long and edge.ndim == 2 and edge.shape[0] == 2 and edge.shape[1] > 0,
            "edge_shape_dtype", "(2, E>0) int64", [list(edge.shape), str(edge.dtype)])
    require(bool(((0 <= edge) & (edge < nodes)).all()), "edge_bounds", [0, nodes - 1],
            [edge.min().item(), edge.max().item()])
    pairs = set(map(tuple, edge.T.tolist()))
    require(all(a != b for a, b in pairs), "self_loop", False, True)
    require(len(pairs) == edge.shape[1], "duplicate_edges", edge.shape[1], len(pairs))
    require(all((b, a) in pairs for a, b in pairs), "reverse_edges", True, False)
    require(len({a for a, _ in pairs}) == nodes, "isolated_nodes", nodes, len({a for a, _ in pairs}))
    require(y.dtype == torch.long and y.shape == (1,), "label_shape_dtype", "(1,) int64", [list(y.shape), str(y.dtype)])
    require(0 <= y.item() < 10 and y.item() == label, "label", int(label), y.item())
    require(metadata.dtype == torch.float32 and metadata.shape == (1, 4),
            "metadata_shape_dtype", "(1, 4) float32", [list(metadata.shape), str(metadata.dtype)])
    actual = metadata.detach().numpy()
    require(np.isfinite(actual).all() and np.array_equal(actual, row[None, :]),
            "metadata", row.tolist(), actual.tolist() if np.isfinite(actual).all() else "non-finite")
    return nodes, len(pairs), y.item(), coordinates, density


class Statistics:
    def __init__(self):
        self.nodes, self.edges, self.degree = [], [], []
        self.labels = Counter()
        self.batches = self.bytes = self.zeros = 0
        self.density_count = self.density_sum = self.density_square_sum = 0
        self.density_min, self.density_max = 1.0, 0.0
        self.coordinate_min, self.coordinate_max = [1.0, 1.0], [0.0, 0.0]

    def add(self, nodes, edges, label, coordinates, density):
        import numpy as np

        self.nodes.append(nodes)
        self.edges.append(edges)
        self.degree.append(edges / nodes)
        self.labels[label] += 1
        self.zeros += int(np.count_nonzero(density == 0))
        values = density.astype(np.float64)
        self.density_count += len(values)
        self.density_sum += float(values.sum())
        self.density_square_sum += float(values @ values)
        self.density_min = min(self.density_min, float(density.min()))
        self.density_max = max(self.density_max, float(density.max()))
        self.coordinate_min = [min(a, float(b)) for a, b in zip(self.coordinate_min, coordinates.min(axis=0))]
        self.coordinate_max = [max(a, float(b)) for a, b in zip(self.coordinate_max, coordinates.max(axis=0))]

    def summary(self):
        import numpy as np

        def distribution(values):
            if not values:
                return None
            p10, median, p90, p95 = np.percentile(values, [10, 50, 90, 95], method="linear").tolist()
            return dict(min=min(values), max=max(values), mean=float(np.mean(values)), median=median,
                        std=float(np.std(values)), p10=p10, p90=p90, p95=p95)

        density = None
        if self.density_count:
            mean = self.density_sum / self.density_count
            variance = max(0, self.density_square_sum / self.density_count - mean ** 2)
            density = dict(min=self.density_min, max=self.density_max, mean=mean, std=math.sqrt(variance),
                           zero_count=self.zeros, node_count=self.density_count)
        return dict(batches=self.batches, graphs=len(self.nodes), batch_bytes=self.bytes,
                    classes={str(label): self.labels[label] for label in range(10)},
                    label_matches=len(self.nodes), metadata_matches=len(self.nodes),
                    nodes=distribution(self.nodes), directed_edges=distribution(self.edges),
                    graph_mean_degree=distribution(self.degree), density=density,
                    coordinates=dict(min=self.coordinate_min, max=self.coordinate_max) if self.nodes else None)


def _check_batch_inventory(files, records, *, stage="batch_inventory", check_hash=True):
    for key, record in records.items():
        with failure_context(stage, split=record["split"], batch_index=record["batch_id"], batch_path=key):
            signature, digest = files[key]
            actual, expected = [signature[2]], [record["size"]]
            if check_hash:
                actual.append(digest)
                expected.append(record["sha256"])
            _equal(actual, expected, "batch_inventory")


def _verified_batch(root, key, record, config, labels, rows, validate_graph=None):
    path = root / key
    with build.verified_bytes(path, record["sha256"]) as stream:
        _equal(stream.getbuffer().nbytes, record["size"], "batch_size_bytes")
        return integrity.validate_batch(path.parent, config, record["batch_id"], labels, rows,
                                        stream=stream, validate_graph=validate_graph)


def _stream(paths, inputs, records, sources, original, configs, compare_history, report, sample_rss):
    stats = {name: Statistics() for name in ("total", *build.SPLITS, "train_migrated", "train_generated")}
    if "profile" in inputs["references"]:
        del stats["train_migrated"]
    for key in sorted(records):
        entry = records[key]
        record, kind = entry["record"], entry["origin"]["kind"]
        split, batch_id = record["split"], record["batch_id"]
        cfg = inputs["configs"][split]
        indices, rows = inputs["active"][split]
        start = batch_id * cfg["batch_size"]
        end = start + record["graph_count"]
        labels = inputs["labels"][indices[start:end]]
        groups = [stats["total"], stats[split]]
        if split == "train":
            groups.append(stats[f"train_{kind}"])

        def validate_graph(offset, graph, label, row):
            with failure_context("graph", split=split, batch_index=batch_id, batch_position=offset,
                                 split_position=start + offset, hdf5_index=int(indices[start + offset])):
                values = _graph_values(graph, label, row, cfg["graph_params"]["neuron_count"])
                for group in groups:
                    group.add(*values)

        with failure_context("batch", split=split, batch_index=batch_id, batch_path=key):
            target = _verified_batch(paths.cache_dir, key, record, cfg, labels,
                                     rows[start:end], validate_graph)
        if compare_history and key in sources:
            with failure_context("historical_comparison", split=split, batch_index=batch_id, batch_path=key):
                old = _verified_batch(paths.historical_cache_dir, key, sources[key],
                                      configs[split], labels, original[split][1][start:end])
                migration._verify_preserved_fields(old, target)
                sample_rss()
                del old
        sample_rss()
        del target
        for group in groups:
            group.batches += 1
            group.bytes += record["size"]
    report["splits"] = {name: group.summary() for name, group in stats.items()}


def audit_cache(paths, inputs, report, sample_rss, *, before_final_check=None):
    """Audit while checked_inputs holds its locks. Run a later consumer before final inventory."""
    checks = report["checks"]
    before = perf_counter()

    def locked_inventory(root):
        return inventory(root, inputs["lock_streams"][root / "_runs/writer.lock"])

    with failure_context("inventory"):
        files = locked_inventory(paths.cache_dir)
    if paths.historical_cache_dir is not None:
        with failure_context("historical_comparison"):
            history = locked_inventory(paths.historical_cache_dir)
    else:
        history = None
    with failure_context("provenance"):
        records, sources, original, configs, summary = _validate_provenance(paths.cache_dir, inputs, files)
    report["provenance"] = {"writer": inputs["cache"]["manifest"]["writer"],
                            "origins": summary}
    if "profile" in inputs["references"]:
        report["provenance"]["profile"] = inputs["references"]["profile"]
    else:
        report["provenance"]["historical_writer"] = inputs["cache"]["manifest"]["historical"]["provenance"]
    if history is not None:
        with failure_context("historical_comparison"):
            _check_history(paths.historical_cache_dir, history, inputs, sources, original, configs)
            _check_batch_inventory(history, sources, stage="historical_comparison")
    if inputs["physical_inventory"] is not None:
        with failure_context("physical_continuity"):
            _check_physical(inputs, files, sources)
    _check_batch_inventory(files, {key: entry["record"] for key, entry in records.items()})
    _stream(paths, inputs, records, sources, original, configs, history is not None, report, sample_rss)
    def check_unchanged():
        with failure_context("unchanged"):
            require(locked_inventory(paths.cache_dir) == files, "quality_unchanged", True, False)
            inputs["handler"].check_source_unchanged()
        if history is not None:
            with failure_context("historical_comparison"):
                require(locked_inventory(paths.historical_cache_dir) == history, "historical_unchanged", True, False)

    def finish_audit():
        check_unchanged()
        report["inventory"] = [{"path": name, "size_bytes": signature[2], "sha256": digest}
                               for name, (signature, digest) in sorted(files.items()) if digest is not None]
        report["timings_seconds"]["audit"] = perf_counter() - before
        checks["quality_content"] = "PASS"
        if history is not None:
            checks["historical_comparison"] = "PASS"
        if inputs["physical_inventory"] is not None:
            checks["physical_continuity"] = "PASS"

    try:
        if before_final_check is not None:
            before_final_check(inputs)
    except (Exception, KeyboardInterrupt) as error:
        try:
            finish_audit()
        except (Exception, KeyboardInterrupt) as preservation_error:
            error.add_note(f"Final preservation check also failed: {preservation_error}")
        raise
    finish_audit()
