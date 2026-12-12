"""Integrity records and exclusive writer locking for the cache CLI."""

from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import math
import os
import stat
from tempfile import NamedTemporaryFile

def entry_type(path):
    """Recognize plain filesystem entries without following links."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Unexpected linked path: {path}")
    if stat.S_ISDIR(info.st_mode):
        return "directory"
    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        return "file"
    raise ValueError(f"Unexpected filesystem entry: {path}")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    """Publish JSON in the same directory using an owned temporary file."""
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                            mode="w", encoding="utf-8", delete=False) as stream:
        temporary = path.parent / os.path.basename(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def read_record(path):
    if entry_type(path) != "file":
        raise ValueError(f"Missing or invalid integrity record: {path}")
    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=unique_keys,
                           parse_constant=invalid_constant, parse_float=finite_float)
    except ValueError as error:
        raise ValueError(f"Invalid JSON record: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def unique_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        invalid_constant(value)
    return result


def strict_equal(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _reader_signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _check_reader_handle(path, stream):
    if entry_type(path) != "file":
        raise ValueError(f"Missing or invalid input file: {path}")
    named = path.lstat()
    opened = os.fstat(stream.fileno())
    if not opened.st_ino or _reader_signature(named) != _reader_signature(opened):
        raise ValueError(f"Input path and open handle differ: {path}")
    return _reader_signature(opened)


def read_snapshot(path, expected_sha256=None, *, expected_size=None, bounded=False,
                  expected_identity=None):
    """Read a plain file once and verify the bytes returned to the caller."""
    if bounded and (type(expected_size) is not int or expected_size <= 0):
        raise ValueError(f"Expected a positive input size: {path}")
    if entry_type(path) != "file":
        raise ValueError(f"Missing or invalid input file: {path}")
    named = None
    if bounded:
        named = _reader_signature(path.lstat())
        if expected_identity is not None and named[:2] != expected_identity:
            raise ValueError(f"Input identity differs from preflight: {path}")
        if named[2] != expected_size:
            raise ValueError(f"Input size mismatch: {path}: expected {expected_size}, got {named[2]}")
    with (path.open("rb", buffering=0) if bounded else path.open("rb")) as stream:
        before = _check_reader_handle(path, stream)
        if bounded and before != named:
            raise ValueError(f"Input changed during open: {path}")
        data = stream.read(expected_size + 1) if bounded else stream.read()
        if before != _check_reader_handle(path, stream):
            raise ValueError(f"Input changed during read: {path}")
        if bounded and len(data) != expected_size:
            raise ValueError(f"Input size mismatch: {path}: expected {expected_size}, got {len(data)}")
        if len(data) != before[2]:
            raise ValueError(f"Input changed during read: {path}")
    if expected_size is not None and len(data) != expected_size:
        raise ValueError(f"Input size mismatch: {path}")
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        details = f": expected {expected_sha256}, got {digest}" if bounded else ""
        raise ValueError(f"Input SHA-256 mismatch: {path}{details}")
    return data, digest


def decode_json_snapshot(data, path):
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=unique_keys,
                           parse_constant=invalid_constant, parse_float=finite_float)
    except ValueError as error:
        raise ValueError(f"Invalid UTF-8 JSON record: {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_verified_json(path, expected_sha256, *, expected_size=None):
    data, _ = read_snapshot(path, expected_sha256, expected_size=expected_size)
    return decode_json_snapshot(data, path)


@contextmanager
def reader_lock(path):
    """Hold the writer's Windows byte range through an existing read-only handle."""
    import msvcrt

    if entry_type(path) != "file":
        raise ValueError(f"Missing or invalid cache lock: {path}")
    with path.open("rb") as stream:
        before = _check_reader_handle(path, stream)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f"Cache reader lock unavailable: {path}") from error
        try:
            if before != _check_reader_handle(path, stream):
                raise ValueError(f"Cache lock changed during acquisition: {path}")
            yield stream
            if before != _check_reader_handle(path, stream):
                raise ValueError(f"Cache lock changed during validation: {path}")
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def validate_records(records, configs, arrays=None):
    """Check the shared ledger, including records outside the selected splits."""
    _validate_records(records, configs, arrays, sum(c["galaxy_count"] for c in configs.values()))


def validate_quality_records(records, configs, arrays, canonical_size, excluded_indices, population):
    """Validate a quality ledger against independently established dataset inputs.

    canonical_size comes from the verified HDF5 and canonical splits. arrays
    and excluded_indices come from the independently validated quality dataset.
    """
    import numpy as np

    names = {"train", "validation", "test"}
    if (type(canonical_size) is not int or canonical_size <= 0
            or configs.keys() != names or arrays.keys() != names):
        raise ValueError("Invalid canonical size or quality splits")
    active = []
    sizes = {}
    for name in sorted(names):
        indices = arrays[name][0]
        if not isinstance(indices, np.ndarray) or indices.ndim != 1 or indices.dtype != np.int64:
            raise ValueError(f"Invalid quality indices: {name}")
        sizes[name] = len(indices)
        if type(configs[name]["galaxy_count"]) is not int or configs[name]["galaxy_count"] != len(indices):
            raise ValueError(f"Invalid quality split size: {name}")
        active.extend(indices.tolist())
    excluded = list(excluded_indices)
    combined = active + excluded
    if (len(combined) != canonical_size or len(set(combined)) != canonical_size
            or any(type(index) is not int or not 0 <= index < canonical_size for index in combined)):
        raise ValueError("Active and excluded indices must partition the canonical dataset")
    expected = {
        "canonical_size": canonical_size,
        "active_size": len(active),
        "split_sizes": sizes,
        "excluded_indices": excluded,
    }
    if not isinstance(population, dict) or not strict_equal(population, expected):
        raise ValueError("Quality manifest population differs from verified inputs")
    _validate_records(records, configs, arrays, canonical_size)


def _validate_records(records, configs, arrays, total):
    from source.GraphCache import validate_sha256

    if not isinstance(records, dict):
        raise ValueError("Expected batch ledger object")
    for key, record in records.items():
        fields = {"split", "batch_id", "path", "size", "sha256",
                  "graph_count", "indices", "fingerprint"}
        if not isinstance(record, dict) or record.keys() != fields:
            raise ValueError(f"Invalid ledger fields: {key}")
        split, batch_id = record["split"], record["batch_id"]
        if not isinstance(split, str) or split not in configs or type(batch_id) is not int:
            raise ValueError(f"Invalid ledger split or batch ID: {key}")
        config = configs[split]
        size = config["batch_size"]
        start = batch_id * size
        count = min(size, config["galaxy_count"] - start)
        expected = f"{split}/batch_{batch_id:05d}.pt"
        indices = record["indices"]
        if (batch_id < 0 or count <= 0 or key != expected or record["path"] != expected
                or type(record["size"]) is not int or record["size"] <= 0
                or type(record["graph_count"]) is not int or record["graph_count"] != count
                or not isinstance(indices, list) or len(indices) != count
                or any(type(i) is not int or not 0 <= i < total for i in indices)
                or len(set(indices)) != count or record["fingerprint"] != config["fingerprint"]):
            raise ValueError(f"Invalid ledger entry: {key}")
        validate_sha256(record["sha256"], f"Batch digest for {key}")
        if arrays is not None and indices != arrays[split][0][start:start + count].tolist():
            raise ValueError(f"Invalid canonical index slice: {key}")


def file_signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def writer_lock(path):
    """Windows byte-range lock for cooperative writers. Keep the lock file."""
    import msvcrt

    entry_type(path)
    with path.open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f"Cache writer lock unavailable: {path}") from error
        try:
            yield stream
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def validate_batch(directory, config, batch_id, labels, metadata, *, stream=None, validate_graph=None):
    """Validate a trusted batch against the ordered canonical slice."""
    import numpy as np
    import torch
    from torch_geometric.data import Data

    from source.GraphCache import batch_path, load_batch

    path = batch_path(directory, batch_id)
    if stream is None and entry_type(path) != "file":
        raise ValueError(f"Expected batch file: {path}")
    try:
        graphs = load_batch(directory, config, batch_id, stream=stream)
    except Exception as error:
        raise ValueError(f"Cannot read batch {path}: {error}") from error
    for offset, (graph, label, row) in enumerate(zip(graphs, labels, metadata, strict=True)):
        if validate_graph is not None:
            validate_graph(offset, graph, label, row)
        where = f"{path}, graph {offset}"
        if not isinstance(graph, Data) or not {"x", "edge_index", "y", "metadata"} <= set(graph.keys()):
            raise ValueError(f"{where}: missing PyG graph attributes")
        x, edges, y, saved_metadata = graph.x, graph.edge_index, graph.y, graph.metadata
        if not all(isinstance(field, torch.Tensor) for field in (x, edges, y, saved_metadata)):
            raise ValueError(f"{where}: expected tensor attributes")
        if (x.ndim != 2 or x.shape[1] != 3 or x.dtype != torch.float32
                or not 0 < len(x) <= config["graph_params"]["neuron_count"]
                or graph.num_nodes != len(x) or not torch.isfinite(x).all()
                or not ((x[:, :2] >= 0) & (x[:, :2] <= 1)).all()):
            raise ValueError(f"{where}: invalid node features")
        if (edges.ndim != 2 or edges.shape[0] != 2 or edges.dtype != torch.long
                or not edges.shape[1] or not ((edges >= 0) & (edges < len(x))).all()):
            raise ValueError(f"{where}: invalid edge index")
        pairs = set(map(tuple, edges.T.tolist()))
        if (len(pairs) != edges.shape[1] or len(set(edges[0].tolist())) != len(x)
                or any(a == b or (b, a) not in pairs for a, b in pairs)):
            raise ValueError(f"{where}: invalid undirected edge representation")
        if y.shape != (1,) or y.dtype != torch.long or y.item() != label:
            raise ValueError(f"{where}: label mismatch")
        if not np.array_equal(saved_metadata.numpy(), row[None, :]) or saved_metadata.dtype != torch.float32:
            raise ValueError(f"{where}: metadata mismatch")
    return graphs


def batch_record(root, split, batch_id, config, indices, labels, metadata, previous=None):
    from source.GraphCache import batch_path

    directory = root / split
    path = batch_path(directory, batch_id)
    if entry_type(path) != "file":
        raise ValueError(f"Expected batch file: {path}")
    start = batch_id * config["batch_size"]
    section = slice(start, start + config["batch_size"])
    index_slice = indices[section]
    named_signature = file_signature(path.stat())
    with path.open("rb") as stream:
        signature = file_signature(os.fstat(stream.fileno()))
        contents = stream.read()
        if (signature[:4] != named_signature[:4]
                or file_signature(os.fstat(stream.fileno())) != signature
                or len(contents) != signature[2]):
            raise ValueError(f"Batch changed during reading: {path}")
    record = {
        "split": split, "batch_id": batch_id, "path": path.relative_to(root).as_posix(),
        "size": len(contents), "sha256": hashlib.sha256(contents).hexdigest(),
        "graph_count": len(index_slice),
        "indices": index_slice.tolist(), "fingerprint": config["fingerprint"],
    }
    if previous is not None and not strict_equal(previous, record):
        raise ValueError(f"Batch integrity record mismatch: {path}")
    validate_batch(directory, config, batch_id, labels[index_slice], metadata[section],
                   stream=BytesIO(contents))
    if entry_type(path) != "file" or file_signature(path.stat()) != named_signature:
        raise ValueError(f"Batch changed during validation: {path}")
    return record


def inspect_split(root, split, config, indices, labels, metadata, records):
    from source.GraphCache import batch_path, read_config

    directory = root / split
    count = (config["galaxy_count"] + config["batch_size"] - 1) // config["batch_size"]
    if entry_type(directory) not in (None, "directory"):
        raise ValueError(f"Invalid split directory: {directory}")
    present = {p.name for p in directory.iterdir()} if directory.is_dir() else set()
    expected = {batch_path(directory, i).name for i in range(count)}
    if present - expected - {"config.json"}:
        raise ValueError(f"Unexpected split entries in {directory}: {sorted(present - expected - {'config.json'})}")
    if present:
        if entry_type(directory / "config.json") != "file":
            raise ValueError(f"Missing config: {directory}")
        if read_config(directory, config["fingerprint"]) != config:
            raise ValueError(f"Configuration mismatch: {directory}")
    known = {f"{split}/{name}" for name in expected}
    if any(k.startswith(split + "/") and k not in known for k in records):
        raise ValueError(f"Unknown ledger entry for {split}")
    for i in range(count):
        path = batch_path(directory, i)
        key = path.relative_to(root).as_posix()
        if (path.name in present) != (key in records):
            raise ValueError(f"Batch and ledger presence mismatch: {path}. Manual recovery required.")
        if key in records and indices is not None:
            if not isinstance(records[key], dict):
                raise ValueError(f"Invalid ledger entry: {key}")
            batch_record(root, split, i, config, indices, labels, metadata, records[key])
        elif key in records:
            if entry_type(path) != "file" or path.stat().st_size != records[key]["size"]:
                raise ValueError(f"Batch file type or size differs from ledger: {path}")
