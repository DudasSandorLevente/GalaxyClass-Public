from dataclasses import replace
from pathlib import Path
import os
import subprocess

import pytest
import torch
from torch_geometric.data import Data

from scripts import graph_cache_integrity as integrity
from source.GraphDiagnostics import read_failure_context
from source.TrainingData import AuthenticatedBatchLoader, TrainingDataSpec, open_training_data
from test_graph_cache_audit import complete, write_ledger
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


KEY = "train/batch_00000.pt"


def spec_for(paths, *, full=False):
    return TrainingDataSpec(paths.root, paths.references, integrity.sha256(paths.references),
                            full_batch_hash=full)


def pin(paths, ref, ledger):
    write_ledger(paths, ref, ledger)
    integrity.atomic_json(paths.references, ref)


def forbid(*args, **kwargs):
    pytest.fail("unexpected deserialization or file open")


@pytest.mark.parametrize("full", [False, True])
def test_loads_authenticated_batches_again_each_call(complete, monkeypatch, full):
    paths, _, _ = complete
    with open_training_data(spec_for(paths, full=full)) as context:
        loader = AuthenticatedBatchLoader(context)
        real_read = integrity.read_snapshot
        reads = []

        def read(path, *args, **kwargs):
            reads.append((path.relative_to(paths.cache_dir).as_posix(), kwargs["bounded"]))
            return real_read(path, *args, **kwargs)

        monkeypatch.setattr(integrity, "read_snapshot", read)
        first = loader.load("train", 0)
        assert loader.load("train", 0)[0] is not first[0]
        for split, batch, start, graphs in [
            ("train", 0, 0, first), ("train", 1, 2, loader.load("train", 1)),
            ("validation", 0, 0, loader.load("validation", 0)),
        ]:
            data = context.split_data(split)
            assert len(graphs) == min(2, len(data.labels) - start)
            for position, graph in enumerate(graphs, start):
                assert isinstance(graph, Data)
                assert all(graph[key].device.type == "cpu" for key in ("x", "edge_index", "y", "metadata"))
                assert graph.y.item() == data.labels[position]
                assert (graph.metadata.numpy()[0] == data.metadata[position]).all()
        assert reads == [(KEY, True), (KEY, True), ("train/batch_00001.pt", True),
                         ("validation/batch_00000.pt", True)]
    with pytest.raises(RuntimeError, match="closed"):
        loader.load("train", 0)


@pytest.mark.parametrize(("split", "batch", "error"), [
    ("unknown", 0, ValueError), ("test", 0, ValueError), ([], 0, ValueError),
    ("train", -1, IndexError), ("train", 2, IndexError), ("validation", 1, IndexError),
    ("train", True, TypeError), ("train", 0.0, TypeError), ("train", "0", TypeError),
])
def test_bad_arguments_rejected_before_io(complete, monkeypatch, split, batch, error):
    paths, _, _ = complete
    with open_training_data(spec_for(paths)) as context:
        monkeypatch.setattr(Path, "open", forbid)
        monkeypatch.setattr(torch, "load", forbid)
        with pytest.raises(error):
            AuthenticatedBatchLoader(context).load(split, batch)


def flip(data):
    return bytes([data[0] ^ 1]) + data[1:]


@pytest.mark.parametrize("case", ["shorter", "longer", "same_size", "missing", "directory",
                                 "hardlink", "junction", "symlink", "replacement", "full_hash"])
def test_windows_changes_after_preflight(complete, monkeypatch, case):
    paths, _, _ = complete
    path = paths.cache_dir / KEY
    with open_training_data(spec_for(paths, full=case == "full_hash")) as context:
        original = path.read_bytes()
        if case in {"shorter", "longer", "same_size", "full_hash"}:
            data = {"shorter": original[:-1], "longer": original + b"x"}.get(case, flip(original))
            path.write_bytes(data)
            message = "SHA-256 mismatch" if case in {"same_size", "full_hash"} else "size mismatch"
        elif case == "hardlink":
            os.link(path, paths.root / "file-link.pt")
            message = "filesystem entry"
        elif case == "junction":
            parent = path.parent
            moved = parent.rename(paths.cache_dir / "moved-train")
            result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(parent), str(moved)],
                                    capture_output=True)
            assert result.returncode == 0, result.stderr
            message = "linked path"
        else:
            moved = path.rename(path.with_suffix(".original"))
            message = "path type"
            if case == "directory":
                path.mkdir()
            elif case == "replacement":
                path.write_bytes(original)
                message = "identity differs from preflight"
            elif case == "symlink":
                try:
                    path.symlink_to(moved)
                except OSError as error:
                    if error.winerror == 1314:
                        pytest.skip("Windows symlink creation requires privilege (WinError 1314)")
                    raise
                message = "linked path"
        try:
            monkeypatch.setattr(torch, "load", forbid)
            with pytest.raises(ValueError, match=message) as caught:
                AuthenticatedBatchLoader(context).load("train", 0)
            assert read_failure_context(caught.value) == {
                "stage": "batch_snapshot", "split": "train", "batch_index": 0, "batch_path": KEY,
            }
        finally:
            if case == "junction":
                parent.rmdir()


@pytest.mark.parametrize("field", ["size", "sha256"])
def test_ledger_mismatch(complete, monkeypatch, field):
    paths, ref, ledger = complete
    record = ledger["batches"][KEY]["record"]
    record[field] = record[field] + 1 if field == "size" else "0" * 64
    pin(paths, ref, ledger)
    monkeypatch.setattr(torch, "load", forbid)
    if field == "size":
        with pytest.raises(ValueError, match="batch_inventory"):
            with open_training_data(spec_for(paths)):
                pytest.fail("invalid ledger size passed preflight")
    else:
        with open_training_data(spec_for(paths)) as context:
            with pytest.raises(ValueError, match="SHA-256 mismatch.*expected.*got"):
                AuthenticatedBatchLoader(context).load("train", 0)


def test_snapshot_is_the_only_deserialization_input(complete, monkeypatch):
    paths, _, _ = complete
    path = paths.cache_dir / KEY
    with open_training_data(spec_for(paths)) as context:
        original = path.read_bytes()
        real_open, read_snapshot, torch_load = Path.open, integrity.read_snapshot, torch.load
        opens = []

        def open_path(file, *args, **kwargs):
            if file == path:
                opens.append((args, kwargs))
            return real_open(file, *args, **kwargs)

        def replace_after_hash(*args, **kwargs):
            result = read_snapshot(*args, **kwargs)
            path.rename(path.with_suffix(".original"))
            with real_open(path, "wb") as stream:
                stream.write(flip(original))
            return result

        def deserialize(stream, **kwargs):
            assert stream.getvalue() == original
            assert kwargs == {"map_location": "cpu", "weights_only": False}
            return torch_load(stream, **kwargs)

        monkeypatch.setattr(Path, "open", open_path)
        monkeypatch.setattr(integrity, "read_snapshot", replace_after_hash)
        monkeypatch.setattr(torch, "load", deserialize)
        assert len(AuthenticatedBatchLoader(context).load("train", 0)) == 2
        assert opens == [(("rb",), {"buffering": 0})]


@pytest.mark.parametrize("case", ["short", "long", "growth", "io", "interrupt",
                                 "open_swap", "read_swap", "post_stat"])
def test_deterministic_snapshot_faults(complete, monkeypatch, case):
    paths, _, _ = complete
    path = paths.cache_dir / KEY
    with open_training_data(spec_for(paths)) as context:
        original = path.read_bytes()
        other = path.with_suffix(".other")
        other.write_bytes(original)
        opens, reads = [], []
        real_open = Path.open
        real_lstat = Path.lstat
        check = integrity._check_reader_handle
        checks = []

        def check_handle(name, stream):
            sig = check(name, stream)
            checks.append(sig)
            if case == "post_stat" and len(checks) == 2:
                return (*sig[:3], sig[3] + 1)
            return sig

        class FileDouble:
            def __init__(self):
                self.stream = real_open(other if case == "open_swap" else path, "rb", buffering=0)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.stream.close()

            def fileno(self):
                return self.stream.fileno()

            def read(self, length):
                reads.append(length)
                assert length == len(original) + 1
                if case == "io":
                    raise OSError("injected read failure")
                if case == "interrupt":
                    raise KeyboardInterrupt
                if case == "short":
                    return original[:-1]
                if case == "long":
                    return original + b"x"
                if case == "growth":
                    with real_open(path, "ab") as writer:
                        writer.write(b"x")
                return self.stream.read(length)

        def stat_path(file):
            # Inject the named file's new identity once the handle has read.
            return real_lstat(other if case == "read_swap" and file == path and reads else file)

        def open_path(file, *args, **kwargs):
            assert file == path and args == ("rb",) and kwargs == {"buffering": 0}
            result = FileDouble()
            opens.append(result.stream)
            return result

        loader = AuthenticatedBatchLoader(context)
        with monkeypatch.context() as patches:
            patches.setattr(Path, "open", open_path)
            patches.setattr(Path, "lstat", stat_path)
            patches.setattr(integrity, "_check_reader_handle", check_handle)
            patches.setattr(torch, "load", forbid)
            error = {"io": OSError, "interrupt": KeyboardInterrupt}.get(case, ValueError)
            message = {"open_swap": "path and open handle differ", "read_swap": "path and open handle differ",
                       "post_stat": "changed during read", "growth": "changed during read"}.get(case)
            with pytest.raises(error, match=message):
                loader.load("train", 0)
        assert len(opens) == 1 and opens[0].closed
        assert reads == ([] if case == "open_swap" else [len(original) + 1])
        if case in {"short", "long", "io", "interrupt", "post_stat", "open_swap"}:
            assert len(loader.load("train", 0)) == 2


@pytest.mark.parametrize(("case", "message"), [
    ("count", "Invalid batch size"), ("object", "attributes"), ("shape", "node_features"),
    ("dtype", "node_features"), ("nan", "node_finite"), ("nodes", "node_count"),
    ("coordinate", "coordinate_range"), ("density", "density_range"), ("edge", "edge_shape_dtype"),
    ("bounds", "edge_bounds"), ("loop", "self_loop"), ("duplicate", "duplicate_edges"),
    ("reverse", "reverse_edges"), ("isolated", "isolated_nodes"), ("label", "label"),
    ("metadata", "metadata"), ("metadata_nan", "non-finite"),
])
def test_authenticated_but_invalid_graph_content(complete, case, message):
    paths, ref, ledger = complete
    path = paths.cache_dir / KEY
    graphs = torch.load(path, weights_only=False)
    graph = graphs[1]
    if case == "count":
        graphs.pop()
    elif case == "object":
        graphs[1] = {}
    elif case == "shape":
        graph.x = graph.x[:, :2]
    elif case == "dtype":
        graph.x = graph.x.double()
    elif case in {"nan", "coordinate", "density"}:
        graph.x[0, 2 if case == "density" else 0] = float("nan") if case == "nan" else 1.1
    elif case == "nodes":
        graph.num_nodes = 4
    elif case == "edge":
        graph.edge_index = graph.edge_index.float()
    elif case in {"bounds", "loop", "duplicate", "reverse", "isolated"}:
        edges = {"bounds": [[0, 2], [2, 0]], "loop": [[0], [0]],
                 "duplicate": [[0, 1, 0], [1, 0, 1]], "reverse": [[0], [1]],
                 "isolated": [[0, 1], [1, 0]]}
        graph.edge_index = torch.tensor(edges[case])
        if case == "isolated":
            graph.x = torch.cat((graph.x, graph.x[:1]))
    elif case == "label":
        graph.y = torch.tensor([9])
    else:
        graph.metadata[0, 0] = float("nan") if case == "metadata_nan" else 999
    torch.save(graphs, path)
    ledger["batches"][KEY]["record"].update(sha256=integrity.sha256(path), size=path.stat().st_size)
    pin(paths, ref, ledger)
    with open_training_data(spec_for(paths, full=True)) as context:
        with pytest.raises(ValueError, match=message):
            AuthenticatedBatchLoader(context).load("train", 0)
