from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pickle import UnpicklingError
from pathlib import Path
import random
import subprocess

import numpy as np
import pytest
import torch

from scripts import graph_cache_integrity as integrity
from source.EvaluationData import (
    AuthenticatedTestBatchLoader, EvaluationDataSpec, make_evaluation_dataset,
    open_evaluation_data, open_test_pass,
)
from source.TrainingConfig import DataConfig, DataIdentity, SplitIdentity
from source.TrainingData import AuthenticatedBatchLoader, make_training_dataset, open_training_data
from source.TrainingLoaders import DeliveredBatch, TrainingLoaderConfig, TrainingLoaders
from test_graph_cache_audit import complete
from test_training_batch_loader import flip, pin, spec_for
from test_training_monitoring_integration import monitoring_inputs
from test_validate_graph_cache import migration_project, reference, synthetic_inputs


KEY = "test/batch_00000.pt"


def evaluation_spec(paths):
    return EvaluationDataSpec(paths.root, paths.references, integrity.sha256(paths.references))


def expected_identity(paths, ref, spec):
    canonical = ref["canonical"]
    quality = ref["quality_artifacts"]
    cache = ref["cache"]
    data = DataConfig(str(paths.root), str(paths.references), str(paths.cache_dir), str(paths.quality_dir), True)
    return DataIdentity(
        data, ref["reference_id"], spec.reference_sha256, "full_batch_hash",
        canonical["hdf5_sha256"], canonical["hdf5_size_bytes"], canonical["graphs"],
        canonical["split_sha256"], canonical["preprocessing_sha256"], quality["split_sha256"],
        quality["preprocessing_sha256"], quality["manifest_sha256"], cache["manifest_sha256"],
        cache["ledger_sha256"], cache["batch_size"],
        *(SplitIdentity(**cache["splits"][name]) for name in ("train", "validation", "test")),
    )


def inventory(root):
    return {path.relative_to(root).as_posix(): (path.stat().st_size, integrity.sha256(path))
            for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("monitoring_inputs", [True], indirect=True)
def test_instrumented_split_isolation_and_order(monitoring_inputs, monkeypatch):
    training, paths = monitoring_inputs
    spec = EvaluationDataSpec(training.root, training.references, training.reference_sha256)
    original_open = Path.open
    original_load = torch.load
    original_snapshot = integrity.read_snapshot
    opens, loads, snapshots = [], [], []
    expected_payloads = {hashlib.sha256(path.read_bytes()).hexdigest(): path
                         for path in paths.cache_dir.glob("*/batch_*.pt")}

    def open_path(path, *args, **kwargs):
        if path.suffix == ".pt":
            opens.append(path.relative_to(paths.cache_dir).as_posix())
        return original_open(path, *args, **kwargs)

    def read(path, *args, **kwargs):
        if path.suffix == ".pt":
            assert kwargs["bounded"] and kwargs["expected_identity"]
            snapshots.append(path.relative_to(paths.cache_dir).as_posix())
        return original_snapshot(path, *args, **kwargs)

    def deserialize(stream, **kwargs):
        assert isinstance(stream, BytesIO)
        path = expected_payloads[hashlib.sha256(stream.getvalue()).hexdigest()]
        loads.append(path.relative_to(paths.cache_dir).as_posix())
        return original_load(stream, **kwargs)

    with monkeypatch.context() as patches:
        patches.setattr(Path, "open", open_path)
        patches.setattr(integrity, "read_snapshot", read)
        patches.setattr(torch, "load", deserialize)
        with open_evaluation_data(spec) as context:
            assert opens == loads == snapshots == []
            before = context.test_data()
            assert before.indices.tolist() == [9, 10, 11, 12, 13]
            before.indices[:] = 0
            before.labels[:] = 0
            before.metadata[:] = 0
            assert context.test_data().indices.tolist() == [9, 10, 11, 12, 13]
            assert context.test_data().labels.tolist() == [2, 3, 4, 5, 6]
            assert np.any(context.test_data().metadata != 0)
            assert not hasattr(context, "split_data")
            with pytest.raises(TypeError):
                AuthenticatedTestBatchLoader(context).load("train", 0)
            with pytest.raises(TypeError):
                AuthenticatedBatchLoader(context)
            with pytest.raises(TypeError):
                make_training_dataset(context, "train")
            with pytest.raises(TypeError):
                TrainingLoaders(context, TrainingLoaderConfig())
            rng = torch.get_rng_state()
            py_rng = random.getstate()
            np_rng = np.random.get_state()
            seen, batch_sizes = [], []
            with open_test_pass(context, batch_size=3) as current:
                assert opens == loads == []
                with pytest.raises(RuntimeError, match="already active"):
                    with open_test_pass(context, batch_size=2):
                        pytest.fail()
                for batch in current:
                    assert "global_index" not in batch.graphs
                    assert all(sample.split == "test" for sample in batch.samples)
                    seen.extend((sample.position, sample.global_index) for sample in batch.samples)
                    batch_sizes.append(batch.graphs.num_graphs)
                    current.accept(batch)
                coverage = current.finish()
            pairs = list(enumerate((9, 10, 11, 12, 13)))
            reference_digest = hashlib.sha256(
                b"".join(value.to_bytes(8, "little", signed=True)
                         for value in (5, *(value for pair in pairs for value in pair)))
            ).hexdigest()
            assert batch_sizes == [3, 2]
            assert seen == pairs
            assert coverage == (5, 5, 5, 2, 2, reference_digest)
            assert torch.equal(torch.get_rng_state(), rng)
            assert random.getstate() == py_rng
            np.testing.assert_equal(np.random.get_state(), np_rng)
        assert opens == loads == snapshots == [f"test/batch_{i:05d}.pt" for i in range(3)]
        print("EVALUATION_ISOLATION " + json.dumps(dict(preflight_payload_opens=0, opens=opens,
                                                      deserializations=loads, snapshots=snapshots)))
        print("EVALUATION_COVERAGE " + json.dumps(dict(coverage=coverage._asdict(), pairs=seen,
                                                     loader_batches=batch_sizes, rng_preserved=True)))
        opens.clear()
        loads.clear()
        with open_training_data(training) as context:
            assert context.split_config("test")["galaxy_count"] == 5
            assert context.batch_records[KEY]["record"]["indices"] == (9, 10)
            with pytest.raises(KeyError):
                context.split_data("test")
            with pytest.raises(ValueError):
                AuthenticatedBatchLoader(context).load("test", 0)
            with pytest.raises(ValueError):
                make_training_dataset(context, "test")
            with pytest.raises(TypeError):
                make_evaluation_dataset(context)
            assert opens == loads == []
            AuthenticatedBatchLoader(context).load("train", 0)
            AuthenticatedBatchLoader(context).load("validation", 0)
        assert opens == loads == ["train/batch_00000.pt", "validation/batch_00000.pt"]
        print("TRAINING_ISOLATION " + json.dumps(dict(opens=opens, deserializations=loads)))


def test_independent_identity_and_preservation(complete):
    paths, ref, _ = complete
    spec = evaluation_spec(paths)
    expected = expected_identity(paths, ref, spec)
    before = inventory(paths.root)
    with open_evaluation_data(spec, expected_identity=expected) as context:
        assert context.data_identity == replace(expected, preflight_mode="inventory_only",
                                                locations=replace(expected.locations, full_batch_hash=False))
        assert context.data_identity.test.fingerprint == ref["cache"]["splits"]["test"]["fingerprint"]
        assert AuthenticatedTestBatchLoader(context).load(0)
    for wrong, field in (
        (replace(expected, reference_id="other"), "reference_id"),
        (replace(expected, locations=replace(expected.locations, references=str(paths.root / "other.json"))),
         "locations"),
        (replace(expected, test=replace(expected.test, fingerprint="0" * 64)), "test"),
    ):
        with pytest.raises(ValueError, match=f"identity mismatch: {field}"):
            with open_evaluation_data(spec, expected_identity=wrong):
                pytest.fail()
    assert inventory(paths.root) == before
    with integrity.writer_lock(paths.cache_dir / "_runs/writer.lock"):
        pass
    print("EVALUATION_PRESERVATION " + json.dumps(dict(files=len(before), size_sha256_equal=True,
                                                      lock_reacquired=True)))


@pytest.mark.parametrize("fault", ["reference", "fingerprint", "manifest", "ledger", "indices", "size"])
def test_invalid_preflight_rejects_before_payload(complete, monkeypatch, fault):
    paths, ref, ledger = complete
    spec = evaluation_spec(paths)
    message = "SHA-256 mismatch"
    if fault == "reference":
        spec = replace(spec, reference_sha256="0" * 64)
    elif fault == "fingerprint":
        ref["cache"]["splits"]["test"]["fingerprint"] = "0" * 64
        integrity.atomic_json(paths.references, ref)
        spec = evaluation_spec(paths)
        message = "fingerprint mismatch: test"
    elif fault in {"manifest", "ledger"}:
        name = "manifest" if fault == "manifest" else "batches"
        (paths.cache_dir / f"_runs/{name}.json").write_bytes(b"{}")
    else:
        record = ledger["batches"][KEY]["record"]
        if fault == "indices":
            record["indices"].reverse()
            message = "canonical index slice"
        else:
            record["size"] += 1
            message = "batch_inventory"
        pin(paths, ref, ledger)
        spec = evaluation_spec(paths)
    real_open = Path.open

    def guarded(path, *args, **kwargs):
        assert path.suffix != ".pt"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected deserialization"))
    with pytest.raises(ValueError, match=message):
        with open_evaluation_data(spec):
            pytest.fail()


@pytest.mark.parametrize("fault", ["corrupt", "label", "metadata", "graph"])
def test_authenticated_bad_payload(complete, fault):
    paths, ref, ledger = complete
    path = paths.cache_dir / KEY
    if fault == "corrupt":
        path.write_bytes(b"not a Torch payload")
        error, message = (RuntimeError, ValueError, EOFError, UnpicklingError), None
    else:
        graphs = torch.load(path, weights_only=False)
        if fault == "label":
            graphs[-1].y[:] = 9
        elif fault == "metadata":
            graphs[-1].metadata[0, 0] = 999
        else:
            graphs[-1].x[0, 0] = float("nan")
        torch.save(graphs, path)
        error, message = ValueError, {"label": "label", "metadata": "metadata", "graph": "finite"}[fault]
    ledger["batches"][KEY]["record"].update(sha256=integrity.sha256(path), size=path.stat().st_size)
    pin(paths, ref, ledger)
    with open_evaluation_data(evaluation_spec(paths)) as context:
        dataset = make_evaluation_dataset(context)
        with pytest.raises(error, match=message):
            dataset[0]
        assert dataset.cached_batch_ids == ()
        assert dataset.cache_stats == (0, 1, 0, 1)


@pytest.mark.parametrize("fault", ["hash", "replacement", "hardlink", "junction", "symlink", "during_read"])
def test_test_path_and_snapshot_faults(complete, monkeypatch, fault):
    paths, _, _ = complete
    path = paths.cache_dir / KEY
    with open_evaluation_data(evaluation_spec(paths)) as context:
        data = path.read_bytes()
        moved = paths.root / "original.pt"
        if fault == "hash":
            path.write_bytes(flip(data))
            message = "SHA-256 mismatch"
        elif fault == "replacement":
            path.rename(moved)
            path.write_bytes(data)
            message = "identity differs from preflight"
        elif fault == "hardlink":
            os.link(path, moved)
            message = "filesystem entry"
        elif fault == "junction":
            path.parent.rename(moved)
            result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(path.parent), str(moved)],
                                    capture_output=True)
            assert result.returncode == 0, result.stderr
            message = "linked path"
        elif fault == "symlink":
            path.rename(moved)
            try:
                path.symlink_to(moved)
            except OSError as error:
                if error.winerror == 1314:
                    pytest.skip("Windows symlink creation requires privilege (WinError 1314)")
                raise
            message = "linked path"
        else:
            check = integrity._check_reader_handle
            accesses = 0

            def change(name, stream):
                nonlocal accesses
                if name == path:
                    accesses += 1
                    if accesses == 2:
                        path.write_bytes(data + b"x")
                return check(name, stream)

            monkeypatch.setattr(integrity, "_check_reader_handle", change)
            message = "changed during read"
        monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unexpected deserialization"))
        try:
            with pytest.raises(ValueError, match=message) as caught:
                AuthenticatedTestBatchLoader(context).load(0)
            if fault in {"hardlink", "junction", "symlink"}:
                print(f"INPUT_REJECTION {fault} {type(caught.value).__name__}: {caught.value}")
        finally:
            if fault == "junction":
                path.parent.rmdir()


@pytest.mark.parametrize("monitoring_inputs", [True], indirect=True)
def test_lru_preserves_prior_batch_on_failure(monitoring_inputs):
    spec, paths = monitoring_inputs
    evaluation = EvaluationDataSpec(spec.root, spec.references, spec.reference_sha256)
    path = paths.cache_dir / "test/batch_00001.pt"
    with open_evaluation_data(evaluation) as context:
        dataset = make_evaluation_dataset(context)
        assert dataset.cache_stats == (0, 0, 0, 0)
        for index in (True, 1.0, -1, 5):
            with pytest.raises((TypeError, IndexError)):
                dataset[index]
        loader = AuthenticatedTestBatchLoader(context)
        for batch_id in (True, 1.0, -1, 3):
            with pytest.raises((TypeError, IndexError)):
                loader.load(batch_id)
        graph = dataset[0]
        graph.y[:] = 9
        original = path.read_bytes()
        try:
            path.write_bytes(flip(original))
            with pytest.raises(ValueError, match="SHA-256 mismatch"):
                dataset[2]
            assert dataset.cached_batch_ids == (0,)
            assert dataset[0].y.item() == 2
            assert dataset.cache_stats == (1, 2, 1, 1)
        finally:
            path.write_bytes(original)
    for consume in (lambda: dataset[0], lambda: loader.load(0), context.test_data):
        with pytest.raises(RuntimeError, match="closed"):
            consume()


@pytest.mark.parametrize("exception", [None, RuntimeError, KeyboardInterrupt])
def test_context_exit_and_lock_contention(complete, exception):
    paths, _, _ = complete
    lock = paths.cache_dir / "_runs/writer.lock"
    spec = evaluation_spec(paths)
    with integrity.writer_lock(lock):
        with pytest.raises(RuntimeError, match="Cache reader lock unavailable"):
            with open_evaluation_data(spec):
                pytest.fail()
    if exception is None:
        with open_evaluation_data(spec) as context:
            assert context.active
    else:
        with pytest.raises(exception, match="interrupt fixture"):
            with open_evaluation_data(spec) as context:
                with pytest.raises((OSError, RuntimeError)):
                    with integrity.writer_lock(lock):
                        pytest.fail()
                raise exception("interrupt fixture")
    assert not context.active
    with integrity.writer_lock(lock):
        pass
    print("EVALUATION_LOCK " + json.dumps(dict(exit=exception.__name__ if exception else "normal",
                                              contended_open_rejected=True, reacquired=True)))


@pytest.mark.parametrize("fault", ["duplicate", "order", "split", "global_index", "foreign", "expired",
                                  "incomplete", "not_exhausted"])
def test_pass_rejects_invalid_delivery(complete, fault):
    paths, _, _ = complete
    with open_evaluation_data(evaluation_spec(paths)) as context:
        with open_test_pass(context, batch_size=1) as current:
            first = next(current)
            if fault in {"duplicate", "order", "split", "global_index"}:
                if fault == "duplicate":
                    current.accept(first)
                    batch = next(current)
                else:
                    batch = first
                sample = batch.samples[0]
                delta = {"duplicate": {"position": 0}, "order": {"position": 1},
                         "split": {"split": "train"}, "global_index": {"global_index": -1}}[fault]
                object.__setattr__(batch, "samples", (replace(sample, **delta),))
                with pytest.raises(ValueError, match="duplicated|out of order|split|global index"):
                    current.accept(batch)
            elif fault in {"foreign", "expired"}:
                if fault == "expired":
                    next(current)
                batch = DeliveredBatch(first.graphs, first.samples) if fault == "foreign" else first
                with pytest.raises(ValueError, match="pending"):
                    current.accept(batch)
            else:
                current.accept(first)
            if fault == "not_exhausted":
                current.accept(next(current))
            else:
                list(current)
            with pytest.raises(ValueError, match="Incomplete test pass"):
                current.finish()
