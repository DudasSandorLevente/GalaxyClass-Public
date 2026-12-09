"""Child process for the evaluator smoke, lock and interruption tests."""

from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import sys
import time


def record(path, value):
    pending = path.with_suffix(".pending")
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True)
    pending.rename(path)


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        stat = path.lstat()
        if path.is_file():
            assert stat.st_nlink == 1 and not path.is_symlink()
            result[path.relative_to(root).as_posix()] = (
                stat.st_size, hashlib.sha256(path.read_bytes()).hexdigest(), stat.st_dev, stat.st_ino)
    return result


def science(report):
    doc = json.loads(report)
    return {key: doc[key] for key in ("run", "model", "data", "coverage", "loss",
                                     "metrics", "cache_activity", "provenance", "evaluation_config")}


def main(plan_path, case, mode, point="-"):
    plan = json.loads(Path(plan_path).read_bytes())
    repo, case, runs, cache = map(Path, (plan["repo"], case, plan["runs"], plan["cache"]))
    run_id = plan["run_id"]
    root = runs / run_id
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    record(case / "process.json", dict(pid=os.getpid(), mode=mode, checkout=str(repo), executable=sys.executable))
    import torch
    from scripts import graph_cache_integrity as integrity
    from scripts.evaluate_galaxy_gnn import bootstrap_evaluation_numerics
    from source import TrainingCheckpoint as checkpoint, TrainingCommit as commit, TrainingConfig as config
    from source import EvaluationReportStore as reports
    from source.EvaluationEngine import evaluate_test
    from source.EvaluationModel import EvaluationRunReference, open_evaluation
    from source.EvaluationReport import decode_evaluation_report, encode_evaluation_report
    from source.GalaxyGNN import GalaxyGNN
    from source.TrainingEngine import make_adam
    from source.TrainingLoaders import EpochPass
    from source.TrainingMetrics import _export_contents
    from source.TrainingRunStore import RunLockBusy, lock_run, read_run, read_status
    from torch_geometric.nn import GCNConv

    def barrier(name, detail=None):
        if point != name:
            return
        marker = case / "barrier.json"
        if marker.exists():
            return
        record(marker, dict(pid=os.getpid(), point=name, detail=detail))
        if mode == "physical":
            print(f"READY FOR CTRL+C [{point}] Python PID={os.getpid()}", file=sys.stderr, flush=True)
        deadline = time.monotonic() + (900 if mode == "physical" else 180)
        while not (case / "release").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Unreleased barrier {point}")
            time.sleep(0.05)

    def inputs():
        return dict(repo_root=repo, reference_sha256=plan["data_sha"],
                    expected_run=EvaluationRunReference(**json.loads(Path(plan["refs"]).read_bytes())))

    if mode in {"probe", "cache"}:
        if mode == "cache":
            with integrity.reader_lock(cache / "_runs/writer.lock"):
                barrier("cache")
            return
        try:
            with lock_run(runs, run_id, repo_root=repo):
                run_lock = "free"
        except RunLockBusy:
            run_lock = "busy"
        try:
            with integrity.reader_lock(cache / "_runs/writer.lock"):
                cache_lock = "free"
        except RuntimeError as error:
            assert isinstance(error.__cause__, OSError)
            cache_lock = "busy"
        record(case / "locks.json", dict(run=run_lock, cache=cache_lock))
        return

    if mode == "run-audit":
        bootstrap_evaluation_numerics()
        with lock_run(runs, run_id, repo_root=repo) as writer, torch.random.fork_rng(devices=[]):
            definition = writer.definition
            model = GalaxyGNN()
            settings = dict(model=model, optimizer=make_adam(model, definition.config.training.adam))
            audit = commit.validate_commit_chain(writer, **settings)
            head = audit.head
            kwargs = commit._settings(definition, **settings)
            best = commit._load_checkpoint(root, head.best_checkpoint, kwargs)["model_state"]
            last = commit._load_checkpoint(root, head.last_checkpoint, kwargs)["model_state"]
            assert not checkpoint._exact(best, last)
            status = read_status(runs, run_id, repo_root=repo)
            assert status.state == "COMPLETED" and head.best_epoch < head.completed_epoch
            assert len(audit.events) >= 2 and audit.commits[-1].stop_reason
            assert audit.commits[0].completed_epoch is None
            for event in audit.events:
                assert event.record.train.coverage.accepted_samples == definition.config.data_identity.train.graphs
                assert event.record.validation.coverage.accepted_samples == definition.config.data_identity.validation.graphs
            jsonl, csv = _export_contents(audit.events)
            assert (root / "metrics/epochs.jsonl").read_bytes() == jsonl
            assert (root / "metrics/epochs.csv").read_bytes() == csv
            assert definition.manifest.source.git_head == plan["head"]
        refs = dict(manifest_sha256=integrity.sha256(root / "manifest.json"),
                    head_sha256=integrity.sha256(root / "state/HEAD.json"),
                    best_checkpoint_sha256=head.best_checkpoint.sha256)
        record(case / "run-audit.json", dict(audit=asdict(audit), status=asdict(status), references=refs,
                                              best_and_last_state_differ=True,
                                              source=asdict(definition.manifest.source)))
        return

    if mode == "result-audit":
        expected = json.loads((case.parent / "barrier.json").read_bytes()) if (case.parent / "barrier.json").exists() else None
        output = case.parent / "output"
        finals = list(output.rglob("*.json"))
        temps = list(output.rglob("*.tmp"))
        if point == "published":
            final, = finals
            raw = final.read_bytes()
            assert encode_evaluation_report(decode_evaluation_report(raw)) == raw
            if expected is not None:
                assert expected["detail"]["size"] == len(raw)
                assert expected["detail"]["sha256"] == hashlib.sha256(raw).hexdigest()
            if "baseline" in plan:
                assert science(raw) == science(Path(plan["baseline"]).read_bytes())
        else:
            assert not finals
        with lock_run(runs, run_id, repo_root=repo), integrity.reader_lock(cache / "_runs/writer.lock"):
            pass
        baseline = json.loads(Path(plan["inventory"]).read_bytes())
        actual = dict(run=inventory(root), data=inventory(Path(plan["data"])))
        assert json.loads(json.dumps(actual)) == {name: baseline[name] for name in actual}
        assert integrity.sha256(Path(plan["refs"])) == baseline["run_reference"]
        record(case / "audit.json", dict(finals=[str(p) for p in finals], temps=[str(p) for p in temps],
                                          locks_reacquired=True, preserved=True))
        return

    if mode == "control":
        bootstrap_evaluation_numerics()
        with open_evaluation(runs, run_id, **inputs()) as context:
            result = evaluate_test(context, batch_size=3)
            record(case / "control.json", dict(metrics=asdict(result.metrics),
                                                 loss=asdict(result.loss.cross_entropy),
                                                 coverage=result.coverage, model=result.model_state_sha256))
        return

    train = mode == "train"
    original_open, original_read, original_load = Path.open, integrity.read_snapshot, torch.load
    original_forward, original_accept = GalaxyGNN.forward, EpochPass.accept
    original_conv, write, install = GCNConv.forward, reports._write_report, reports._install_report
    allowed = {"train", "validation"} if train else {"test"}
    events = case / "trace.jsonl"
    counts = dict(opens=[], snapshots=[], deserializations=[], forward=[], accepted=[])
    snapshot_splits = {}
    active_split = None
    in_forward = False

    def payload_path(path):
        return path.suffix == ".pt" and path.is_relative_to(cache)

    def open_path(path, *args, **kwargs):
        if payload_path(path):
            assert path.parent.name in allowed
            counts["opens"].append(path.relative_to(cache).as_posix())
        return original_open(path, *args, **kwargs)

    def read(path, *args, **kwargs):
        result = original_read(path, *args, **kwargs)
        if payload_path(path):
            assert path.parent.name in allowed and kwargs["bounded"] and kwargs["expected_identity"]
            key = path.relative_to(cache).as_posix()
            counts["snapshots"].append(key)
            snapshot_splits[result[1]] = key
        return result

    def deserialize(stream, **kwargs):
        if kwargs.get("weights_only") is False:
            assert isinstance(stream, BytesIO)
            key = snapshot_splits[hashlib.sha256(stream.getvalue()).hexdigest()]
            counts["deserializations"].append(key)
        return original_load(stream, **kwargs)

    def accept(current, delivered):
        assert current._split in allowed
        assert all(sample.split == current._split for sample in delivered.samples)
        original_accept(current, delivered)
        counts["accepted"].extend((sample.split, sample.position, sample.global_index)
                                   for sample in delivered.samples)

    def forward(model, graphs, metadata):
        nonlocal in_forward
        split = active_split if train else "test"
        assert split in allowed and bool(model.training) == (split == "train")
        counts["forward"].append((split, graphs.y.tolist()))
        in_forward = True
        try:
            return original_forward(model, graphs, metadata)
        finally:
            in_forward = False

    def conv(model, *args, **kwargs):
        if in_forward:
            barrier("inference", {"inside": "GalaxyGNN.forward at its first GCNConv dispatch"})
        return original_conv(model, *args, **kwargs)

    def payload(path):
        raw = path.read_bytes()
        return dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), path=str(path))

    def written(stream, raw):
        write(stream, raw)
        barrier("fsync", dict(size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), path=stream.name))

    def rename(temporary, target):
        detail = payload(temporary) | {"target": str(target)}
        barrier("before", detail)
        install(temporary, target)
        barrier("after", detail)

    def forbidden(*args, **kwargs):
        raise AssertionError("Training operation invoked by evaluator")

    Path.open, integrity.read_snapshot, torch.load = open_path, read, deserialize
    GalaxyGNN.forward, EpochPass.accept = forward, accept
    GCNConv.forward, reports._write_report, reports._install_report = conv, written, rename
    if train:
        from source import TrainingTrainer as trainer

        def observe(method, split):
            def call(*args, **kwargs):
                nonlocal active_split
                active_split = split
                return method(*args, **kwargs)
            return call

        trainer.train_epoch = observe(trainer.train_epoch, "train")
        trainer.evaluate_split = observe(trainer.evaluate_split, "validation")
        script = repo / "scripts/train_galaxy_gnn.py"
        args = ["start", "--config", plan["config"], "--reference-sha256", plan["data_sha"]]
    else:
        torch.optim.Adam.step = torch.Tensor.backward = torch.autograd.backward = forbidden
        script = repo / "scripts/evaluate_galaxy_gnn.py"
        refs = json.loads(Path(plan["refs"]).read_bytes())
        args = ["evaluate", "--runs-root", str(runs), "--run-id", run_id, "--output-root", str(case / "output"),
                "--batch-size", "3", "--reference-sha256", plan["data_sha"],
                "--manifest-sha256", refs["manifest_sha256"], "--head-sha256", refs["head_sha256"],
                "--best-checkpoint-sha256", refs["best_checkpoint_sha256"]]
    sys.argv = [str(script), *args]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        record(events, counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
