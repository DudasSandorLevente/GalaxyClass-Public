from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch

from scripts import graph_cache_integrity as integrity
from source import EvaluationCompatibility as compatibility
from source import EvaluationModel as evaluator
from source import TrainingCheckpoint as checkpoint
from source import TrainingCommit as commit
from source import TrainingConfig as config
from source import TrainingEngine as engine
from source import TrainingMetrics as metrics
from source import TrainingRunStore as store
from source.CachedGalaxyDataset import CacheStats
from source.EvaluationModel import EvaluationRunReference, open_evaluation
from source.GalaxyGNN import GalaxyGNN
from source.TrainingData import open_training_data
from source.TrainingDecisions import initial_decision, update_decision
from source.TrainingLoaders import CacheActivity, Coverage, make_training_loaders
from test_training_checkpoint import assert_exact
from test_training_config import make_config
from test_training_monitoring_integration import monitoring_inputs
from test_validate_graph_cache import reference


REPO = Path(__file__).resolve().parents[1]
ATTEMPT = "attempt-1"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE).strip()


def git_commit(root, title):
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-m", title)


@pytest.fixture(scope="module")
def training_checkout(tmp_path_factory):
    root = tmp_path_factory.mktemp("training-source")
    git(root, "init")
    git(root, "config", "core.autocrlf", "false")
    python_files = {name for name in git(REPO, "ls-files", "--", "source", "scripts").splitlines()
                    if name.endswith(".py")}
    files = python_files | set(compatibility.RELEVANT_SOURCES) | {
        "source/EvaluationData.py", "source/EvaluationCompatibility.py", "source/EvaluationModel.py",
        "source/EvaluationEngine.py",
    }
    for name in sorted(files):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, path)
    git(root, "add", "--", *sorted(files))
    git_commit(root, "Synthetic training source")
    return root, config.collect_source_provenance(root)


def fixture_split(name, samples, batches, ce):
    zero, one = engine.MetricValue(0.0, False), engine.MetricValue(1.0, True)
    classification = engine.ClassificationMetrics(
        ((samples,) + (0,) * 9,) + ((0,) * 10,) * 9, one,
        (engine.ClassMetrics(one, one, one, samples),) + (engine.ClassMetrics(zero, zero, zero, 0),) * 9,
        engine.MetricValue(0.1, True), one,
    )
    return engine.SplitResult(
        name, Coverage(samples, samples, samples, samples, batches, 0, True),
        CacheActivity(CacheStats(0, 0, 0, 0), CacheStats(0, samples, samples, 0)),
        engine.LossResult(engine.LossTotal(float(samples * ce), float(samples)), None), classification,
    )


@pytest.fixture
def scenario(monitoring_inputs, training_checkout, tmp_path, monkeypatch, request):
    # Unit cases inject observed profiles. The separate checkout test supplies
    # the real global settings in a fresh process, so the suite leaves them alone.
    runtime = replace(config.collect_runtime_provenance(), numeric=compatibility.EVALUATOR_NUMERIC_PROFILE)
    monkeypatch.setattr(config, "collect_runtime_provenance", lambda: runtime)
    monkeypatch.setattr(compatibility, "collect_runtime_provenance", lambda: runtime)
    spec, paths = monitoring_inputs
    _, source = training_checkout
    with open_training_data(spec) as data:
        proposal = make_config(tmp_path, spec, policy=getattr(request, "param", "unweighted"))
        proposal = replace(proposal, training=replace(proposal.training, epoch_limit=2))
        cfg = config.resolve_run_config(proposal, data, reference_sha256=spec.reference_sha256)
        manifest = config.RunManifest(1, cfg.run_id, config.resolved_config_sha256(cfg),
                                      source, cfg.environment, cfg.data_identity)
        with torch.random.fork_rng(devices=[]):
            model = GalaxyGNN()
        optimizer = engine.make_adam(model, cfg.training.adam)
        loaders = make_training_loaders(data, cfg.training.loaders)
        decision = initial_decision(cfg.training.early_stopping, epoch_limit=2)
        initial = checkpoint.capture_checkpoint(
            config=cfg, manifest=manifest, model=model, optimizer=optimizer, loaders=loaders,
            decision=decision, global_step=0, attempt_id=ATTEMPT, checkpoint_id=uuid4().hex)
    monkeypatch.setattr(compatibility, "collect_source_provenance", lambda root: source)

    def forbidden(*args, **kwargs):
        pytest.fail("60003 must not forward or restore training-only state")

    monkeypatch.setattr(GalaxyGNN, "forward", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "load_state_dict", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    monkeypatch.setattr(checkpoint, "restore_rng_state", forbidden)
    monkeypatch.setattr(checkpoint, "restore_checkpoint", forbidden)
    return SimpleNamespace(spec=spec, cache=paths.cache_dir, cfg=cfg, manifest=manifest, model=model,
                           optimizer=optimizer, initial=initial, decision=decision,
                           runs=Path(cfg.output.runs_root), root=Path(cfg.output.runs_root) / cfg.run_id)


def publish(scenario, *, epochs=2, status="COMPLETED", bootstrap=True, repo=REPO, model_state=None):
    s = scenario
    states = []
    with store.create_run(s.cfg, s.manifest, repo_root=repo) as writer:
        if status == "CREATED":
            return states
        writer.start(ATTEMPT)
        if bootstrap:
            commit.publish_initial_commit(writer, s.initial, model=s.model, optimizer=s.optimizer)
        decision = s.decision
        start = 0
        for epoch in range(epochs):
            # Literal fixture records and synthetic Adam slots, with no training or forward.
            train_samples, val_samples = s.cfg.data_identity.train.graphs, s.cfg.data_identity.validation.graphs
            sizes = s.cfg.training.loaders
            train = fixture_split("train", train_samples, (train_samples + sizes.train_batch_size - 1)
                                  // sizes.train_batch_size, 1)
            val = fixture_split("validation", val_samples, (val_samples + sizes.validation_batch_size - 1)
                                // sizes.validation_batch_size, epoch + 1)
            if s.cfg.loss_origin.loss_spec.class_weights is not None:
                train = replace(train, loss=replace(train.loss, weighted_objective=train.loss.cross_entropy))
                val = replace(val, loss=replace(val.loss, weighted_objective=val.loss.cross_entropy))
            decision = update_decision(decision, val, s.cfg.training.early_stopping,
                                       epoch=epoch, epoch_limit=s.cfg.training.epoch_limit).state
            step = start + train.accepted_batches
            timing = metrics.SplitRuntime(0, None, (), None)
            record = metrics.build_epoch_metrics(
                engine.EpochResult(epoch, start, step, train.accepted_batches, train, 0, 0, 0), val,
                run_id=s.cfg.run_id, attempt_id=ATTEMPT, runtime=metrics.EpochRuntime(timing, timing, timing))
            payload = deepcopy(s.initial)
            payload.update(checkpoint_id=uuid4().hex, completed_epoch=epoch, next_epoch=epoch + 1,
                           global_step=step, decision=checkpoint.decision_to_primitives(decision))
            payload["model_state"] = {name: torch.full_like(tensor, (epoch + 1) / 8)
                                      for name, tensor in payload["model_state"].items()}
            if model_state is not None:
                payload["model_state"] = model_state(s.initial["model_state"], epoch)
            states.append(payload["model_state"])
            payload["optimizer_state"]["state"] = {
                index: {"step": torch.tensor(float(step)), "exp_avg": torch.zeros_like(parameter),
                        "exp_avg_sq": torch.zeros_like(parameter)}
                for index, parameter in enumerate(s.model.parameters())
            }
            commit.publish_epoch_commit(writer, payload, record, model=s.model, optimizer=s.optimizer)
            start = step
        if status != "RUNNING":
            writer.finish(status)
    return states


def open_run(scenario, **kwargs):
    s = scenario
    options = dict(repo_root=REPO, reference_sha256=s.spec.reference_sha256)
    return open_evaluation(s.runs, s.cfg.run_id, **(options | kwargs))


def inventory(root):
    return {path.relative_to(root).as_posix(): (path.stat().st_size, integrity.sha256(path))
            for path in root.rglob("*") if path.is_file()}


def reference_for(s):
    head = commit.read_committed_head(s.runs, s.cfg.run_id, repo_root=REPO)
    return EvaluationRunReference(integrity.sha256(s.root / "manifest.json"),
                                  integrity.sha256(s.root / "state/HEAD.json"), head.best_checkpoint.sha256)


def check_locks(s):
    with store.lock_run(s.runs, s.cfg.run_id, repo_root=REPO):
        with integrity.writer_lock(s.cache / "_runs/writer.lock"):
            pass


@pytest.mark.parametrize("exit_exception", [None, RuntimeError, KeyboardInterrupt])
def test_best_model_read_only_context(scenario, monkeypatch, exit_exception):
    s = scenario
    best, last = publish(s)
    assert all(not torch.equal(best[key], last[key]) for key in best)
    (s.root / "checkpoints" / ("f" * 32 + ".pt")).write_bytes(b"orphan")
    attempt = s.root / "attempts" / ATTEMPT
    attempt.mkdir()
    (attempt / "console.log").write_bytes(b"synthetic console")
    (s.root / "metrics/epochs.csv").write_bytes(b"preserved export")
    (s.root / "metrics/epochs.jsonl").write_bytes(b"preserved export")
    before_run, before_data = inventory(s.root), inventory(s.spec.root)
    reference = reference_for(s)
    rng = checkpoint.capture_rng_state()
    python, numpy = random.getstate(), np.random.get_state()
    real_load = torch.load
    real_open = Path.open
    real_data = evaluator.open_evaluation_data
    loads, opens, expected_identities = [], [], []

    def safe_load(stream, **kwargs):
        assert isinstance(stream, BytesIO)
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        loads.append(stream.getbuffer().nbytes)
        return real_load(stream, **kwargs)

    def spy_open(path, *args, **kwargs):
        if path.suffix == ".pt":
            assert not path.is_relative_to(s.cache)
            opens.append(path.relative_to(s.root).as_posix())
        return real_open(path, *args, **kwargs)

    def data_context(spec, *, expected_identity):
        expected_identities.append(expected_identity)
        with pytest.raises(store.RunLockBusy):
            with store.lock_run(s.runs, s.cfg.run_id, repo_root=REPO):
                pytest.fail("run was not locked before opening data")
        return real_data(spec, expected_identity=expected_identity)

    def consume():
        with open_run(s, expected_run=reference) as result:
            assert result.data.active
            assert result.run.best_epoch == 0
            assert result.run.head.generation == 2
            assert result.run.best_commit_id != result.run.head_commit_id
            assert result.run.best_checkpoint != result.run.head.last_checkpoint
            assert result.run.best_checkpoint_id != result.run.last_checkpoint_id
            assert result.run.stop_reason == "epoch_limit"
            assert result.run.data_identity == s.cfg.data_identity
            assert result.compatibility.training_source == s.manifest.source
            assert_exact(dict(result.model.state_dict()), best)
            assert all(not module.training for module in result.model.modules())
            assert all(p.grad is None and p.device.type == "cpu" and p.dtype == torch.float32
                       for p in result.model.parameters())
            with pytest.raises(RuntimeError, match="writer lock unavailable"):
                with integrity.writer_lock(s.cache / "_runs/writer.lock"):
                    pytest.fail("cache was not locked")
            result.verify_run()
            if exit_exception:
                raise exit_exception("synthetic context exit")
        assert not result.data.active
        with pytest.raises(RuntimeError, match="closed"):
            result.verify_run()
        print("EVALUATION_MODEL " + json.dumps(dict(
            best=result.run.best_checkpoint.path, best_commit=result.run.best_commit_id,
            best_sha256=result.run.best_checkpoint.sha256, last=result.run.head.last_checkpoint.path,
            last_sha256=result.run.head.last_checkpoint.sha256, exact_state=True, weights_only_loads=len(loads))))

    with monkeypatch.context() as patches:
        patches.setattr(torch, "load", safe_load)
        patches.setattr(Path, "open", spy_open)
        patches.setattr(evaluator, "open_evaluation_data", data_context)
        if exit_exception:
            with pytest.raises(exit_exception, match="synthetic context exit"):
                consume()
        else:
            consume()
    assert len(loads) == 4  # bootstrap, two epochs, and verified best reload
    assert opens and all(path.startswith("checkpoints/") for path in opens)
    assert expected_identities == [s.cfg.data_identity]
    assert_exact(checkpoint.capture_rng_state(), rng)
    assert random.getstate() == python
    np.testing.assert_equal(np.random.get_state(), numpy)
    assert inventory(s.root) == before_run
    assert inventory(s.spec.root) == before_data
    check_locks(s)
    print("EVALUATION_PRESERVATION " + json.dumps(dict(
        exit=exit_exception.__name__ if exit_exception else "normal", run_files=len(before_run),
        data_files=len(before_data), graph_opens=0, graph_deserializations=0, forwards=0,
        both_locks_reacquired=True, rng_preserved=True)))


@pytest.mark.parametrize(("state", "epochs", "bootstrap", "message"), [
    ("CREATED", 0, False, "CREATED"), ("RUNNING", 0, True, "STALE_RUNNING"),
    ("INTERRUPTED", 1, True, "INTERRUPTED"), ("FAILED", 2, True, "FAILED"),
    ("COMPLETED", 0, False, "HEAD"), ("COMPLETED", 0, True, "accepted epoch"),
    ("COMPLETED", 1, True, "terminal scientific chain"),
])
def test_run_policy(scenario, state, epochs, bootstrap, message):
    publish(scenario, epochs=epochs, status=state, bootstrap=bootstrap)
    before = inventory(scenario.root)
    with pytest.raises(ValueError, match=message):
        with open_run(scenario):
            pytest.fail()
    assert inventory(scenario.root) == before
    check_locks(scenario)


@pytest.mark.parametrize("fault", ["head", "ancestry", "missing_best", "best_hash", "best_reference",
                                   "status_attempt", "orphan_link", "lock_alias"])
def test_corrupt_run_rejected(scenario, monkeypatch, fault):
    s = scenario
    publish(s)
    root = s.root
    head = commit.read_committed_head(s.runs, s.cfg.run_id, repo_root=REPO)
    if fault == "head":
        (root / "state/HEAD.json").write_bytes(b"[]")
    elif fault == "ancestry":
        (root / head.commit.path).write_bytes(b"{}")
    elif fault == "missing_best":
        (root / head.best_checkpoint.path).unlink()
    elif fault == "best_hash":
        path = root / head.best_checkpoint.path
        raw = path.read_bytes()
        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("corrupt best reached deserialization"))
    elif fault == "best_reference":
        changed = replace(head, best_checkpoint=head.last_checkpoint)
        (root / "state/HEAD.json").write_bytes(config._encode(changed, commit.CommittedHead, commit._check_head))
    elif fault == "status_attempt":
        status = store.read_status(s.runs, s.cfg.run_id, repo_root=REPO)
        (root / "state/status.json").write_bytes(store._status_bytes(replace(status, attempt_id="unrelated")))
    elif fault == "orphan_link":
        os.link(root / head.best_checkpoint.path, root / "checkpoints" / ("f" * 32 + ".pt"))
    else:
        os.link(root / "state/writer.lock", root / "alias.lock")
    with pytest.raises((ValueError, FileNotFoundError)):
        with open_run(s):
            pytest.fail()


@pytest.mark.parametrize("field", ["manifest_sha256", "head_sha256", "best_checkpoint_sha256"])
def test_external_run_reference(scenario, field, monkeypatch):
    publish(scenario)
    bad = replace(reference_for(scenario), **{field: "0" * 64})
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("wrong reference reached deserialization"))
    with pytest.raises(ValueError, match=f"Independent run reference mismatch: {field}"):
        with open_run(scenario, expected_run=bad):
            pytest.fail()
    check_locks(scenario)


def test_locks_and_bad_identity_cleanup(scenario, monkeypatch):
    s = scenario
    publish(s)
    with store.lock_run(s.runs, s.cfg.run_id, repo_root=REPO):
        with pytest.raises(store.RunLockBusy):
            with open_run(s):
                pytest.fail()
    with integrity.writer_lock(s.cache / "_runs/writer.lock"):
        with pytest.raises(RuntimeError, match="reader lock unavailable"):
            with open_run(s):
                pytest.fail()
        with store.lock_run(s.runs, s.cfg.run_id, repo_root=REPO):
            pass
    with pytest.raises(ValueError, match="Independent data reference"):
        with open_run(s, reference_sha256="0" * 64):
            pytest.fail()
    actual_open = evaluator.open_evaluation_data

    def misbound(spec, *, expected_identity):
        assert expected_identity == s.cfg.data_identity
        return actual_open(spec, expected_identity=replace(expected_identity, reference_id="other"))

    monkeypatch.setattr(evaluator, "open_evaluation_data", misbound)
    with pytest.raises(ValueError, match="identity mismatch: reference_id"):
        with open_run(s):
            pytest.fail()
    check_locks(s)


@pytest.mark.parametrize("field", ["schema_version", "model"])
def test_unsupported_definition_before_checkpoints(scenario, field, monkeypatch):
    s = scenario
    publish(s)
    path = s.root / "config.json"
    raw = json.loads(path.read_bytes())
    if field == "model":
        raw["model"]["architecture"] = "Other"
    else:
        raw["schema_version"] = 2
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unsupported definition reached checkpoints"))
    with pytest.raises(ValueError, match="Unsupported"):
        with open_run(s):
            pytest.fail()


def test_runtime_profile_and_closed_source_inventory(scenario, monkeypatch):
    s = scenario
    publish(s)
    environment = s.cfg.environment
    approved = environment.packages
    different_threads = replace(environment, numeric=replace(environment.numeric, intraop_threads=4, interop_threads=2))
    compatibility._check_runtime_compatibility(different_threads, environment, approved)
    for training, current, expected in (
        (replace(environment, cpu_model="other"), environment, "training runtime"),
        (environment, replace(environment, numeric=replace(environment.numeric, interop_threads=2)), "numeric profile"),
        (replace(environment, numeric=replace(environment.numeric, deterministic_algorithms=False)),
         environment, "training numeric"),
        (environment, replace(environment, packages=environment.packages[1:]), "CPU baseline"),
    ):
        with pytest.raises(ValueError, match=expected):
            compatibility._check_runtime_compatibility(training, current, approved)
    incomplete = replace(s.manifest.source, files=tuple(record for record in s.manifest.source.files
                                                         if record.path != "source/GraphDataset.py"))
    monkeypatch.setattr(compatibility, "collect_source_provenance", lambda _: incomplete)
    with pytest.raises(ValueError, match="source/GraphDataset.py"):
        with open_run(s):
            pytest.fail()
    check_locks(s)


def test_real_checkout_compatibility(scenario, training_checkout, tmp_path):
    s = scenario
    training_root, training = training_checkout
    # An isolated Git clone executes its own tracked evaluator modules.
    clone = tmp_path / "evaluator-checkout"
    git(tmp_path, "clone", "--quiet", "--no-hardlinks", "--config", "core.autocrlf=false",
        str(training_root), str(clone))
    publish(s, repo=clone)
    head = s.manifest.source.git_head
    git_head = git(clone, "rev-parse", "HEAD")
    assert head == git_head == training.git_head
    script = r"""
import json
from pathlib import Path
import sys
import torch
from source.EvaluationCompatibility import check_evaluation_compatibility
from source.EvaluationModel import open_evaluation
from source.GalaxyGNN import GalaxyGNN
from source.TrainingConfig import check_resume_compatibility
from source.TrainingRunStore import read_run

torch.set_num_interop_threads(1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_float32_matmul_precision("highest")
torch.backends.mkldnn.enabled = True
torch.backends.mkldnn.deterministic = True

def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected forward")

GalaxyGNN.forward = forbidden
root = Path.cwd()
runs, run_id, reference, outcome = Path(sys.argv[1]), *sys.argv[2:]
definition = read_run(runs, run_id, repo_root=root)
if outcome.startswith("source/"):
    try:
        check_evaluation_compatibility(definition.manifest, repo_root=root)
    except ValueError as error:
        assert outcome in str(error), error
        print("CHECKOUT_REJECTED " + str(error))
    else:
        raise AssertionError("Changed source accepted")
else:
    from dataclasses import replace
    with open_evaluation(runs, run_id, repo_root=root, reference_sha256=reference) as ctx:
        saved = ctx.compatibility.training_source
        current = ctx.compatibility.evaluator_source
        assert saved.git_head != current.git_head
        try:
            check_resume_compatibility(definition.config, definition.manifest, definition.config,
                                       replace(definition.manifest, source=current))
        except ValueError as error:
            assert "source.git_head" in str(error), error
        else:
            raise AssertionError("Resume must reject Git HEAD drift")
        print("CHECKOUT_COMPATIBLE " + json.dumps(dict(fixture=outcome, saved=saved.git_head,
                                                        evaluator=current.git_head, best=ctx.run.best_epoch)))
"""

    def run(outcome):
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, "-B", "-c", script, str(s.runs), s.cfg.run_id,
                                 s.spec.reference_sha256, outcome], cwd=clone,
                                env=environment, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        print(result.stdout.strip())

    for path, label in (("README.md", "docs-only"), ("source/EvaluationData.py", "evaluator-only"),
                        ("source/GalaxyGNN.py", "source/GalaxyGNN.py"),
                        ("source/GraphDataset.py", "source/GraphDataset.py")):
        file = clone / path
        with file.open("ab") as stream:
            stream.write(b"\n# compatibility fixture\n")
        git(clone, "add", "--", path)
        git_commit(clone, label)
        run(label)
        if label == "source/GalaxyGNN.py":
            # Make the next probe isolate the transitive dependency mismatch.
            shutil.copyfile(training_root / path, file)
            git(clone, "add", "--", path)
            git_commit(clone, "Restore model source bytes")
