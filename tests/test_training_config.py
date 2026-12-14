import hashlib
import json
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from source import TrainingConfig as config
from source.TrainingData import open_training_data
from source.TrainingEngine import AdamConfig
from source.TrainingLoaders import TrainingLoaderConfig
from source.TrainingRun import MonitorConfig, TensorBoardMode
from test_training_engine_observer import assert_rng, rng_snapshot
from test_training_monitoring_integration import monitoring_inputs
from test_validate_graph_cache import reference


def make_config(root, spec=None, *, policy="unweighted"):
    data = config.DataConfig(
        str(root if spec is None else spec.root),
        str(root / "synthetic.json" if spec is None else spec.references),
        str(root / "cache/graphs_v2_quality_v1" if spec is None else spec.root / spec.cache_dir),
        str(root / "cache/splits/quality_v1" if spec is None else spec.root / spec.quality_dir),
        False,
    )
    return config.RunConfig(
        1, "synthetic-run", config.OutputConfig(str(root / "outputs")),
        config.ModelConfig("GalaxyGNN", 3, 4, 64, 10, "cpu", "float32", 6954), data,
        config.TrainingConfig(TrainingLoaderConfig(2, 2, 42, 90, 1, 1),
                              AdamConfig(0.01, 1e-8, 0.02, (0.9, 0.999)), policy, 0.1, 3,
                              config.EarlyStoppingConfig(True, 2, "0.025"), None),
        config.ReproducibilityConfig(71, 72, 73, 74, config.collect_runtime_provenance().numeric),
        MonitorConfig(TensorBoardMode.DISABLED, 10, 30, 25, 5.0, 5.0, False),
    )


@pytest.fixture
def input_config(tmp_path):
    return make_config(tmp_path)


@pytest.fixture
def clean_git(tmp_path):
    root = tmp_path / "source-repo"
    root.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE, text=True).strip()

    git("init")
    (root / "source").mkdir()
    (root / "source/model.py").write_text("value = 1\n")
    (root / "requirements.txt").write_text("sample==1\n")
    (root / ".gitignore").write_text("ignore.tmp\n")
    git("add", "--", "source/model.py", "requirements.txt", ".gitignore")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-m", "Synthetic source")
    return root, git


@pytest.fixture
def resolved(monitoring_inputs, tmp_path):
    spec, _ = monitoring_inputs
    proposal = make_config(tmp_path, spec)
    with open_training_data(spec) as context:
        return config.resolve_run_config(proposal, context, reference_sha256=spec.reference_sha256)


@pytest.mark.skipif(not Path("C:/GalaxyClass").is_absolute(), reason="Native absolute Windows paths")
def test_public_training_example(tmp_path):
    from scripts.validate_graph_cache import PUBLIC_CACHE

    path = Path(__file__).resolve().parents[1] / "configs/training.public.example.json"
    example = config.load_run_config(path)
    assert config.decode_run_config(config.encode_run_config(example)) == example
    local = tmp_path / "training.json"
    local.write_bytes(path.read_bytes().replace(b"C:/GalaxyClass", tmp_path.as_posix().encode()))
    proposal = config.load_run_config(local)
    spec = config.make_training_data_spec(proposal, reference_sha256="a" * 64)
    assert spec.root == tmp_path and spec.cache_dir == tmp_path / PUBLIC_CACHE
    assert spec.quality_dir == tmp_path / "cache/splits/quality_v1"
    assert spec.references == tmp_path / "cache/reference-candidate.json" and spec.full_batch_hash
    assert Path(proposal.output.runs_root) == tmp_path / "runs"
    assert proposal.training.loss_policy == "balanced"
    assert proposal.training.early_stopping.exact_min_delta == Fraction(1, 1000)
    assert proposal.reproducibility.numeric.deterministic_algorithms


def test_input_explicit_fields_and_canonical_roundtrip(tmp_path, input_config):
    encoded = config.encode_run_config(input_config)
    assert encoded == config.encode_run_config(config.decode_run_config(encoded))
    assert encoded == json.dumps(json.loads(encoded), sort_keys=True, separators=(",", ":")).encode()
    assert not encoded.endswith(b"\n")
    assert input_config.training.early_stopping.exact_min_delta == Fraction(1, 40)
    path = tmp_path / "config.json"
    path.write_bytes(encoded)
    assert config.load_run_config(path) == input_config
    disabled = replace(input_config.training, early_stopping=config.EarlyStoppingConfig(False, None, None))
    assert config.decode_run_config(config.encode_run_config(replace(input_config, training=disabled))).training == disabled


@pytest.mark.parametrize("change", [
    lambda payload: b"\xff" + payload,
    lambda payload: b"\xef\xbb\xbf" + payload,
    lambda payload: payload + b"{}",
    lambda payload: payload.replace(b'"schema_version":1', b'"schema_version":1,"schema_version":1'),
    lambda payload: payload.replace(b'"lr":0.01', b'"lr":0.01,"lr":0.01'),
    lambda payload: payload.replace(b'"lr":0.01', b'"lr":NaN'),
    lambda payload: payload.replace(b'"lr":0.01', b'"lr":Infinity'),
    lambda payload: payload.replace(b'"lr":0.01', b'"lr":-Infinity'),
    lambda payload: payload.replace(b'"lr":0.01', b'"lr":1e999'),
])
def test_bad_json_rejected(input_config, change):
    with pytest.raises(ValueError):
        config.decode_run_config(change(config.encode_run_config(input_config)))


@pytest.mark.parametrize(("path", "value"), [
    (("schema_version",), 2), (("schema_version",), 1.0), (("schema_version",), True),
    (("run_id",), "CON"), (("run_id",), "LPT2"), (("run_id",), "CON.txt"),
    (("run_id",), "abc/def"), (("run_id",), "abc\\def"), (("run_id",), ".."),
    (("run_id",), "x "), (("run_id",), "x" * 65), (("run_id",), "COM\u00b9"),
    (("output", "runs_root"), "relative"), (("output", "runs_root"), r"\\server\share\run"),
    (("output", "runs_root"), r"\\?\C:\run"), (("output", "runs_root"), r"C:\tmp\a:stream"),
    (("output", "runs_root"), r"C:\tmp\..\run"), (("output", "runs_root"), r"C:\tmp\NUL.txt"),
    (("data", "full_batch_hash"), 1), (("data", "references"), r"C:\tmp\end. "),
    (("model", "architecture"), "AnotherGNN"), (("model", "node_features"), 4),
    (("model", "trainable_parameters"), 6955), (("model", "device"), "cuda"),
    (("model", "dtype"), "float64"),
    (("training", "loader"), {}), (("training", "epoch_limit"), 0), (("training", "epoch_limit"), True),
    (("training", "scheduler"), "none"), (("training", "scheduler"), {}),
    (("training", "loss_policy"), "custom"), (("training", "max_grad_norm"), 0),
    (("training", "loaders", "train_batch_size"), 0),
    (("training", "loaders", "generator_seed"), 2**64 - 1),
    (("training", "loaders", "sampler_seed"), 2**64 - 1),
    (("training", "adam", "lr"), True), (("training", "adam", "lr"), -1),
    (("training", "adam", "weight_decay"), -0.5), (("training", "adam", "betas"), [0.9, 0.1, 0.2]),
    (("training", "early_stopping", "enabled"), False),
    (("training", "early_stopping", "patience"), 0), (("training", "early_stopping", "patience"), None),
    (("training", "early_stopping", "min_delta"), "0.0250"), (("training", "early_stopping", "min_delta"), "1e-2"),
    (("training", "early_stopping", "min_delta"), "-0.1"), (("training", "early_stopping", "min_delta"), 0.1),
    (("training", "early_stopping", "min_delta"), "NaN"),
    (("reproducibility", "model_seed"), -1), (("reproducibility", "python_seed"), 2**64),
    (("reproducibility", "numpy_seed"), 2**32), (("reproducibility", "torch_seed"), True),
    (("reproducibility", "numeric", "intraop_threads"), 0),
    (("reproducibility", "numeric", "interop_threads"), 1.5),
    (("reproducibility", "numeric", "float32_matmul_precision"), "unknown"),
    (("monitoring", "batch_every"), False), (("monitoring", "mode"), "unknown"),
])
def test_strict_schema_fields(input_config, path, value):
    data = json.loads(config.encode_run_config(input_config))
    section = data
    for part in path[:-1]:
        section = section[part]
    section[path[-1]] = value
    with pytest.raises((ValueError, TypeError)):
        config.decode_run_config(json.dumps(data).encode())


@pytest.mark.parametrize("path", [("training", "adam", "eps"), ("monitoring", "console_progress"),
                                  ("training", "loaders", "sampler_seed"), ("model",)])
def test_missing_fields_have_no_implicit_defaults(input_config, path):
    raw = json.loads(config.encode_run_config(input_config))
    section = raw
    for part in path[:-1]:
        section = section[part]
    section.pop(path[-1])
    with pytest.raises(ValueError, match="missing"):
        config.decode_run_config(json.dumps(raw).encode())


def test_seed_epoch_boundary(input_config):
    training = replace(input_config.training, loaders=replace(input_config.training.loaders, sampler_seed=2**64 - 1),
                       epoch_limit=1)
    proposal = replace(input_config, training=training)
    assert config.decode_run_config(config.encode_run_config(proposal)) == proposal
    with pytest.raises(ValueError, match="epoch_limit"):
        config.encode_run_config(replace(proposal, training=replace(training, epoch_limit=2)))


def test_output_cannot_overlap_inputs(input_config):
    with pytest.raises(ValueError, match="protected"):
        config.encode_run_config(replace(input_config, output=config.OutputConfig(input_config.data.cache_dir)))


def test_balanced_loss_exact_float32_and_support_digest():
    counts = tuple(range(1, 11))
    origin = config._train_origin("balanced", counts)
    expected = tuple(np.float32(float(Fraction(55, 10 * count))).item() for count in counts)
    assert origin.loss_spec.class_weights == expected
    assert len(set(expected)) == 10 and expected[2] != 55 / 30
    assert origin.train_support == counts and origin.policy == "balanced"
    assert origin.train_support_sha256 == hashlib.sha256(
        b"".join(count.to_bytes(8, "little") for count in counts)).hexdigest()
    with pytest.raises(ValueError, match="every class"):
        config._train_origin("balanced", (0,) + counts[1:])
    assert config._train_origin("unweighted", (0,) + counts[1:]).loss_spec.class_weights is None


def test_balanced_resolver_consumes_only_train_labels(resolved, monkeypatch):
    """Use a controlled verified-data boundary with all ten synthetic classes."""
    data = resolved.data_identity
    data = replace(data, canonical_graphs=61, train=replace(data.train, graphs=55, batches=28))
    monkeypatch.setattr(config, "_verified_data", lambda *_: data)
    options = {name: getattr(resolved, name) for name in (
        "schema_version", "run_id", "output", "model", "data", "training", "reproducibility", "monitoring",
    )}
    options["training"] = replace(resolved.training, loss_policy="balanced")
    proposal = config.RunConfig(**options)
    labels = {"train": np.repeat(np.arange(10), np.arange(1, 11)),
              "validation": np.array([3, 5]), "test": np.array([6, 8])}
    accesses = []

    def split_data(split):
        accesses.append(split)
        return SimpleNamespace(labels=labels[split])

    context = SimpleNamespace(split_data=split_data)
    first = config.resolve_run_config(proposal, context, reference_sha256=data.reference_sha256)
    labels["validation"].fill(0)
    labels["test"].fill(9)
    second = config.resolve_run_config(proposal, context, reference_sha256=data.reference_sha256)
    assert accesses == ["train", "train"]
    assert first.loss_origin == second.loss_origin == config._train_origin("balanced", tuple(range(1, 11)))
    assert config.resolved_config_sha256(first) == config.resolved_config_sha256(second)
    wrong_weights = replace(first.loss_origin, loss_spec=config.LossSpec((1.0,) * 10))
    with pytest.raises(ValueError, match="weights"):
        config.encode_resolved_run_config(replace(first, loss_origin=wrong_weights))


def test_authenticated_context_and_external_digest(monitoring_inputs, tmp_path, monkeypatch):
    spec, _ = monitoring_inputs
    proposal = make_config(tmp_path, spec)
    with pytest.raises(ValueError, match="independent"):
        config.make_training_data_spec(proposal, reference_sha256="ABC")
    assert config.make_training_data_spec(proposal, reference_sha256=spec.reference_sha256).references == spec.references
    with open_training_data(spec) as context:
        original = context.split_data
        accesses = []

        def observed(split):
            accesses.append(split)
            assert split == "train"
            return original(split)

        def forbid(*args, **kwargs):
            pytest.fail("unexpected graph deserialization")

        with monkeypatch.context() as patch:
            patch.setattr(context, "split_data", observed)
            patch.setattr(torch, "load", forbid)
            with pytest.raises(ValueError, match="SHA-256"):
                config.resolve_run_config(proposal, context, reference_sha256="0" * 64)
            assert not accesses
            before = rng_snapshot()
            result = config.resolve_run_config(proposal, context, reference_sha256=spec.reference_sha256)
            assert_rng(before)
            with pytest.raises(ValueError, match="every class"):
                config.resolve_run_config(replace(proposal, training=replace(proposal.training, loss_policy="balanced")),
                                          context, reference_sha256=spec.reference_sha256)
            assert accesses == ["train", "train"]
        assert result.data_identity.reference_sha256 == spec.reference_sha256
        assert result.data_identity.quality_manifest_sha256 == context.summary["quality_manifest_sha256"]
        assert result.data_identity.cache_ledger_sha256 == context.summary["ledger_sha256"]
        assert context.summary["splits"]["test"]["fingerprint"] == result.data_identity.test.fingerprint
        assert result.loss_origin.train_support == (3, 2) + (0,) * 8
        assert result.loss_origin.train_support_sha256 == hashlib.sha256(struct.pack("<10Q", 3, 2, *([0] * 8))).hexdigest()
        assert result.loss_origin.loss_spec.class_weights is None
        assert result.data_identity.hdf5_size_bytes > 0
        assert all(len(getattr(result.data_identity, name)) == 64 for name in (
            "canonical_split_sha256", "canonical_preprocessing_sha256", "quality_split_sha256",
            "quality_preprocessing_sha256",
        ))
    with pytest.raises(ValueError, match="active"):
        config.resolve_run_config(proposal, context, reference_sha256=spec.reference_sha256)
    assert not Path(proposal.output.runs_root).exists()


def test_resolved_manifest_canonical_and_deeply_immutable(resolved, clean_git):
    root, git = clean_git
    before = rng_snapshot()
    manifest = config.build_run_manifest(resolved, repo_root=root)
    assert_rng(before)
    assert manifest.source.git_head == git("rev-parse", "HEAD")
    assert {item.path for item in manifest.source.files} == {"source/model.py", "requirements.txt"}
    assert manifest.environment == resolved.environment
    assert manifest.data_identity == resolved.data_identity
    payload = config.encode_resolved_run_config(resolved)
    assert manifest.resolved_config_sha256 == config.resolved_config_sha256(resolved) == hashlib.sha256(payload).hexdigest()
    assert config.encode_resolved_run_config(config.decode_resolved_run_config(payload)) == payload
    wire = config.encode_run_manifest(manifest)
    assert config.encode_run_manifest(config.decode_run_manifest(wire)) == wire
    assert config.decode_run_manifest(wire) == manifest
    config.check_resume_compatibility(resolved, manifest, resolved, manifest)
    for obj, field in ((resolved.data_identity.train, "graphs"), (resolved.environment.packages[0], "version"),
                       (manifest.source.files[0], "path"), (resolved.loss_origin, "train_support")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, field, None)
    with pytest.raises(TypeError):
        resolved.loss_origin.train_support[0] = 9


@pytest.mark.parametrize("where", ["tracked", "untracked", "staged", "hidden_index"])
def test_real_dirty_git_refused(clean_git, where):
    root, git = clean_git
    if where == "untracked":
        (root / "untracked.txt").touch()
    elif where == "hidden_index":
        git("update-index", "--assume-unchanged", "source/model.py")
    else:
        (root / "source/model.py").write_text("value = 2\n")
        if where == "staged":
            git("add", "--", "source/model.py")
    with pytest.raises(ValueError, match="Dirty|index flag"):
        config.collect_source_provenance(root)


def test_ignored_outputs_outside_source_inventory(clean_git):
    root, _ = clean_git
    first = config.collect_source_provenance(root)
    (root / "ignore.tmp").touch()
    assert config.collect_source_provenance(root) == first


@pytest.mark.parametrize(("drift", "path"), [
    ("epoch_limit", "config.training.epoch_limit"),
    ("learning_rate", "config.training.adam.lr"),
    ("seed", "config.reproducibility.python_seed"),
    ("loss_origin", "config.loss_origin.train_support"),
    ("os", "config.environment.os_build"),
    ("threads", "config.environment.numeric.intraop_threads"),
    ("data", "config.data_identity.cache_ledger_sha256"),
    ("git", "source.git_head"),
    ("file", "source.files[0].sha256"),
])
def test_resume_reports_concrete_drift(resolved, clean_git, drift, path):
    root, _ = clean_git
    before = config.build_run_manifest(resolved, repo_root=root)
    current, source = resolved, before.source
    if drift == "epoch_limit":
        current = replace(current, training=replace(current.training, epoch_limit=4))
    if drift == "learning_rate":
        current = replace(current, training=replace(current.training, adam=replace(current.training.adam, lr=0.1)))
    if drift == "seed":
        current = replace(current, reproducibility=replace(current.reproducibility, python_seed=12))
    if drift == "loss_origin":
        current = replace(current, loss_origin=config._train_origin("unweighted", (2, 3) + (0,) * 8))
    if drift == "os":
        current = replace(current, environment=replace(current.environment, os_build="modified"))
    if drift == "threads":
        numeric = replace(current.environment.numeric, intraop_threads=current.environment.numeric.intraop_threads + 1)
        current = replace(current, environment=replace(current.environment, numeric=numeric),
                          reproducibility=replace(current.reproducibility, numeric=numeric))
    if drift == "data":
        current = replace(current, data_identity=replace(current.data_identity, cache_ledger_sha256="a" * 64))
    if drift == "git":
        source = replace(source, git_head="a" * 40)
    if drift == "file":
        source = replace(source, files=(replace(source.files[0], sha256="a" * 64), *source.files[1:]))
    fresh = replace(before, source=source, resolved_config_sha256=config.resolved_config_sha256(current),
                    data_identity=current.data_identity, environment=current.environment)
    with pytest.raises(ValueError) as caught:
        config.check_resume_compatibility(resolved, before, current, fresh)
    assert path in str(caught.value)


def test_manifest_binding_and_overrides(resolved, clean_git):
    root, _ = clean_git
    manifest = config.build_run_manifest(resolved, repo_root=root)
    digest = config.resolved_config_sha256(resolved)
    options = dict(mode="required", max_queue=3, flush_secs=6, batch_every=4,
                   progress_seconds=0.5, memory_seconds=2.0, console_progress=True)
    actual = config.resolve_attempt_monitoring(resolved, attempt_id="attempt-42", overrides=options)
    assert actual == MonitorConfig(TensorBoardMode.REQUIRED, 3, 6, 4, 0.5, 2.0, True)
    assert config.resolved_config_sha256(resolved) == digest
    assert config.resolve_attempt_monitoring(resolved, attempt_id="same") is resolved.monitoring
    for overrides in ({"epoch_limit": 8}, {"mode": False}, {"max_queue": True}, {"attempt_id": "other"}):
        with pytest.raises(ValueError):
            config.resolve_attempt_monitoring(resolved, attempt_id="attempt-1", overrides=overrides)
    with pytest.raises(ValueError):
        config.resolve_attempt_monitoring(resolved, attempt_id="NUL")
    with pytest.raises(ValueError, match="does not bind"):
        config.check_resume_compatibility(resolved, replace(manifest, resolved_config_sha256="a" * 64),
                                          resolved, manifest)
    with pytest.raises(ValueError, match="environment.os_build"):
        config.build_run_manifest(replace(resolved, environment=replace(resolved.environment, os_build="modified")),
                                  repo_root=root)
