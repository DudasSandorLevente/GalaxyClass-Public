"""Read-only v1 run configuration, authenticated data identity and provenance.

Canonical documents are UTF-8 JSON with sorted keys, compact separators and no
BOM or final newline, matching TrainingMetrics. Train support hashes cover ten
unsigned little-endian 64-bit counts in class order, without a header.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from fractions import Fraction
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import struct
import subprocess
from types import UnionType
from typing import get_args, get_origin

import numpy as np
import torch

from scripts.graph_cache_integrity import entry_type, invalid_constant, read_snapshot, unique_keys
from scripts.validate_graph_cache import load_references, plain_path
from scripts import project_paths
from source.TrainingData import TrainingDataContext, TrainingDataSpec
from source.TrainingEngine import AdamConfig, LossSpec, _check_max_grad_norm
from source.TrainingLoaders import TrainingLoaderConfig, _MAX_SEED
from source.TrainingMetrics import _convert, _identifier, _record_fields
from source.TrainingRun import MonitorConfig, TensorBoardMode


@dataclass(frozen=True)
class OutputConfig:
    runs_root: str


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    node_features: int
    metadata_features: int
    hidden_channels: int
    num_classes: int
    device: str
    dtype: str
    trainable_parameters: int


@dataclass(frozen=True)
class DataConfig:
    root: str
    references: str
    cache_dir: str
    quality_dir: str
    full_batch_hash: bool


@dataclass(frozen=True)
class EarlyStoppingConfig:
    enabled: bool
    patience: int | None
    min_delta: str | None

    @property
    def exact_min_delta(self) -> Fraction | None:
        return None if self.min_delta is None else Fraction(self.min_delta)


@dataclass(frozen=True)
class TrainingConfig:
    loaders: TrainingLoaderConfig
    adam: AdamConfig
    loss_policy: str
    max_grad_norm: float | None
    epoch_limit: int
    early_stopping: EarlyStoppingConfig
    scheduler: None


@dataclass(frozen=True)
class NumericOptions:
    intraop_threads: int
    interop_threads: int
    deterministic_algorithms: bool
    deterministic_warn_only: bool
    float32_matmul_precision: str
    mkldnn_enabled: bool
    mkldnn_deterministic: bool


@dataclass(frozen=True)
class ReproducibilityConfig:
    model_seed: int
    python_seed: int
    numpy_seed: int
    torch_seed: int
    numeric: NumericOptions


@dataclass(frozen=True)
class RunConfig:
    schema_version: int
    run_id: str
    output: OutputConfig
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    reproducibility: ReproducibilityConfig
    monitoring: MonitorConfig


@dataclass(frozen=True)
class SplitIdentity:
    graphs: int
    batches: int
    fingerprint: str


@dataclass(frozen=True)
class DataIdentity:
    locations: DataConfig
    reference_id: str
    reference_sha256: str
    preflight_mode: str
    hdf5_sha256: str
    hdf5_size_bytes: int
    canonical_graphs: int
    canonical_split_sha256: str
    canonical_preprocessing_sha256: str
    quality_split_sha256: str
    quality_preprocessing_sha256: str
    quality_manifest_sha256: str
    cache_manifest_sha256: str
    cache_ledger_sha256: str
    cache_batch_size: int
    train: SplitIdentity
    validation: SplitIdentity
    test: SplitIdentity


@dataclass(frozen=True)
class TrainLossOrigin:
    policy: str
    train_support: tuple[int, ...]
    train_support_sha256: str
    loss_spec: LossSpec


@dataclass(frozen=True)
class PackageVersion:
    name: str
    version: str


@dataclass(frozen=True)
class RuntimeProvenance:
    python_implementation: str
    python_version: str
    python_build: str
    packages: tuple[PackageVersion, ...]
    torch_version: str
    torch_build: str
    torch_cpu: bool
    os: str
    os_build: str
    cpu_architecture: str
    cpu_model: str
    default_dtype: str
    numeric: NumericOptions


@dataclass(frozen=True)
class ResolvedRunConfig(RunConfig):
    data_identity: DataIdentity
    loss_origin: TrainLossOrigin
    environment: RuntimeProvenance


@dataclass(frozen=True)
class SourceFile:
    path: str
    sha256: str


@dataclass(frozen=True)
class SourceProvenance:
    git_head: str
    clean: bool
    files: tuple[SourceFile, ...]


@dataclass(frozen=True)
class RunManifest:
    schema_version: int
    run_id: str
    resolved_config_sha256: str
    source: SourceProvenance
    environment: RuntimeProvenance
    data_identity: DataIdentity


def _wire(value, expected, path, *, decode):
    """Reuse the metric scalar and field rules, extending them for enums and null."""
    origin = get_origin(expected)
    if origin is UnionType:
        if value is None:
            return None
        return _wire(value, get_args(expected)[0], path, decode=decode)
    if expected is type(None):
        if value is not None:
            raise ValueError(f"{path}: expected null")
        return None
    if expected is TensorBoardMode:
        if decode and type(value) is str:
            return TensorBoardMode(value)
        if not decode and type(value) is TensorBoardMode:
            return value.value
        raise ValueError(f"{path}: invalid TensorBoard mode")
    if expected in (str, bool, int, float):
        if expected is str and type(value) is str:
            value.encode("utf-8")
        return _convert(value, expected, path, decode=decode)
    if origin is tuple:
        if type(value) is not (list if decode else tuple):
            raise ValueError(f"{path}: expected an immutable tuple or JSON array")
        args = get_args(expected)
        if args[-1] is not Ellipsis and len(value) != len(args):
            raise ValueError(f"{path}: invalid tuple length")
        items = [_wire(item, args[0] if args[-1] is Ellipsis else args[i], f"{path}[{i}]", decode=decode)
                 for i, item in enumerate(value)]
        return tuple(items) if decode else items
    schema = _record_fields(expected)
    if decode:
        if type(value) is not dict or value.keys() != schema.keys():
            actual = set(value) if type(value) is dict else set()
            raise ValueError(f"{path}: missing {sorted(schema.keys() - actual)}, unknown {sorted(actual - schema.keys())}")
        return expected(**{key: _wire(value[key], hint, f"{path}.{key}", decode=True)
                           for key, hint in schema.items()})
    if type(value) is not expected:
        raise ValueError(f"{path}: expected {expected.__name__}")
    return {key: _wire(getattr(value, key), hint, f"{path}.{key}", decode=False)
            for key, hint in schema.items()}


def _encode(value, expected, validate):
    data = _wire(value, expected, expected.__name__, decode=False)
    validate(_wire(data, expected, expected.__name__, decode=True))
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _decode(payload, expected, validate):
    if type(payload) is not bytes:
        raise TypeError("Expected UTF-8 JSON bytes")
    data = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    result = _wire(data, expected, expected.__name__, decode=True)
    validate(result)
    return result


def _digest(value, label):
    if type(value) is not str or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValueError(f"Invalid {label} SHA-256")


def _path(value):
    """Require a native absolute path with ordinary Windows-safe components."""
    path = Path(value)
    check = PureWindowsPath(value.replace("/", "\\"))
    relative_parts = check.parts[1:] if check.anchor else check.parts
    if (not path.is_absolute() or value.startswith(("//", "\\\\")) or not relative_parts
            or any(part in (".", "..") or part.endswith((".", " "))
                   or re.search(r'[<>:"|?*\x00-\x1f]', part)
                   or re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3]",
                                   part.split(".")[0].rstrip(), re.IGNORECASE)
                   for part in relative_parts)):
        raise ValueError(f"Unsafe absolute path: {value!r}")
    # Repeated separators and dot components would create multiple spellings.
    raw_parts = re.split(r"[/\\]", value)
    if "." in raw_parts or "" in raw_parts[1:]:
        raise ValueError(f"Noncanonical path: {value!r}")
    return path


def _data_paths(config):
    root, refs, cache, quality = map(_path, (config.root, config.references, config.cache_dir, config.quality_dir))
    if any(path == root or not path.is_relative_to(root) for path in (cache, quality)):
        raise ValueError("Cache and quality directories must be beneath data.root")
    if cache.is_relative_to(quality) or quality.is_relative_to(cache):
        raise ValueError("Cache and quality paths overlap")
    return root, refs, cache, quality


def _check_numeric(numeric):
    if not all(1 <= count <= 2**31 - 1 for count in (numeric.intraop_threads, numeric.interop_threads)):
        raise ValueError("Torch thread counts must be positive signed 32-bit integers")
    if numeric.deterministic_warn_only and not numeric.deterministic_algorithms:
        raise ValueError("deterministic_warn_only requires deterministic_algorithms")
    if numeric.float32_matmul_precision not in ("highest", "high", "medium"):
        raise ValueError("Invalid float32 matmul precision")
    if numeric.mkldnn_deterministic and not numeric.mkldnn_enabled:
        raise ValueError("mkldnn_deterministic requires mkldnn_enabled")


def _check_run(config):
    if config.schema_version != 1:
        raise ValueError("Unsupported run configuration schema version")
    _identifier(config.run_id, "run_id")
    if config.model != ModelConfig("GalaxyGNN", 3, 4, 64, 10, "cpu", "float32", 6954):
        raise ValueError("Unsupported v1 model architecture")
    root, refs, cache, quality = _data_paths(config.data)
    output = _path(config.output.runs_root) / config.run_id
    if output == root or root.is_relative_to(output) or any(
        output.is_relative_to(path) or path.is_relative_to(output)
        for path in (refs, cache, quality, root / project_paths.GALAXY, root / project_paths.CACHE / "splits")
    ):
        raise ValueError("Run output overlaps protected input paths")
    training = config.training
    if training.loss_policy not in ("unweighted", "balanced"):
        raise ValueError("Unsupported v1 loss policy")
    _check_max_grad_norm(training.max_grad_norm)
    if not 1 <= training.epoch_limit <= _MAX_SEED - training.loaders.sampler_seed + 1:
        raise ValueError("epoch_limit and sampler seed exceed the supported epoch range")
    early = training.early_stopping
    if early.enabled:
        if (early.patience is None or early.patience <= 0 or early.min_delta is None
                or re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]*[1-9])?", early.min_delta) is None
                or len(early.min_delta) > 128):
            raise ValueError("Enabled early stopping requires positive patience and canonical decimal min_delta")
    elif early.patience is not None or early.min_delta is not None:
        raise ValueError("Disabled early stopping requires null patience and min_delta")
    repro = config.reproducibility
    for name in ("model_seed", "python_seed", "numpy_seed", "torch_seed"):
        if not 0 <= getattr(repro, name) <= (2**32 - 1 if name == "numpy_seed" else _MAX_SEED):
            raise ValueError(f"{name} outside the supported seed range")
    _check_numeric(repro.numeric)


def encode_run_config(config: RunConfig) -> bytes:
    return _encode(config, RunConfig, _check_run)


def decode_run_config(payload: bytes) -> RunConfig:
    return _decode(payload, RunConfig, _check_run)


def load_run_config(path: Path) -> RunConfig:
    return decode_run_config(read_snapshot(plain_path(Path.cwd(), path, "file"))[0])


def make_training_data_spec(config: RunConfig, *, reference_sha256: str) -> TrainingDataSpec:
    """Bind the input declaration to a caller-supplied independent digest."""
    encode_run_config(config)
    _digest(reference_sha256, "independent reference")
    root, references, cache, quality = _data_paths(config.data)
    return TrainingDataSpec(root, references, reference_sha256, cache, quality, config.data.full_batch_hash)


def _train_origin(policy, counts):
    if (len(counts) != 10 or min(counts) < 0 or max(counts) > _MAX_SEED or not sum(counts)):
        raise ValueError("Expected ten valid train class counts with positive total support")
    if policy == "balanced" and any(n == 0 for n in counts):
        raise ValueError("Balanced loss requires positive train support for every class")
    weights = None
    if policy == "balanced":
        weights = tuple(np.asarray([sum(counts) / (10 * n) for n in counts], dtype=np.float32).tolist())
    digest = hashlib.sha256(struct.pack("<10Q", *counts)).hexdigest()
    return TrainLossOrigin(policy, counts, digest, LossSpec(weights))


def _verified_data(spec, locations, context):
    if not isinstance(context, TrainingDataContext) or not context.active:
        raise ValueError("Expected an active authenticated TrainingDataContext")
    reference_path = plain_path(spec.root, spec.references, "file")
    ref, digest = load_references(reference_path, expected_sha256=spec.reference_sha256)
    canonical, quality, cache = ref["canonical"], ref["quality_artifacts"], ref["cache"]
    mode = "full_batch_hash" if spec.full_batch_hash else "inventory_only"
    summary = context.summary
    bound = {
        "reference_id": ref["reference_id"], "reference_sha256": digest, "mode": mode,
        "hdf5_sha256": canonical["hdf5_sha256"], "quality_manifest_sha256": quality["manifest_sha256"],
        "cache_manifest_sha256": cache["manifest_sha256"], "ledger_sha256": cache["ledger_sha256"],
        "batch_size": cache["batch_size"], "splits": cache["splits"],
        "cache_dir": spec.cache_dir, "quality_dir": spec.quality_dir,
    }
    mismatches = [field for field, expected in bound.items() if summary.get(field) != expected]
    if mismatches:
        raise ValueError("Authenticated data context mismatch: " + ", ".join(mismatches))
    return _reference_data_identity(locations, ref, digest)


def _reference_data_identity(locations, ref, digest):
    canonical, quality, cache = ref["canonical"], ref["quality_artifacts"], ref["cache"]
    mode = "full_batch_hash" if locations.full_batch_hash else "inventory_only"
    return DataIdentity(locations, ref["reference_id"], digest, mode, canonical["hdf5_sha256"],
                        canonical["hdf5_size_bytes"], canonical["graphs"], canonical["split_sha256"],
                        canonical["preprocessing_sha256"], quality["split_sha256"],
                        quality["preprocessing_sha256"], quality["manifest_sha256"], cache["manifest_sha256"],
                        cache["ledger_sha256"], cache["batch_size"],
                        *(SplitIdentity(**cache["splits"][split]) for split in ("train", "validation", "test")))


def _check_identity(identity):
    _data_paths(identity.locations)
    for field in fields(identity):
        if field.name.endswith("_sha256"):
            _digest(getattr(identity, field.name), field.name)
    mode = "full_batch_hash" if identity.locations.full_batch_hash else "inventory_only"
    if (not identity.reference_id.strip() or identity.preflight_mode != mode
            or min(identity.hdf5_size_bytes, identity.canonical_graphs, identity.cache_batch_size) <= 0):
        raise ValueError("Invalid authenticated data identity")
    splits = (identity.train, identity.validation, identity.test)
    if sum(split.graphs for split in splits) > identity.canonical_graphs:
        raise ValueError("Data split population exceeds the canonical population")
    for split in splits:
        _digest(split.fingerprint, "split fingerprint")
        if split.graphs <= 0 or split.batches != (split.graphs + identity.cache_batch_size - 1) // identity.cache_batch_size:
            raise ValueError("Invalid data split counts")


def _package_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _check_runtime(runtime):
    _check_numeric(runtime.numeric)
    for field in ("python_implementation", "python_version", "python_build", "torch_version", "torch_build",
                  "os", "os_build", "cpu_architecture", "cpu_model"):
        if not getattr(runtime, field).strip():
            raise ValueError(f"Missing environment provenance: {field}")
    if not runtime.torch_cpu or runtime.default_dtype != "float32":
        raise ValueError("Expected CPU Torch and float32 default dtype")
    names = tuple(package.name for package in runtime.packages)
    if (not names or names != tuple(sorted(set(names)))
            or any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", p.name) or not p.version.strip()
                   for p in runtime.packages)):
        raise ValueError("Invalid package inventory")
    if dict((p.name, p.version) for p in runtime.packages).get("torch") != runtime.torch_version:
        raise ValueError("Torch version does not match the package inventory")


def _check_resolved(config):
    _check_run(config)
    _check_identity(config.data_identity)
    _check_runtime(config.environment)
    if config.data_identity.locations != config.data:
        raise ValueError("Resolved data locations disagree with the input declaration")
    if config.environment.numeric != config.reproducibility.numeric:
        raise ValueError("Configured numeric options differ from the actual environment")
    origin = config.loss_origin
    if sum(origin.train_support) != config.data_identity.train.graphs:
        raise ValueError("Train support does not match authenticated train population")
    if origin != _train_origin(config.training.loss_policy, origin.train_support):
        raise ValueError("Train loss provenance, digest or weights disagree with resolved policy")


def collect_runtime_provenance() -> RuntimeProvenance:
    """Observe runtime settings without applying configuration or consuming RNG."""
    cpu_model = platform.processor()
    os_build = platform.version()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as key:
            os_build = f"{os_build}.{winreg.QueryValueEx(key, 'UBR')[0]}"
    packages = tuple(sorted((PackageVersion(_package_name(d.metadata["Name"]), d.version) for d in distributions()),
                            key=lambda p: p.name))
    runtime = RuntimeProvenance(
        platform.python_implementation(), platform.python_version(),
        " ".join((*platform.python_build(), platform.python_compiler())), packages,
        str(torch.__version__), torch.__config__.show(),
        torch.version.cuda is None and torch.version.hip is None and not torch.backends.cuda.is_built(),
        platform.system(), os_build, platform.machine(), cpu_model,
        str(torch.get_default_dtype()).removeprefix("torch."),
        NumericOptions(torch.get_num_threads(), torch.get_num_interop_threads(),
                       torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                       torch.get_float32_matmul_precision(), torch.backends.mkldnn.enabled, torch.backends.mkldnn.deterministic),
    )
    _check_runtime(runtime)
    return runtime


def resolve_run_config(
    config: RunConfig, context: TrainingDataContext, *, reference_sha256: str,
) -> ResolvedRunConfig:
    """Resolve after the caller has applied its declared numerical settings."""
    spec = make_training_data_spec(config, reference_sha256=reference_sha256)
    identity = _verified_data(spec, config.data, context)
    labels = context.split_data("train").labels
    if (labels.ndim != 1 or labels.dtype.kind not in "iu" or labels.size != identity.train.graphs
            or ((labels < 0) | (labels >= 10)).any()):
        raise ValueError("Invalid authenticated train labels")
    supports = tuple(np.bincount(labels.astype(np.int64), minlength=10).tolist())
    origin = _train_origin(config.training.loss_policy, supports)
    values = {field.name: getattr(config, field.name) for field in fields(RunConfig)}
    record = ResolvedRunConfig(**values, data_identity=identity, loss_origin=origin,
                               environment=collect_runtime_provenance())
    return decode_resolved_run_config(encode_resolved_run_config(record))


def encode_resolved_run_config(config: ResolvedRunConfig) -> bytes:
    return _encode(config, ResolvedRunConfig, _check_resolved)


def decode_resolved_run_config(payload: bytes) -> ResolvedRunConfig:
    return _decode(payload, ResolvedRunConfig, _check_resolved)


def resolved_config_sha256(config: ResolvedRunConfig) -> str:
    return hashlib.sha256(encode_resolved_run_config(config)).hexdigest()


def _git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.PIPE,
    ).decode("utf-8").rstrip("\r\n")


def _provenance_file(name):
    return (re.fullmatch(r"(?:source|scripts)/[A-Za-z0-9_./-]+\.py", name) is not None
            or name in ("requirements.txt", "requirements-win-amd64-py313-cpu.freeze.txt"))


def _check_source(source):
    if not source.clean or re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", source.git_head) is None:
        raise ValueError("Expected clean Git source and a full HEAD SHA")
    names = tuple(file.path for file in source.files)
    if not names or names != tuple(sorted(set(names))):
        raise ValueError("Expected a sorted, unique source inventory")
    for item in source.files:
        if not _provenance_file(item.path) or any(part in ("", ".", "..") for part in item.path.split("/")):
            raise ValueError(f"Invalid provenance source path: {item.path}")
        _digest(item.sha256, item.path)


def collect_source_provenance(repo_root: Path) -> SourceProvenance:
    """Inventory tracked source/scripts Python and dependency pins in a clean tree."""
    root = plain_path(Path.cwd(), _path(str(repo_root)), "directory")
    if Path(_git(root, "rev-parse", "--show-toplevel")) != root:
        raise ValueError("Expected the Git worktree root")
    # Include modified staged/unstaged files, submodule drift and nonignored untracked files.
    status_args = ("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none")
    head = _git(root, "rev-parse", "HEAD")
    if _git(root, *status_args):
        raise ValueError("Dirty Git worktree or index")
    names = []
    for entry in _git(root, "ls-files", "-v", "-z").split("\0"):
        if not entry:
            continue
        flag, name = entry.split(" ", 1)
        if _provenance_file(name):
            if flag != "H":
                raise ValueError(f"Unexpected Git index flag on provenance file: {name}")
            names.append(name)
    inventory = []
    for name in sorted(names):
        path = plain_path(root, name, "file")
        raw, digest = read_snapshot(path)
        # Compare using Git's own text normalization, but bind actual working bytes.
        blob = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), "hash-object", "--stdin", "--path", name],
            input=raw, stderr=subprocess.PIPE,
        ).decode("ascii").strip()
        if blob != _git(root, "rev-parse", f"{head}:{name}"):
            raise ValueError(f"Tracked source differs from HEAD: {name}")
        inventory.append(SourceFile(name, digest))
    if _git(root, "rev-parse", "HEAD") != head or _git(root, *status_args):
        raise ValueError("Git source changed during provenance collection")
    source = SourceProvenance(head, True, tuple(inventory))
    _check_source(source)
    return source


def _check_manifest(manifest):
    if manifest.schema_version != 1:
        raise ValueError("Unsupported run manifest schema version")
    _identifier(manifest.run_id, "run_id")
    _digest(manifest.resolved_config_sha256, "resolved config")
    _check_source(manifest.source)
    _check_runtime(manifest.environment)
    _check_identity(manifest.data_identity)


def build_run_manifest(config: ResolvedRunConfig, *, repo_root: Path) -> RunManifest:
    digest = resolved_config_sha256(config)
    runtime = collect_runtime_provenance()
    if runtime != config.environment:
        fields_changed = _differences(_wire(config.environment, RuntimeProvenance, "environment", decode=False),
                                      _wire(runtime, RuntimeProvenance, "environment", decode=False), "environment")
        raise ValueError("Runtime provenance changed: " + ", ".join(fields_changed))
    return RunManifest(1, config.run_id, digest, collect_source_provenance(repo_root), runtime, config.data_identity)


def encode_run_manifest(manifest: RunManifest) -> bytes:
    return _encode(manifest, RunManifest, _check_manifest)


def decode_run_manifest(payload: bytes) -> RunManifest:
    return _decode(payload, RunManifest, _check_manifest)


def _differences(saved, current, prefix):
    if type(saved) is dict and type(current) is dict and saved.keys() == current.keys():
        return [path for key in saved for path in _differences(saved[key], current[key], f"{prefix}.{key}")]
    if type(saved) is list and type(current) is list and len(saved) == len(current):
        return [path for index, (left, right) in enumerate(zip(saved, current, strict=True))
                for path in _differences(left, right, f"{prefix}[{index}]")]
    return [] if saved == current else [prefix]


def check_resume_compatibility(
    saved: ResolvedRunConfig,
    saved_manifest: RunManifest,
    current: ResolvedRunConfig,
    current_manifest: RunManifest,
) -> None:
    """Check exact saved/current science, source and runtime. Fail with field paths."""
    digests = []
    for label, config, manifest in (("saved", saved, saved_manifest), ("current", current, current_manifest)):
        digest = resolved_config_sha256(config)
        digests.append(digest)
        encode_run_manifest(manifest)
        expected = {"resolved_config_sha256": digest, "run_id": config.run_id,
                    "data_identity": config.data_identity, "environment": config.environment}
        unbound = [name for name, value in expected.items() if getattr(manifest, name) != value]
        if unbound:
            raise ValueError(f"{label} manifest does not bind: " + ", ".join(unbound))
    left = _wire(saved, ResolvedRunConfig, "config", decode=False)
    right = _wire(current, ResolvedRunConfig, "config", decode=False)
    changes = _differences(left, right, "config")
    changes += _differences(_wire(saved_manifest.source, SourceProvenance, "source", decode=False),
                            _wire(current_manifest.source, SourceProvenance, "source", decode=False), "source")
    if not changes and digests[0] != digests[1]:
        changes.append("config.canonical_sha256")
    if changes:
        raise ValueError("Resume incompatible: " + ", ".join(changes))


def resolve_attempt_monitoring(
    config: ResolvedRunConfig, *, attempt_id: str, overrides: Mapping[str, object] | None = None,
) -> MonitorConfig:
    """Return attempt presentation options without modifying the resolved run."""
    resolved_config_sha256(config)
    _identifier(attempt_id, "attempt_id")
    if overrides is None:
        return config.monitoring
    if not isinstance(overrides, Mapping):
        raise TypeError("Expected monitor overrides mapping")
    allowed = {"mode", "max_queue", "flush_secs", "batch_every", "progress_seconds",
               "memory_seconds", "console_progress"}
    if not overrides.keys() <= allowed:
        raise ValueError("Unsupported monitor override field")
    data = _wire(config.monitoring, MonitorConfig, "monitoring", decode=False)
    data.update(overrides)
    return _wire(data, MonitorConfig, "monitoring", decode=True)
