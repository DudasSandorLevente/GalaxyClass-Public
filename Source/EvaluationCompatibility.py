"""Versioned evaluator compatibility, independent of trainer resume policy."""

from dataclasses import dataclass, fields, replace
from pathlib import Path
import sys
from types import MappingProxyType

from scripts.graph_cache_integrity import read_snapshot
from scripts.validate_graph_cache import plain_path
from Source.TrainingConfig import (
    NumericOptions, PackageVersion, RunManifest, RuntimeProvenance, SourceProvenance,
    _package_name, collect_runtime_provenance, collect_source_provenance, encode_run_manifest,
)


EVALUATOR_POLICY_ID = "galaxy-gnn-cpu-evaluation"
EVALUATOR_POLICY_VERSION = 1
EVALUATOR_NUMERIC_PROFILE = NumericOptions(1, 1, True, False, "highest", True, True)
_BASELINE = "requirements-win-amd64-py313-cpu.freeze.txt"

# These are shared training/evaluation semantics. Evaluator-owned modules have
# their own current provenance, including EvaluationData and this policy.
RELEVANT_SOURCES = MappingProxyType({
    "Source/BatchAwareSampler.py": "training loader and sampler semantics",
    "Source/CachedGalaxyDataset.py": "cache decoding and sample isolation",
    "Source/DataHandler.py": "HDF5 source identity, labels and raw metadata",
    "Source/DatasetQuality.py": "quality population and exclusion semantics",
    "Source/DatasetSplits.py": "canonical split ordering and validation",
    "Source/FeatureExtraction.py": "transitive graph builder feature contract",
    "Source/GalaxyGNN.py": "model topology, forward and output class order",
    "Source/GalaxyGraphBuilder.py": "graph input layout and cache fingerprint",
    "Source/GraphCache.py": "cache format, fingerprint and payload decoding",
    "Source/GraphDataset.py": "graph feature, label and metadata layout",
    "Source/GraphDiagnostics.py": "shared integrity failure handling",
    "Source/GraphProcessing.py": "transitive graph edge and node contract",
    "Source/ImageProcess.py": "transitive graph image input contract",
    "Source/MetadataPreprocessing.py": "metadata features and transform",
    "Source/NeuralGas.py": "transitive graph builder sampling semantics",
    "Source/QualityArtifacts.py": "stored split and preprocessing validation",
    "Source/TrainingCheckpoint.py": "checkpoint schema, tensor topology and safe-load",
    "Source/TrainingCommit.py": "authoritative chain and checkpoint references",
    "Source/TrainingConfig.py": "run schema, provenance and input identity",
    "Source/TrainingData.py": "shared preflight and batch validation",
    "Source/TrainingDecisions.py": "best decision replay and stop reasons",
    "Source/TrainingEngine.py": "classification semantics and Adam validation",
    "Source/TrainingLoaders.py": "loader state validation and coverage",
    "Source/TrainingMetrics.py": "canonical records used for best replay",
    "Source/TrainingResume.py": "shared run artifact and ancestry safety policy",
    "Source/TrainingRun.py": "monitor configuration used by canonical run validation",
    "Source/TrainingRunStore.py": "run definition, lock and status validation",
    "Source/TrainingTrainer.py": "model initialization and training numeric contract",
    "requirements.txt": "dependency declarations",
    _BASELINE: "approved exact Windows CPU package inventory",
    "scripts/build_graph_cache.py": "cache manifest and generation provenance validation",
    "scripts/graph_cache_audit.py": "cache inventory, ledger and graph invariants",
    "scripts/graph_cache_integrity.py": "bounded reads, lock and entry identity",
    "scripts/graph_cache_migration.py": "quality cache schema and origin validation",
    "scripts/project_paths.py": "canonical data and run directory names",
    "scripts/validate_graph_cache.py": "independent references and artifact preflight",
})


@dataclass(frozen=True)
class EvaluationCompatibility:
    policy_id: str
    policy_version: int
    training_source: SourceProvenance
    training_runtime: RuntimeProvenance
    evaluator_source: SourceProvenance
    evaluator_runtime: RuntimeProvenance
    evaluator_numeric: NumericOptions


def _check_import_origins(repo_root):
    for name in (*RELEVANT_SOURCES, "Source/EvaluationData.py", "Source/EvaluationModel.py",
                 "Source/EvaluationCompatibility.py"):
        if not name.endswith(".py"):
            continue
        module = sys.modules.get(name[:-3].replace("/", "."))
        if module is not None and Path(module.__file__).resolve() != repo_root / name:
            raise ValueError(f"Evaluator import is outside the verified checkout: {name}")


def _check_source_compatibility(saved, current):
    training = {item.path: item.sha256 for item in saved.files}
    evaluator = {item.path: item.sha256 for item in current.files}
    mismatches = [path for path in RELEVANT_SOURCES
                  if path not in training or path not in evaluator or training[path] != evaluator[path]]
    if mismatches:
        raise ValueError("Incompatible or missing evaluator source digest: " + ", ".join(mismatches))


def _approved_packages(root, source):
    path = plain_path(root, _BASELINE, "file")
    expected = next(item.sha256 for item in source.files if item.path == _BASELINE)
    raw, _ = read_snapshot(path, expected)
    pins = (line.split("==") for line in raw.decode("utf-8").splitlines())
    return tuple(sorted((PackageVersion(_package_name(name), version) for name, version in pins),
                        key=lambda item: item.name))


def _check_runtime_compatibility(training, current, approved_packages):
    if (current.python_implementation, current.python_version, current.os, current.cpu_architecture,
            current.torch_cpu, current.default_dtype) != ("CPython", "3.13.7", "Windows", "AMD64", True, "float32"):
        raise ValueError("Unsupported evaluator CPU runtime")
    if current.packages != approved_packages:
        raise ValueError("Evaluator packages differ from the approved CPU baseline")
    if current.numeric != EVALUATOR_NUMERIC_PROFILE:
        raise ValueError("Unsupported evaluator numeric profile")
    differences = [field.name for field in fields(current) if field.name != "numeric"
                   and getattr(training, field.name) != getattr(current, field.name)]
    if differences:
        raise ValueError("Incompatible training runtime: " + ", ".join(differences))
    if replace(training.numeric, intraop_threads=1, interop_threads=1) != current.numeric:
        raise ValueError("Unsupported training numeric profile for evaluation")


def check_evaluation_compatibility(manifest: RunManifest, *,
                                   repo_root: Path) -> EvaluationCompatibility:
    """Observe and validate the clean evaluator checkout and configured CPU runtime."""
    encode_run_manifest(manifest)
    root = Path(repo_root).resolve(strict=True)
    if Path(__file__).resolve().parents[1] != root:
        raise ValueError("Evaluator must run from the verified checkout")
    _check_import_origins(root)
    current = collect_source_provenance(repo_root)
    current_files = {item.path for item in current.files}
    if not {"Source/EvaluationData.py", "Source/EvaluationModel.py",
            "Source/EvaluationCompatibility.py"} <= current_files:
        raise ValueError("Evaluator modules must be tracked in the verified checkout")
    training = manifest.source
    _check_source_compatibility(training, current)
    runtime = collect_runtime_provenance()
    _check_runtime_compatibility(manifest.environment, runtime, _approved_packages(root, current))
    return EvaluationCompatibility(EVALUATOR_POLICY_ID, EVALUATOR_POLICY_VERSION, training,
                                   manifest.environment, current, runtime, runtime.numeric)
