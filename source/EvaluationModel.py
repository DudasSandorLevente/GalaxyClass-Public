"""Read-only acceptance of a completed run and its authoritative best model."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from scripts.graph_cache_integrity import read_snapshot
from source.EvaluationCompatibility import (
    EvaluationCompatibility, _check_import_origins, check_evaluation_compatibility,
)
from source.EvaluationData import EvaluationDataContext, EvaluationDataSpec, open_evaluation_data
from source.GalaxyGNN import GalaxyGNN
from source.TrainingCheckpoint import _exact, _model_contract
from source.TrainingCommit import (
    CommittedHead, FileReference, _check_head, _file_id, _load_checkpoint, _read_head,
    _reference, _settings, validate_commit_chain,
)
from source.TrainingConfig import DataIdentity, _digest, _encode, encode_resolved_run_config, encode_run_manifest
from source.TrainingEngine import _named_model_state, make_adam
from source.TrainingResume import _check_artifacts
from source.TrainingRunStore import _check_path, _read_status, _status_bytes, lock_run


@dataclass(frozen=True)
class EvaluationRunReference:
    """Optional independent digests recorded outside the run."""

    manifest_sha256: str
    head_sha256: str
    best_checkpoint_sha256: str

    def __post_init__(self):
        _digest(self.manifest_sha256, "expected run manifest")
        _digest(self.head_sha256, "expected run HEAD")
        _digest(self.best_checkpoint_sha256, "expected best checkpoint")


@dataclass(frozen=True)
class RunFileSnapshot:
    reference: FileReference
    file_id: tuple[int, int]

    def _verify(self, root):
        path = _check_path(root / self.reference.path, "file")
        read_snapshot(path, self.reference.sha256, expected_size=self.reference.size_bytes,
                      bounded=True, expected_identity=self.file_id)


@dataclass(frozen=True)
class EvaluationRunIdentity:
    run_id: str
    manifest_sha256: str
    resolved_config_sha256: str
    head: CommittedHead
    head_sha256: str
    head_commit_id: str
    best_epoch: int
    best_checkpoint_id: str
    best_checkpoint: FileReference
    best_commit_id: str
    best_commit: FileReference
    last_checkpoint_id: str
    stop_reason: str
    data_identity: DataIdentity
    snapshots: tuple[RunFileSnapshot, ...]


@dataclass(frozen=True)
class EvaluationContext:
    model: GalaxyGNN
    data: EvaluationDataContext
    run: EvaluationRunIdentity
    compatibility: EvaluationCompatibility
    model_state_sha256: str
    repo_root: Path
    runs_root: Path
    _verify_run: Callable[[], None] = field(repr=False, compare=False)

    _usable: bool = field(default=False, init=False, repr=False, compare=False)

    def _require_usable(self):
        self.data._require_active()
        if not self._usable:
            raise RuntimeError("Evaluation context must be reopened after a failed evaluation")

    def _invalidate(self):
        object.__setattr__(self, "_usable", False)

    def verify_model(self) -> None:
        self._require_usable()
        if _model_digest(self.model) != self.model_state_sha256:
            raise ValueError("Evaluator model differs from the verified best checkpoint")

    def verify_run(self) -> None:
        """Recheck the recorded run snapshots while the evaluation lease is active."""
        self._require_usable()
        self._verify_run()


def _model_digest(model):
    # The checkpoint contract checks exact GalaxyGNN topology and CPU float32 tensors.
    _model_contract(model)
    if any(module.training or "forward" in vars(module) or module._forward_hooks
           or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("Expected an unmodified GalaxyGNN in eval mode")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("Evaluator model gradients must be None")
    if any(conv._cached_edge_index is not None or conv._cached_adj_t is not None
           for conv in (model.conv1, model.conv2)):
        raise ValueError("Evaluator model contains cached graph state")

    digest = hashlib.sha256(b"GalaxyGNN CPU float32 model state v1\n")
    for (kind, name), tensor in sorted(_named_model_state(model).items()):
        # Metadata is framed by a newline and tensor bytes have a fixed length
        # derived from shape and dtype. Model v1 uses only float32 tensors.
        if tensor.dtype != torch.float32 or tensor.device.type != "cpu" or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid evaluator model tensor: {name}")
        header = json.dumps((kind, name, tuple(tensor.shape), "float32"), separators=(",", ":"))
        digest.update(header.encode("ascii") + b"\n")
        digest.update(tensor.detach().numpy().astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def _snapshot(root, ref):
    path = _check_path(root / ref.path, "file")
    snapshot = RunFileSnapshot(ref, _file_id(path))
    snapshot._verify(root)
    return snapshot


@contextmanager
def open_evaluation(runs_root: Path, run_id: str, *, repo_root: Path, reference_sha256: str,
                    expected_run: EvaluationRunReference | None = None) -> Iterator[EvaluationContext]:
    """Accept the best model and open authenticated data with both leases held."""
    _digest(reference_sha256, "independent data reference")
    if expected_run is not None and type(expected_run) is not EvaluationRunReference:
        raise TypeError("Expected an EvaluationRunReference")
    # The existing r+b byte-range lease grants no public trainer write capability.
    with lock_run(runs_root, run_id, repo_root=repo_root) as store:
        definition = store.definition
        layout = definition.layout
        root = layout.root
        status = _read_status(layout)
        if status.state != "COMPLETED":
            state = "STALE_RUNNING" if status.state == "RUNNING" else status.state
            raise ValueError(f"Evaluator requires COMPLETED status, got {state}")
        head = _read_head(root)
        if head is None or head.generation == 0:
            raise ValueError("Evaluator requires HEAD with an accepted epoch")

        manifest_ref = _reference("manifest.json", encode_run_manifest(definition.manifest))
        head_ref = _reference("state/HEAD.json", _encode(head, CommittedHead, _check_head))
        if expected_run is not None:
            actual = EvaluationRunReference(manifest_ref.sha256, head_ref.sha256, head.best_checkpoint.sha256)
            mismatches = [name for name in ("manifest_sha256", "head_sha256", "best_checkpoint_sha256")
                          if getattr(actual, name) != getattr(expected_run, name)]
            if mismatches:
                raise ValueError("Independent run reference mismatch: " + ", ".join(mismatches))
        compatibility = check_evaluation_compatibility(definition.manifest, repo_root=repo_root)
        identity = definition.config.data_identity
        if reference_sha256 != identity.reference_sha256:
            raise ValueError("Independent data reference differs from the accepted run")

        references = (
            manifest_ref, head_ref,
            _reference("config.json", encode_resolved_run_config(definition.config)),
            _reference("state/status.json", _status_bytes(status)),
            head.best_checkpoint,
        )
        if head.last_checkpoint != head.best_checkpoint:
            references += (head.last_checkpoint,)
        snapshots = tuple(_snapshot(root, ref) for ref in references)

        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = GalaxyGNN()
            optimizer = make_adam(model, definition.config.training.adam)
            audit = validate_commit_chain(store, model=model, optimizer=optimizer)
            if audit.head != head:
                raise ValueError("HEAD changed before evaluation chain audit")
            terminal = audit.commits[-1]
            if terminal.stop_reason is None or terminal.attempt_id != status.attempt_id:
                raise ValueError("COMPLETED status disagrees with the terminal scientific chain")
            _check_artifacts(root, audit)

            best = audit.commits[head.best_epoch + 1]
            if best.completed_epoch != head.best_epoch or best.checkpoint != head.best_checkpoint:
                raise ValueError("Best checkpoint does not belong to the accepted epoch")
            best_commit = (head.commit if best == terminal
                           else audit.commits[best.generation + 1].previous_commit)
            commit_refs = (head.commit,) if best_commit == head.commit else (head.commit, best_commit)
            snapshots += tuple(_snapshot(root, ref) for ref in commit_refs)
            payload = _load_checkpoint(root, best.checkpoint, _settings(definition, model, optimizer))
            state = payload["model_state"]
            model.load_state_dict(state, strict=True)
            model.eval()
            if (not _exact(dict(model.state_dict()), state)
                    or any(parameter.grad is not None for parameter in model.parameters())):
                raise ValueError("Evaluator model does not match the verified best checkpoint")
        model_state_sha256 = _model_digest(model)
        del payload, state, optimizer
        run = EvaluationRunIdentity(run_id, manifest_ref.sha256, definition.manifest.resolved_config_sha256,
                                    head, head_ref.sha256, terminal.commit_id, head.best_epoch,
                                    best.checkpoint_id, best.checkpoint, best.commit_id, best_commit,
                                    terminal.checkpoint_id, terminal.stop_reason, identity, snapshots)

        def verify_run():
            store._lease.check()
            for snapshot in snapshots:
                snapshot._verify(root)

        locations = definition.config.data
        spec = EvaluationDataSpec(Path(locations.root), Path(locations.references), reference_sha256,
                                  Path(locations.cache_dir), Path(locations.quality_dir))
        with open_evaluation_data(spec, expected_identity=identity) as data:
            _check_import_origins(Path(repo_root).resolve(strict=True))
            verify_run()
            context = EvaluationContext(model, data, run, compatibility, model_state_sha256,
                                        Path(repo_root).resolve(strict=True), root.parent, verify_run)
            object.__setattr__(context, "_usable", True)
            yield context
            verify_run()
