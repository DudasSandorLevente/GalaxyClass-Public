"""Numerical components for CPU GalaxyGNN classification."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
import math
from numbers import Real
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy
from torch.optim import Adam, Optimizer

from Source.TrainingLoaders import CacheActivity, Coverage, DeliveredBatch, EpochPass, TrainingLoaders


_CLASSES = 10


def _finite_real(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class AdamConfig:
    """CPU Adam settings with an explicit learning rate."""

    lr: float
    eps: float = 1e-8
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)

    def __post_init__(self):
        for name in ("lr", "eps", "weight_decay"):
            value = getattr(self, name)
            if not _finite_real(value) or value < 0 or (name != "weight_decay" and value == 0):
                raise ValueError(f"Invalid Adam {name}")
            converted = float(value)
            if name != "weight_decay" and converted == 0:
                raise ValueError(f"Invalid Adam {name}")
            object.__setattr__(self, name, converted)
        if not isinstance(self.betas, tuple) or len(self.betas) != 2 or not all(
            _finite_real(beta) and 0 <= beta < 1 for beta in self.betas
        ):
            raise ValueError("Adam betas must be a tuple of two finite values in [0, 1)")
        betas = tuple(float(beta) for beta in self.betas)
        if any(beta >= 1 for beta in betas):
            raise ValueError("Adam betas must stay below 1 as floats")
        object.__setattr__(self, "betas", betas)


def _active_parameters(model):
    active = {id(parameter): (name, parameter)
              for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not active:
        raise ValueError("Optimizer requires at least one trainable model parameter")
    return active


def _check_model_parameters(model, phase):
    for name, parameter in model.named_parameters():
        if parameter.device.type != "cpu" or parameter.dtype != torch.float32:
            raise ValueError(f"{phase}: parameter {name} must be CPU float32")
        if parameter.layout != torch.strided or not bool(torch.isfinite(parameter.detach()).all()):
            raise ValueError(f"{phase}: parameter {name} must be dense and finite")


def make_adam(model, config: AdamConfig) -> Adam:
    """Create Adam over the model's active, validated parameters."""
    if not isinstance(config, AdamConfig):
        raise TypeError("Expected an AdamConfig")
    active = _active_parameters(model)
    _check_model_parameters(model, "Adam initialization")
    return Adam(
        [parameter for _, parameter in active.values()],
        lr=config.lr,
        eps=config.eps,
        weight_decay=config.weight_decay,
        betas=config.betas,
    )


def validate_optimizer_parameters(model, optimizer):
    """Return named trainable parameters after checking optimizer membership by identity."""
    active = _active_parameters(model)
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    seen = set()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            identity = id(parameter)
            if identity not in names:
                raise ValueError("Optimizer contains a foreign parameter")
            if identity not in active:
                raise ValueError(f"Optimizer contains frozen parameter {names[identity]}")
            if identity in seen:
                raise ValueError(f"Optimizer contains duplicate parameter {names[identity]}")
            seen.add(identity)
    missing = [name for identity, (name, _) in active.items() if identity not in seen]
    if missing:
        raise ValueError(f"Optimizer is missing parameters: {', '.join(missing)}")
    return tuple(active.values())


def _gradient_norm(parameters, phase):
    squares = []
    for name, parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            raise ValueError(f"{phase}: missing gradient for {name}")
        if gradient.layout != torch.strided:
            raise ValueError(f"{phase}: unsupported gradient layout for {name}")
        if (gradient.shape, gradient.dtype, gradient.device) != (
            parameter.shape, parameter.dtype, parameter.device
        ):
            raise ValueError(f"{phase}: gradient shape, dtype or device mismatch for {name}")
        if not bool(torch.isfinite(gradient).all()):
            raise ValueError(f"{phase}: non-finite gradient for {name}")
        squares.append(gradient.detach().double().square().sum().item())
    norm = math.sqrt(math.fsum(squares))
    if not math.isfinite(norm):
        raise ValueError(f"{phase}: non-finite global gradient norm")
    return norm


def _check_max_grad_norm(max_grad_norm):
    if max_grad_norm is not None and (not _finite_real(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite or None")


@torch.no_grad()
def prepare_gradients(model, optimizer, *, max_grad_norm=None) -> float:
    """Validate gradients, optionally clip in place and return the pre-clip L2 norm."""
    _check_max_grad_norm(max_grad_norm)
    parameters = validate_optimizer_parameters(model, optimizer)
    norm = _gradient_norm(parameters, "After backward")
    if max_grad_norm is not None and norm > max_grad_norm:
        scale = max_grad_norm / norm
        for _, parameter in parameters:
            gradient = parameter.grad
            gradient.copy_(gradient.double().mul_(scale))
        clipped = _gradient_norm(parameters, "After clipping")
        if clipped > max_grad_norm and not math.isclose(clipped, max_grad_norm, rel_tol=1e-6):
            raise ValueError("After clipping: global gradient norm exceeds max_grad_norm")
    return norm


def _check_optimizer_state(value, path):
    if isinstance(value, Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value.detach()).all()):
            raise ValueError(f"After optimizer step: non-finite state at {path}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _check_optimizer_state(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _check_optimizer_state(item, f"{path}[{index}]")
    elif isinstance(value, Real) and not isinstance(value, int) and not _finite_real(value):
        raise ValueError(f"After optimizer step: non-finite state at {path}")


def _check_optimizer_groups(optimizer, phase):
    for index, group in enumerate(optimizer.param_groups):
        try:
            AdamConfig(**{name: group[name] for name in ("lr", "eps", "weight_decay", "betas")})
        except (KeyError, ValueError) as error:
            raise ValueError(f"{phase}: group {index}: {error}") from error


def validate_optimizer_step(model, optimizer):
    """Validate a returned Adam step. A failure leaves its in-memory changes in place."""
    _check_model_parameters(model, "After optimizer step")
    names = {id(parameter): name for name, parameter in validate_optimizer_parameters(model, optimizer)}
    _check_optimizer_groups(optimizer, "After optimizer step")
    for parameter, state in optimizer.state.items():
        _check_optimizer_state(state, names.get(id(parameter), "<unknown parameter>"))


@dataclass(frozen=True)
class LossSpec:
    """Validate weight representation. Train provenance is the caller's responsibility."""

    class_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        weights = self.class_weights
        if weights is None:
            return
        if not isinstance(weights, tuple):
            raise TypeError("class_weights must be a tuple or None")
        if len(weights) != _CLASSES or not all(_finite_real(w) and w > 0 for w in weights):
            raise ValueError("Expected ten positive finite class weights")
        converted = torch.tensor(weights, dtype=torch.float32, device="cpu")
        if not bool((torch.isfinite(converted) & (converted > 0)).all()):
            raise ValueError("Class weights must stay positive and finite in float32")


@dataclass(frozen=True)
class BatchLossStats:
    cross_entropies: tuple[float, ...]
    target_weights: tuple[float, ...] | None


@dataclass(frozen=True)
class BatchLoss:
    objective: Tensor
    stats: BatchLossStats


def _class_ids(values, name):
    if not isinstance(values, Tensor) or values.device.type != "cpu" or values.dtype != torch.long:
        raise ValueError(f"{name} must be a CPU long tensor")
    if values.ndim != 1 or not values.numel():
        raise ValueError(f"{name} must have nonempty shape (B,)")
    if not bool(((values >= 0) & (values < _CLASSES)).all()):
        raise ValueError(f"{name} must be in [0, 9]")


def _classification_inputs(logits, labels):
    _class_ids(labels, "labels")
    if not isinstance(logits, Tensor) or logits.device.type != "cpu" or logits.dtype != torch.float32:
        raise ValueError("Logits must be a CPU float32 tensor")
    if logits.shape != (labels.numel(), _CLASSES):
        raise ValueError("Logits must have shape (B, 10)")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Logits must be finite")


def compute_batch_loss(logits: Tensor, labels: Tensor, spec: LossSpec = LossSpec()) -> BatchLoss:
    """Compute a differentiable batch objective and independent ordered statistics."""
    if not isinstance(spec, LossSpec):
        raise TypeError("Expected a LossSpec")
    _classification_inputs(logits, labels)
    ce = cross_entropy(logits, labels, reduction="none")
    if not bool(torch.isfinite(ce).all()):
        raise ValueError("Cross entropy must be finite")
    targets = None
    if spec.class_weights is None:
        objective = ce.double().mean()
    else:
        weights = torch.tensor(spec.class_weights, device="cpu", dtype=torch.float32)
        targets = weights[labels].double()
        objective = (ce.double() * targets).sum() / targets.sum()
    if not bool(torch.isfinite(objective)):
        raise ValueError("Batch objective must be finite")
    return BatchLoss(objective, BatchLossStats(tuple(ce.detach().tolist()),
                                              None if targets is None else tuple(targets.tolist())))


@dataclass(frozen=True)
class LossTotal:
    numerator: float
    denominator: float

    @property
    def value(self) -> float:
        return self.numerator / self.denominator


@dataclass(frozen=True)
class LossResult:
    cross_entropy: LossTotal
    weighted_objective: LossTotal | None


class LossAggregator:
    """Accumulate detached statistics in sample order after batch acceptance."""

    def __init__(self, spec: LossSpec = LossSpec()):
        if not isinstance(spec, LossSpec):
            raise TypeError("Expected a LossSpec")
        self._weighted = spec.class_weights is not None
        self._total = self._weighted_sum = self._weight_total = 0.0
        self._count = 0

    def update(self, stats: BatchLossStats) -> None:
        if not isinstance(stats, BatchLossStats):
            raise TypeError("Expected BatchLossStats")
        losses, weights = stats.cross_entropies, stats.target_weights
        if not isinstance(losses, tuple) or not losses or not all(_finite_real(v) and v >= 0 for v in losses):
            raise ValueError("Expected nonempty finite nonnegative cross entropies")
        if self._weighted != (weights is not None):
            raise ValueError("Batch weighting does not match the loss aggregator")
        if weights is not None and (not isinstance(weights, tuple) or len(weights) != len(losses)
                                    or not all(_finite_real(w) and w > 0 for w in weights)):
            raise ValueError("Expected one positive finite weight per sample")
        total, weighted_sum, weight_total = self._total, self._weighted_sum, self._weight_total
        for value in losses:
            total += float(value)
        if weights is not None:
            for value, weight in zip(losses, weights, strict=True):
                weighted_sum += float(value) * float(weight)
                weight_total += float(weight)
        if not all(map(math.isfinite, (total, weighted_sum, weight_total))):
            raise ValueError("Aggregated loss must be finite")
        self._total, self._weighted_sum, self._weight_total = total, weighted_sum, weight_total
        self._count += len(losses)

    def result(self) -> LossResult:
        if not self._count:
            raise ValueError("Cannot summarize an empty loss aggregation")
        return LossResult(LossTotal(self._total, float(self._count)),
                          LossTotal(self._weighted_sum, self._weight_total) if self._weighted else None)


@dataclass(frozen=True)
class MetricValue:
    value: float
    valid: bool


@dataclass(frozen=True)
class ClassMetrics:
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue
    support: int


@dataclass(frozen=True)
class ClassificationMetrics:
    confusion_matrix: tuple[tuple[int, ...], ...]
    accuracy: MetricValue
    per_class: tuple[ClassMetrics, ...]
    macro_f1: MetricValue
    balanced_accuracy: MetricValue


def _ratio(numerator, denominator):
    return MetricValue(numerator / denominator if denominator else 0.0, bool(denominator))


class ClassificationAggregator:
    """Accumulate classification counts for accepted samples."""

    def __init__(self):
        self._counts = (0,) * (_CLASSES * _CLASSES)

    def update(self, logits: Tensor, labels: Tensor) -> None:
        _classification_inputs(logits, labels)
        self.update_predictions(logits.detach().argmax(dim=1), labels)

    def update_predictions(self, predictions: Tensor, labels: Tensor) -> None:
        _class_ids(labels, "labels")
        _class_ids(predictions, "predictions")
        if predictions.shape != labels.shape:
            raise ValueError("Predictions and labels must have the same shape")
        counts = torch.bincount(labels * _CLASSES + predictions, minlength=len(self._counts)).tolist()
        self._counts = tuple(a + b for a, b in zip(self._counts, counts, strict=True))

    def result(self) -> ClassificationMetrics:
        total = sum(self._counts)
        if not total:
            raise ValueError("Cannot summarize an empty classification aggregation")
        matrix = tuple(self._counts[i:i + _CLASSES] for i in range(0, len(self._counts), _CLASSES))
        per_class = []
        correct = 0
        for i, (row, column) in enumerate(zip(matrix, zip(*matrix), strict=True)):
            true_positive = row[i]
            support, predicted = sum(row), sum(column)
            correct += true_positive
            per_class.append(ClassMetrics(_ratio(true_positive, predicted), _ratio(true_positive, support),
                                          _ratio(2 * true_positive, support + predicted), support))
        recalls = [item.recall.value for item in per_class if item.support]
        return ClassificationMetrics(matrix, _ratio(correct, total), tuple(per_class),
                                     _ratio(math.fsum(item.f1.value for item in per_class), _CLASSES),
                                     _ratio(math.fsum(recalls), len(recalls)))


@dataclass(frozen=True)
class SplitResult:
    split: str
    coverage: Coverage
    cache_activity: CacheActivity
    loss: LossResult
    metrics: ClassificationMetrics

    @property
    def accepted_samples(self) -> int:
        return self.coverage.accepted_samples

    @property
    def accepted_batches(self) -> int:
        return self.coverage.accepted_batches


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    initial_global_step: int
    next_global_step: int
    optimizer_steps: int
    train: SplitResult
    grad_norm_last: float
    grad_norm_mean: float
    grad_norm_max: float


@dataclass(frozen=True)
class BatchTelemetry:
    """Provisional snapshot of one processed, accepted batch."""

    split: Literal["train", "validation"]
    epoch: int | None
    global_step: int | None
    batch_index: int
    batch_samples: int
    expected_batches: int
    coverage: Coverage
    objective: float
    cross_entropy: float
    weighted_objective: float | None
    grad_norm_pre_clip: float | None
    learning_rates: tuple[float, ...]


BatchObserver = Callable[[BatchTelemetry], None]


def _batch_tensor(graphs, field, dtype, shape):
    value = getattr(graphs, field, None)
    if (not isinstance(value, Tensor) or value.device.type != "cpu"
            or value.dtype != dtype or value.layout != torch.strided):
        raise ValueError(f"{field} must be a dense CPU {dtype} tensor")
    if value.ndim != len(shape) or any(
        expected is not None and size != expected for size, expected in zip(value.shape, shape)
    ):
        raise ValueError(f"Invalid {field} shape: {tuple(value.shape)}")
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError(f"{field} must be finite")
    return value


def _check_delivered_batch(delivered: DeliveredBatch):
    graphs = delivered.graphs
    count = graphs.num_graphs
    if count <= 0 or count != len(delivered.samples):
        raise ValueError("Graph count must be positive and match the delivered sample count")
    x = _batch_tensor(graphs, "x", torch.float32, (None, 3))
    nodes = x.shape[0]
    if nodes == 0:
        raise ValueError("Expected a positive node count")
    edges = _batch_tensor(graphs, "edge_index", torch.long, (2, None))
    batch = _batch_tensor(graphs, "batch", torch.long, (nodes,))
    _batch_tensor(graphs, "metadata", torch.float32, (count, 4))
    labels = _batch_tensor(graphs, "y", torch.long, (count,))
    _class_ids(labels, "y")
    if bool(((batch < 0) | (batch >= count)).any()):
        raise ValueError("Invalid graph ID in batch")
    if torch.bincount(batch, minlength=count).count_nonzero().item() != count:
        raise ValueError("Each graph ID must own at least one node")
    if bool(((edges < 0) | (edges >= nodes)).any()):
        raise ValueError("Invalid node index in edge_index")
    if bool((batch[edges[0]] != batch[edges[1]]).any()):
        raise ValueError("An edge connects different graphs")


def _train_batch(graphs, *, model, optimizer, loss_spec, max_grad_norm, observed):
    optimizer.zero_grad(set_to_none=True)
    logits = model(graphs, graphs.metadata)
    loss = compute_batch_loss(logits, graphs.y, loss_spec)
    # A model may return a view of its parameters. Snapshot before their update.
    detached_logits = logits.detach().clone()
    loss.objective.backward()
    norm = prepare_gradients(model, optimizer, max_grad_norm=max_grad_norm)
    learning_rates = tuple(float(group["lr"]) for group in optimizer.param_groups) if observed else ()
    optimizer.step()
    validate_optimizer_step(model, optimizer)
    return loss, detached_logits.argmax(dim=1), norm, learning_rates


def _evaluate_batch(graphs, *, model, loss_spec):
    logits = model(graphs, graphs.metadata)
    loss = compute_batch_loss(logits, graphs.y, loss_spec)
    return loss, logits.detach().argmax(dim=1), None, ()


def _consume_pass(current: EpochPass, split, loss_spec, process_batch, *,
                  observer=None, epoch=None, global_step=None, expected_batches=None):
    losses = LossAggregator(loss_spec)
    metrics = ClassificationAggregator()
    norms = []
    batches = 0
    for delivered in current:
        _check_delivered_batch(delivered)
        loss, predictions, norm, learning_rates = process_batch(delivered.graphs)
        current.accept(delivered)
        losses.update(loss.stats)
        metrics.update_predictions(predictions, delivered.graphs.y)
        batches += 1
        if norm is not None:
            norms.append(norm)
        if observer is not None:
            batch_samples = len(delivered.samples)
            objective = loss.objective.detach().item()
            observer(BatchTelemetry(
                split, epoch, None if global_step is None else global_step + batches,
                batches, batch_samples, expected_batches, current.coverage, objective,
                math.fsum(loss.stats.cross_entropies) / batch_samples,
                None if loss.stats.target_weights is None else objective, norm, learning_rates,
            ))
        del loss
    coverage = current.finish()
    if not batches:
        raise ValueError(f"Cannot complete an empty {split} epoch")
    loss = losses.result()
    classification = metrics.result()
    samples = coverage.accepted_samples
    if (not coverage.complete or coverage.missing_samples != 0
            or not (samples == coverage.expected_samples == coverage.delivered_samples
                    == coverage.unique_samples == loss.cross_entropy.denominator
                    == sum(map(sum, classification.confusion_matrix)))
            or coverage.accepted_batches != batches):
        raise ValueError(f"Inconsistent {split} epoch coverage and aggregation")
    return SplitResult(split, coverage, current.cache_activity, loss, classification), norms


def _run_pass(pass_context, split, loss_spec, process_batch, **telemetry):
    failure = None
    try:
        with pass_context as current:
            try:
                result = _consume_pass(current, split, loss_spec, process_batch, **telemetry)
            except BaseException as error:
                failure = error
                raise
    except BaseException as cleanup:
        if failure is not None and cleanup is not failure:
            failure.add_note(f"{split.capitalize()} pass cleanup also failed: {cleanup!r}")
            raise failure from None
        raise
    if failure is not None:
        raise failure
    return result


def _check_split_inputs(loss_spec, device):
    if not isinstance(device, torch.device) or device.type != "cpu":
        raise ValueError("Training engine device must be a CPU torch.device")
    if not isinstance(loss_spec, LossSpec):
        raise TypeError("Expected a LossSpec")


def _observer_options(loader, split, observer):
    if observer is None:
        return {}
    if not callable(observer):
        raise TypeError("Expected a callable batch observer")
    # The configured DataLoader length accounts for the partial final batch.
    return {"observer": observer, "expected_batches": len(loader._loaders[split])}


def train_epoch(
    model: nn.Module,
    loader: TrainingLoaders,
    optimizer: Optimizer,
    loss_spec: LossSpec,
    device: torch.device,
    epoch: int,
    global_step: int,
    *,
    max_grad_norm: float | None = None,
    observer: BatchObserver | None = None,
) -> EpochResult:
    """Train one authenticated epoch. Failures can leave in-memory updates in place."""
    for name, value in (("epoch", epoch), ("global_step", global_step)):
        if type(value) is not int:
            raise TypeError(f"{name} must be an int")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
    _check_split_inputs(loss_spec, device)
    telemetry = _observer_options(loader, "train", observer)
    _check_max_grad_norm(max_grad_norm)
    validate_optimizer_parameters(model, optimizer)
    _check_model_parameters(model, "Before train epoch")
    _check_optimizer_groups(optimizer, "Before train epoch")
    model.train()
    process_batch = partial(_train_batch, model=model, optimizer=optimizer, loss_spec=loss_spec,
                            max_grad_norm=max_grad_norm, observed=observer is not None)
    train, norms = _run_pass(loader.train_epoch(epoch), "train", loss_spec, process_batch,
                             epoch=epoch, global_step=global_step, **telemetry)
    steps = len(norms)
    return EpochResult(epoch, global_step, global_step + steps, steps, train,
                       norms[-1], math.fsum(norms) / steps, max(norms))


def _named_model_state(model):
    return {
        **{("parameter", name): value for name, value in model.named_parameters(remove_duplicate=False)},
        **{("buffer", name): value for name, value in model.named_buffers(remove_duplicate=False)},
    }


def _snapshot_model_state(model):
    snapshot = {}
    for (kind, name), value in _named_model_state(model).items():
        if kind == "buffer" and (value.is_floating_point() or value.is_complex()):
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Before validation: buffer {name} must be finite")
        snapshot[kind, name] = value.detach().clone()
    return snapshot


def _check_model_state_unchanged(model, snapshot):
    current = _named_model_state(model)
    if current.keys() != snapshot.keys():
        raise ValueError("After validation: parameter or buffer names changed")
    for (kind, name), before in snapshot.items():
        after = current[kind, name]
        if ((before.shape, before.dtype, before.device, before.layout)
                != (after.shape, after.dtype, after.device, after.layout)
                or not torch.equal(before, after)):
            raise ValueError(f"After validation: {kind} {name} changed")


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: TrainingLoaders,
    loss_spec: LossSpec,
    device: torch.device,
    *,
    observer: BatchObserver | None = None,
) -> SplitResult:
    """Evaluate the authenticated validation split and leave the model in eval mode."""
    _check_split_inputs(loss_spec, device)
    telemetry = _observer_options(loader, "validation", observer)
    _check_model_parameters(model, "Before validation")
    model.eval()
    snapshot = _snapshot_model_state(model)
    process_batch = partial(_evaluate_batch, model=model, loss_spec=loss_spec)
    result, _ = _run_pass(loader.validation_epoch(), "validation", loss_spec, process_batch, **telemetry)
    _check_model_state_unchanged(model, snapshot)
    return result
