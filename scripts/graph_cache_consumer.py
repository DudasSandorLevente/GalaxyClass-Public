"""Read-only integration probes for the actual graph cache consumers."""

import hashlib
from itertools import islice
import re
from time import perf_counter

from scripts import graph_cache_audit as audit
from scripts.graph_cache_integrity import strict_equal
from scripts.graph_cache_migration import _verify_preserved_fields
from source.GraphDiagnostics import failure_context


SEED = 42
EPOCHS = (0, 1)
LOADER_SIZE = 4
MODEL_CONFIG = dict(node_features=3, metadata_features=4, hidden_channels=64, num_classes=10)


def sample_positions(size, batch_size, split, spans):
    starts = {batch_size, ((size - 1) // batch_size) * batch_size}
    for span in spans:
        if span["split"] == split:
            starts.update((span["first_batch"] * batch_size, (span["last_batch"] + 1) * batch_size))
    positions = {0, size // 2, size - 1}
    for start in starts:
        positions.update((start - 1, start))
    return sorted(position for position in positions if 0 <= position < size)


def cache_state(dataset):
    return [dataset.cache_load_count, dataset.cache_hit_count, list(dataset.cached_batch_ids)]


def _check_state(dataset, expected):
    actual = cache_state(dataset)
    audit.require(actual == expected, "lazy_cache_state", expected, actual)


def _same_graph(expected, actual, *, collated=False):
    import torch

    if collated:
        # PyG unbatching may return strided views of the collated tensors.
        expected, actual = expected.clone().contiguous(), actual.clone().contiguous()
    try:
        _verify_preserved_fields([expected], [actual])
    except ValueError as error:
        error.invariant = "consumer_preserved_fields"
        error.expected = "exact non-metadata graph fields"
        error.actual = str(error)
        raise
    audit.require(expected.num_nodes == actual.num_nodes, "lazy_node_count", expected.num_nodes, actual.num_nodes)
    equal = (actual.metadata.dtype == expected.metadata.dtype and actual.metadata.shape == expected.metadata.shape
             and torch.equal(expected.metadata.contiguous().view(torch.uint8),
                             actual.metadata.contiguous().view(torch.uint8)))
    audit.require(equal, "lazy_metadata", expected.metadata.tolist(), actual.metadata.tolist())


def _spans(inputs):
    ref = inputs["references"]
    return () if "profile" in ref else ref["historical"]["migrated_ranges"]


def _authenticated_loader(paths, inputs, split):
    cfg = inputs["configs"][split]
    indices, rows = inputs["active"][split]
    entries = inputs["cache"]["ledger"]["batches"]

    def validate(_, graph, label, row):
        audit._graph_values(graph, label, row, cfg["graph_params"]["neuron_count"])

    def load(batch_id):
        key = f"{split}/batch_{batch_id:05d}.pt"
        record = entries[key]["record"]
        start = batch_id * cfg["batch_size"]
        section = slice(start, start + record["graph_count"])
        return audit._verified_batch(paths.cache_dir, key, record, cfg, inputs["labels"][indices[section]],
                                     rows[section], validate if "profile" in inputs["references"] else None)
    return load


def _reference_graphs(paths, inputs, split):
    cfg = inputs["configs"][split]
    load = _authenticated_loader(paths, inputs, split)
    loaded_id, graphs = None, None

    def reference(position):
        nonlocal loaded_id, graphs
        batch_id, offset = divmod(position, cfg["batch_size"])
        if batch_id != loaded_id:
            graphs = None
            graphs = load(batch_id)
            loaded_id = batch_id
        return graphs[offset]

    return reference


def _lazy_transitions(size, batch_size, positions):
    sequence = [0, 0]
    if min(size, batch_size) > 1:
        sequence.append(1)
    if size > batch_size:
        sequence.extend((batch_size, 0))
    loads = hits = 0
    current = None
    for position in [*sequence, *positions]:
        batch_id, offset = divmod(position, batch_size)
        if current == batch_id:
            hits += 1
        else:
            loads += 1
            current = batch_id
        yield dict(position=position, batch_id=batch_id, batch_offset=offset,
                   loads=loads, hits=hits, cached_batch_ids=[batch_id])


def probe_lazy(dataset, reference, positions, *, indices=None):
    """Check every cache transition and all selected graph contents."""
    batch_size = dataset.batch_size
    size = len(dataset)
    _check_state(dataset, [0, 0, []])
    transitions = list(_lazy_transitions(size, batch_size, positions))
    for row in transitions:
        position = row["position"]
        with failure_context("consumer_integration", batch_index=row["batch_id"], batch_position=row["batch_offset"],
                             split_position=position, hdf5_index=None if indices is None else int(indices[position])):
            _same_graph(reference(position), dataset[position])
            _check_state(dataset, [row["loads"], row["hits"], row["cached_batch_ids"]])
    return dict(initialization="PASS", initial_cache=[0, 0, []], positions=positions,
                eviction="PASS" if size > batch_size else "NOT_AVAILABLE",
                same_batch_distinct="PASS" if min(size, batch_size) > 1 else "NOT_AVAILABLE",
                transitions=transitions)


def _sampler_order(sampler, size, batch_size):
    seen = bytearray(size)
    visited_batches = set()
    previous = None
    count = 0
    digest = hashlib.sha256()
    for position in sampler:
        audit.require(type(position) is int and 0 <= position < size, "sampler_index", f"0..{size-1}", position)
        audit.require(not seen[position], "sampler_duplicate", False, bool(seen[position]))
        seen[position] = 1
        batch_id = position // batch_size
        if batch_id != previous:
            audit.require(batch_id not in visited_batches, "sampler_batch_grouping", False, batch_id)
            visited_batches.add(batch_id)
            previous = batch_id
        digest.update(position.to_bytes(8, "little"))
        count += 1
    audit.require(count == size, "sampler_coverage", size, count)
    return digest.hexdigest()


def probe_sampler(dataset, sampler):
    size = len(dataset)
    before = cache_state(dataset)
    audit.require(len(sampler) == size, "sampler_length", size, len(sampler))
    orders = {}
    for epoch in EPOCHS:
        sampler.set_epoch(epoch)
        audit.require(sampler.epoch == epoch, "sampler_epoch", epoch, sampler.epoch)
        digest = _sampler_order(sampler, size, dataset.batch_size)
        repeated = _sampler_order(sampler, size, dataset.batch_size)
        audit.require(digest == repeated, "sampler_reproducibility", digest, repeated)
        orders[str(epoch)] = digest
    _check_state(dataset, before)
    return dict(seed=SEED, epochs=list(EPOCHS), checked_indices_per_epoch=size,
                order_sha256=orders, cache_unchanged=True)


def check_pyg_batch(batch, expected):
    import torch

    count = len(expected)
    lengths = torch.tensor([graph.num_nodes for graph in expected], dtype=torch.long)
    ptr = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
    nodes = int(ptr[-1])
    audit.require(batch.num_graphs == count, "loader_graph_count", count, batch.num_graphs)
    expected_batch = torch.repeat_interleave(torch.arange(count), lengths)
    edges = torch.cat([graph.edge_index + ptr[index] for index, graph in enumerate(expected)], dim=1)
    attributes = {
        "ptr": ptr, "batch": expected_batch, "x": torch.cat([graph.x for graph in expected]),
        "edge_index": edges, "y": torch.cat([graph.y for graph in expected]),
        "metadata": torch.cat([graph.metadata for graph in expected]),
    }
    audit.require(nodes == batch.num_nodes, "loader_node_count", nodes, batch.num_nodes)
    for name, reference in attributes.items():
        value = getattr(batch, name, None)
        valid = (isinstance(value, torch.Tensor) and value.device.type == "cpu"
                 and value.dtype == reference.dtype and value.shape == reference.shape
                 and bool(torch.isfinite(value).all()) and torch.equal(value, reference))
        audit.require(valid, f"loader_{name}", [list(reference.shape), str(reference.dtype), "exact CPU values"],
                      [list(value.shape), str(value.dtype)] if isinstance(value, torch.Tensor) else None)
    for reference, graph in zip(expected, batch.to_data_list(), strict=True):
        _same_graph(reference, graph, collated=True)


def _model_state(model):
    return {f"{kind}.{name}": tensor.detach().clone()
            for kind, tensors in (("parameter", model.named_parameters()), ("buffer", model.named_buffers()))
            for name, tensor in tensors}


def check_forward(model, baseline, batch):
    import torch

    with torch.no_grad():
        output = model(batch, batch.metadata)
    size = [batch.num_graphs, MODEL_CONFIG["num_classes"]]
    valid = (isinstance(output, torch.Tensor) and list(output.shape) == size and output.is_floating_point()
             and output.device.type == "cpu" and not output.requires_grad and output.grad_fn is None)
    audit.require(valid, "model_output", [size, "floating CPU, no gradients"],
                  list(output.shape) if isinstance(output, torch.Tensor) else type(output).__name__)
    audit.require(bool(torch.isfinite(output).all()), "model_finite", True, False)
    state = _model_state(model)
    unchanged = state.keys() == baseline.keys() and all(
        state[name].shape == value.shape and state[name].dtype == value.dtype
        and state[name].device == value.device and torch.equal(state[name], value)
        for name, value in baseline.items()
    )
    audit.require(unchanged, "model_state", True, False)
    return size


def probe_consumers(paths, inputs, sample_rss):
    """Run all mandatory consumer probes on the already audited, locked inputs."""
    import torch
    from torch_geometric.loader import DataLoader
    from source.BatchAwareSampler import BatchAwareSampler
    from source.CachedGalaxyDataset import CachedGalaxyDataset
    from source.GalaxyGNN import GalaxyGNN

    start = perf_counter()
    global_rng = torch.random.get_rng_state()
    results = {}
    with failure_context("consumer_integration"), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(SEED)
        model = GalaxyGNN(**MODEL_CONFIG).cpu().eval()
        baseline = _model_state(model)
        for split, cfg in inputs["configs"].items():
            with failure_context("consumer_integration", split=split):
                options = {}
                if "profile" in inputs["references"]:
                    options = dict(batch_loader=_authenticated_loader(paths, inputs, split), copy_samples=True)
                dataset = CachedGalaxyDataset(paths.cache_dir / split, max_cached_batches=1,
                                              expected_fingerprint=cfg["fingerprint"], **options)
                size, batch_size = cfg["galaxy_count"], cfg["batch_size"]
                audit.require(len(dataset) == size and dataset.batch_size == batch_size
                              and dataset.batch_count == (size + batch_size - 1) // batch_size
                              and strict_equal(dataset._config, cfg),
                              "lazy_config", cfg, dataset._config)
                positions = sample_positions(size, batch_size, split, _spans(inputs))
                reference = _reference_graphs(paths, inputs, split)
                lazy = probe_lazy(dataset, reference, positions, indices=inputs["active"][split][0])
                sampler = BatchAwareSampler(dataset, seed=SEED)
                sampler_result = probe_sampler(dataset, sampler)
                sampler.set_epoch(0)
                loader = DataLoader(dataset, batch_size=LOADER_SIZE, sampler=sampler, shuffle=False,
                                    drop_last=False, num_workers=0, generator=torch.Generator().manual_seed(SEED))
                count = min(2, (size + LOADER_SIZE - 1) // LOADER_SIZE)
                structural = split == "test" and "profile" in inputs["references"]
                sizes, shapes = [], []
                indices = iter(sampler)
                for batch in islice(loader, count):
                    positions = list(islice(indices, LOADER_SIZE))
                    expected = [reference(position) for position in positions]
                    check_pyg_batch(batch, expected)
                    sizes.append(batch.num_graphs)
                    if not structural:
                        shapes.append(check_forward(model, baseline, batch))
                    sample_rss()
                    del expected, batch
                audit.require(len(sizes) == count, "loader_batches", count, len(sizes))
                results[split] = dict(lazy=lazy, sampler=sampler_result, cache_final=cache_state(dataset),
                                      loader=dict(batch_size=LOADER_SIZE, num_workers=0,
                                                  batches=count, graphs=sum(sizes)),
                                      model=({"forward": "EVALUATOR_ONLY"} if structural else
                                             dict(config=dict(MODEL_CONFIG), seed=SEED, device="cpu",
                                                  shapes=shapes, finite=True, state_unchanged=True)))
                del reference, dataset, loader, sampler
    preserved = torch.equal(global_rng, torch.random.get_rng_state())
    audit.require(preserved, "consumer_rng", True, False)
    for result in results.values():
        result["model"]["rng_unchanged"] = True
    return results, perf_counter() - start


def validate_consumer_result(results, inputs):
    """Reject missing or incomplete mandatory evidence before setting PASS."""
    audit.require(isinstance(results, dict) and results.keys() == inputs["configs"].keys(),
                  "consumer_splits", sorted(inputs["configs"]), sorted(results) if isinstance(results, dict) else None)
    for split, config in inputs["configs"].items():
        result = results[split]
        with failure_context("consumer_integration", split=split):
            try:
                lazy, sampler, loader, model = (result[key] for key in ("lazy", "sampler", "loader", "model"))
                size, batch_size = config["galaxy_count"], config["batch_size"]
                positions = sample_positions(size, batch_size, split, _spans(inputs))
                shapes = [[min(LOADER_SIZE, size - start), 10] for start in range(0, min(size, 2 * LOADER_SIZE), LOADER_SIZE)]
                final_loads, final_hits, cached = result["cache_final"]
                if split == "test" and "profile" in inputs["references"]:
                    model_ok = strict_equal(model, {"forward": "EVALUATOR_ONLY", "rng_unchanged": True})
                else:
                    model_ok = (model["config"] == MODEL_CONFIG and model["shapes"] == shapes
                                and model["seed"] == SEED and model["device"] == "cpu"
                                and all(model[key] is True for key in ("finite", "state_unchanged", "rng_unchanged")))
                valid = (lazy["initialization"] == "PASS" and lazy["initial_cache"] == [0, 0, []]
                         and lazy["positions"] == positions
                         and strict_equal(lazy["transitions"], list(_lazy_transitions(size, batch_size, positions)))
                         and lazy["eviction"] == ("PASS" if size > batch_size else "NOT_AVAILABLE")
                         and lazy["same_batch_distinct"] == ("PASS" if min(size, batch_size) > 1 else "NOT_AVAILABLE")
                         and sampler["checked_indices_per_epoch"] == size and sampler["epochs"] == list(EPOCHS)
                         and sampler["seed"] == SEED and sampler["cache_unchanged"] is True
                         and set(sampler["order_sha256"]) == {str(epoch) for epoch in EPOCHS}
                         and all(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
                                 for digest in sampler["order_sha256"].values())
                         and loader["batch_size"] == LOADER_SIZE and loader["num_workers"] == 0
                         and loader["batches"] == len(shapes) and loader["graphs"] == sum(x[0] for x in shapes)
                         and type(final_loads) is int and final_loads >= lazy["transitions"][-1]["loads"]
                         and type(final_hits) is int and final_hits >= lazy["transitions"][-1]["hits"]
                         and final_loads + final_hits == len(lazy["transitions"]) + loader["graphs"]
                         and len(cached) == 1 and type(cached[0]) is int and 0 <= cached[0] <= (size - 1) // batch_size
                         and model_ok)
            except (TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
                raise audit.AuditError("consumer_evidence", "complete result", split) from error
            audit.require(valid, "consumer_evidence", "complete result", split)
