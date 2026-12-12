import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from source import GalaxyGraphBuilder as builder
from source.DatasetQuality import constant_rgb_value
from source.ImageProcess import ImageProcess
from source.NeuralGas import NeuralGasEpoch


# Parent tree of the bounded-retry change, before _sample_graph_points.
_BASE = "cc4dd0350017f8541182f45c05897a57fe69bbb4"
_PAIR = np.array([[2.0, 3.0], [4.0, 3.0]])
_SINGLE = _PAIR[:1]
_EMPTY = _PAIR[:0]
_REPEATED = np.repeat(_SINGLE, 4, axis=0)


@pytest.fixture
def baseline_builder():
    root = Path(__file__).resolve().parents[1]
    path = "Source/GalaxyGraphBuilder.py"
    code = subprocess.check_output(["git", "cat-file", "blob", _BASE], cwd=root)
    namespace = {"__name__": "baseline_galaxy_graph_builder"}
    exec(compile(re.sub(rb"(?m)^(from|import) Source(?=[. ])", rb"\1 source", code), f"{_BASE}:{path}", "exec"), namespace)
    return namespace["build_galaxy_graph"]


class TracedRng:
    def __init__(self, generator):
        self.generator = generator
        self.calls = []

    def random(self, size):
        self.calls.append(("random", size))
        return self.generator.random(size)

    def uniform(self, low, high, size):
        self.calls.append(("uniform", size))
        return self.generator.uniform(low, high, size)

    def shuffle(self, array):
        self.calls.append(("shuffle", array.shape))
        self.generator.shuffle(array)


def assert_same_graphs(monkeypatch, baseline, images, labels, metadata, params):
    """Compare both local RNGs and the actual points received by Neural Gas."""
    default_rng = np.random.default_rng
    original_run = NeuralGasEpoch.runEpoch
    outputs = []
    for build in (baseline, builder.build_galaxy_graph):
        generators, inputs = [], []

        def seeded(seed=None):
            assert seed is None
            rng = TracedRng(default_rng(800 + len(generators)))
            generators.append(rng)
            return rng

        def observe(epoch, params, collection, PlotFlag=False):
            inputs.append(collection.copy())
            return original_run(epoch, params, collection, PlotFlag)

        torch_state = torch.get_rng_state()
        with monkeypatch.context() as patch:
            patch.setattr(np.random, "default_rng", seeded)
            patch.setattr(NeuralGasEpoch, "runEpoch", observe)
            graphs = [build(im, row, label, **params)
                      for im, row, label in zip(images, metadata, labels, strict=True)]
        assert torch.equal(torch_state, torch.get_rng_state())
        assert len(generators) == 2 * len(images)
        for rng in generators[::2]:
            assert [call for call, _ in rng.calls] == ["random", "uniform"]
        for rng in generators[1::2]:
            assert [call for call, _ in rng.calls] == ["shuffle", "uniform"]
        outputs.append((graphs, inputs, [(rng.calls, rng.generator.bit_generator.state)
                                         for rng in generators]))
    original, modified = outputs
    assert original[2] == modified[2]
    for old, new in zip(original[1], modified[1], strict=True):
        assert len(old) >= 2 and np.any(old[1:] != old[0])
        np.testing.assert_array_equal(old, new, strict=True)
    for graphs in (original[0], modified[0]):
        for graph, label, row in zip(graphs, labels, metadata, strict=True):
            assert graph.x.dtype == torch.float32 and graph.x.shape == (graph.num_nodes, 3)
            assert 0 < graph.num_nodes <= params["neuron_count"]
            assert torch.isfinite(graph.x).all() and ((0 <= graph.x[:, :2]) & (graph.x[:, :2] <= 1)).all()
            assert graph.edge_index.dtype == torch.long and graph.edge_index.shape[0] == 2
            edges = set(map(tuple, graph.edge_index.T.tolist()))
            assert edges and len(edges) == graph.edge_index.shape[1]
            assert {left for left, _ in edges} == set(range(graph.num_nodes))
            assert all(left != right and (right, left) in edges for left, right in edges)
            assert graph.y.dtype == torch.long and graph.y.tolist() == [int(label)]
            np.testing.assert_array_equal(graph.metadata.numpy(), row[None], strict=True)
    for old, new in zip(original[0], modified[0], strict=True):
        for field in ("x", "edge_index", "y", "metadata"):
            assert torch.equal(old[field], new[field]), field


def test_git_baseline_matches_multiple_normal_graphs(monkeypatch, baseline_builder):
    gray = np.zeros((40, 40), dtype=np.uint8)
    gray[6:18, 6:19] = 210
    gray[22:35, 23:35] = 240
    images = [np.repeat(im[..., None], 3, axis=2) for im in (gray, gray.T)]
    assert_same_graphs(monkeypatch, baseline_builder, images, [0, 1],
                       np.arange(8, dtype=np.float32).reshape(2, 4), {"neuron_count": 8})


class SampleSequence:
    def __init__(self, samples):
        self.samples = iter(samples)
        self.windows = []
        self.selections = []

    def selectData(self, window):
        self.windows.append(window)
        selection = object()
        self.selections.append(selection)
        return selection

    def collectData(self, selection):
        assert selection is self.selections[-1]
        return next(self.samples)


@pytest.mark.parametrize("samples", [
    [_PAIR], [_EMPTY, _PAIR], [_SINGLE, _PAIR],
    [_REPEATED, _EMPTY, _PAIR], [_EMPTY, _SINGLE, _PAIR],
])
def test_returns_first_geometrically_usable_sample(samples):
    epoch = SampleSequence(samples)
    selection, points = builder._sample_graph_points(epoch, 4)
    assert epoch.windows == [4] * len(samples)
    assert selection is epoch.selections[-1] and points is _PAIR


def test_identical_rows_are_allowed_when_another_coordinate_is_distinct():
    points = np.vstack((_REPEATED, _PAIR[1]))
    epoch = SampleSequence([points])
    assert builder._sample_graph_points(epoch, 4)[1] is points


def test_exhaustion_reports_counts_and_stops():
    epoch = SampleSequence([_EMPTY, _SINGLE, _REPEATED])
    with pytest.raises(builder.InsufficientPointSampleError, match=r"two distinct.*3 attempts.*\[0, 1, 4\]"):
        builder._sample_graph_points(epoch, 4)
    assert epoch.windows == [4, 4, 4]


@pytest.mark.parametrize("bad", [None, np.zeros((2, 3)), np.full((2, 2), np.nan),
                                 np.zeros((2, 2), dtype=bool)])
def test_invalid_point_sample_is_not_retried(bad):
    epoch = SampleSequence([bad])
    with pytest.raises(ValueError, match="finite numeric point sample") as error:
        builder._sample_graph_points(epoch, 4)
    assert type(error.value) is ValueError
    assert epoch.windows == [4]


def test_unrelated_selection_error_propagates_unchanged(monkeypatch):
    error = ValueError("preprocessing contract")
    epoch = SampleSequence([])

    def fail(window):
        raise error

    monkeypatch.setattr(epoch, "selectData", fail)
    with pytest.raises(ValueError) as actual:
        builder._sample_graph_points(epoch, 4)
    assert actual.value is error


def test_invalid_image_format_propagates():
    with pytest.raises(cv2.error):
        builder.build_galaxy_graph(np.zeros((20, 20)), np.zeros(4), 0)


@pytest.mark.parametrize("kind", ["constant", "dim", "sparse", "bright", "separated"])
def test_real_preprocessing_and_selection_reuse_probability_model(monkeypatch, kind):
    gray = np.full((40, 40), 32, dtype=np.uint8)
    if kind == "dim":
        gray[8:23, 8:23] = 33
    if kind in ("sparse", "bright", "separated"):
        gray[8:23, 8:23] = 230
    if kind == "bright":
        gray[:, 22:] = 255
    if kind == "separated":
        gray[25:36, 25:36] = 230
    rgb = np.repeat(gray[..., None], 3, axis=2)
    assert (constant_rgb_value(rgb) is not None) == (kind == "constant")

    draws = []
    prepared = []
    original_select = ImageProcess.selectData

    class ControlledRng:
        def random(self, shape):
            draw = np.ones(shape)
            if len(draws) and kind != "constant":
                draw[draw.shape[0] // 2 - 1, draw.shape[1] // 2 - 1:draw.shape[1] // 2 + 1] = 0
            draws.append(draw)
            return draw

        def uniform(self, low, high, size):
            return np.zeros(size)

    def select(process, clahed, window):
        prepared.append(clahed)
        return original_select(process, clahed, window)

    epoch = NeuralGasEpoch(gray)
    epoch.preparedImages(5, 50, 255)
    epoch._NeuralGasEpoch__process._rng = ControlledRng()
    monkeypatch.setattr(ImageProcess, "selectData", select)
    if kind == "constant":
        with pytest.raises(builder.InsufficientPointSampleError, match=r"\[0, 0, 0\]"):
            builder._sample_graph_points(epoch, 4)
        assert len(draws) == 3
    else:
        mask, points = builder._sample_graph_points(epoch, 4)
        assert len(draws) == len(points) == np.count_nonzero(mask) == 2
    assert all(image is prepared[0] for image in prepared)


def test_only_accepted_sample_reaches_neural_gas(monkeypatch):
    samples = iter([_EMPTY, _SINGLE, _PAIR])
    trained = []
    original_run = NeuralGasEpoch.runEpoch
    monkeypatch.setattr(NeuralGasEpoch, "collectData", lambda *_: next(samples))

    def observe(epoch, params, collection, PlotFlag=False):
        trained.append(collection)
        return original_run(epoch, params, collection, PlotFlag)

    monkeypatch.setattr(NeuralGasEpoch, "runEpoch", observe)
    graph = builder.build_galaxy_graph(np.zeros((20, 20, 3), dtype=np.uint8),
                                       np.zeros(4), 0, neuron_count=2)
    assert len(trained) == 1 and trained[0] is _PAIR and graph.num_nodes == 2


def test_exhaustion_does_not_train_skip_or_publish_batch(monkeypatch, tmp_path):
    class Handler:
        def get_source_sha256(self):
            return "a" * 64

        def check_source_unchanged(self):
            pass

        def selectByIndices(self, indices):
            return np.zeros((2, 20, 20, 3), dtype=np.uint8), [0, 1]

    calls = []

    def empty(*args):
        calls.append(1)
        return _EMPTY

    monkeypatch.setattr(NeuralGasEpoch, "collectData", empty)
    monkeypatch.setattr(NeuralGasEpoch, "runEpoch", lambda *args, **kwargs: pytest.fail("unexpected fit"))
    with pytest.raises(builder.InsufficientPointSampleError):
        builder.build_and_cache_dataset(Handler(), np.array([0, 1]), np.zeros((2, 4)),
                                        tmp_path, batch_size=2)
    assert calls == [1, 1, 1]
    assert {item.name for item in tmp_path.iterdir()} == {"config.json"}
