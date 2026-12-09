"""Opt-in in-memory comparisons using the production failure batch and Git baseline."""

import hashlib
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from source.DataHandler import DataHandler
from source.DatasetQuality import constant_rgb_value
from source.DatasetSplits import load_dataset_splits
from source.GalaxyGraphBuilder import InsufficientPointSampleError, _sample_graph_points
from source.NeuralGas import NeuralGasEpoch
from test_robust_sampling import assert_same_graphs, baseline_builder


def test_production_sampling_compatibility(monkeypatch, baseline_builder):
    root = Path(__file__).resolve().parents[1]
    data = (root / "Cache/splits/dataset_splits.npz").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "bb5659dca33e18281273e19cf022a4434d155458d281aa1fd5c9a9de7c44c375"
    splits = load_dataset_splits(BytesIO(data), dataset_size=17736)
    ids = splits["train_indices"][7625:7650]
    assert ids.tolist() == [
        16271, 4585, 10752, 12095, 4066, 12611, 13083, 9727, 2684, 12659,
        8680, 6291, 11189, 16328, 16524, 750, 2591, 1681, 7939, 4743,
        3035, 1007, 1824, 14430, 17670,
    ]
    with DataHandler(root / "Galaxy") as handler:
        active = ids != 12659
        images, labels, *_ = handler.selectByIndices(ids[active])
        rejected, rejected_labels, *_ = handler.selectByIndices([12659, 11492, 15422])
        assert rejected_labels.tolist() == [7, 6, 8]
        assert all(constant_rgb_value(image) == (32, 32, 32) for image in rejected)
        assert all(constant_rgb_value(image) is None for image in images)
        handler.check_source_unchanged()
    params = dict(neuron_count=80, blur=5, bottom=50, top=255, window_half_size=4, density_window=4)
    assert_same_graphs(monkeypatch, baseline_builder, images, labels,
                       splits["train_metadata"][7625:7650][active], params)
    print("Production comparison: 24 exact point/RNG/graph results, three constants excluded")
    _measure_sampling(images[0])


def _measure_sampling(image):
    """Report paired medians on one prepared image, without timing training."""
    epoch = NeuralGasEpoch(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    epoch.preparedImages(5, 50, 255)
    process = epoch._NeuralGasEpoch__process

    class ControlledDraws:
        def __init__(self, failures):
            self.failures = failures
            self.generator = np.random.default_rng(813)

        def random(self, shape):
            if self.failures:
                self.failures -= 1
                return np.ones(shape)
            return self.generator.random(shape)

        def uniform(self, low, high, size):
            return self.generator.uniform(low, high, size)

    def original():
        return epoch.collectData(epoch.selectData(window=4))

    def modified():
        return _sample_graph_points(epoch, 4)

    def exhausted():
        try:
            modified()
        except InsufficientPointSampleError:
            return
        raise AssertionError("Expected exhausted sample budget")

    cases = {"original": (original, 0), "modified": (modified, 0),
             "one_retry": (modified, 1), "exhausted": (exhausted, 3)}
    timings = {name: [] for name in cases}
    for i in range(33):
        items = tuple(cases.items())
        for name, (operation, failures) in (items if i % 2 == 0 else reversed(items)):
            process._rng = ControlledDraws(failures)
            start = perf_counter()
            operation()
            if i:
                timings[name].append((perf_counter() - start) * 1000)
    print("Sampling ms, medians of 32:", {name: median(values) for name, values in timings.items()})
    print("Paired modified-minus-original ms:",
          median(new - old for new, old in zip(timings["modified"], timings["original"], strict=True)))
    points = original()
    start = perf_counter()
    for _ in range(10000):
        assert np.isfinite(points).all() and len(points) >= 2 and np.any(points[1:] != points[0])
    print("Numeric/geometry guard alone, mean microseconds:", (perf_counter() - start) * 100)
