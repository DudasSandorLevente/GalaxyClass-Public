"""Synthetic-only checks for the documentation renderer."""
from io import BytesIO
from inspect import signature

import cv2
import numpy as np
from PIL import Image
import pytest

from scripts import render_pipeline as demo


def test_synthetic_image_and_profile():
    rgb = demo.synthetic_rgb()
    assert rgb.shape == (256, 256, 3) and rgb.dtype == np.uint8
    assert 0 <= rgb.min() < rgb.max() <= 255
    np.testing.assert_array_equal(rgb, demo.synthetic_rgb())
    defaults = signature(demo.builder.build_galaxy_graph).parameters
    assert demo.GRAPH_PARAMS == dict(neuron_count=80, blur=5, bottom=50,
                                     top=255, window_half_size=4, density_window=4)
    assert all(defaults[k].default == v for k, v in demo.GRAPH_PARAMS.items())


@pytest.fixture(scope="module")
def states():
    return demo.generate()


def test_repeat_and_builder_parity(states, monkeypatch):
    # Both generate calls also compare the graph with a fresh public builder run.
    seen = []
    original = demo.NeuralGas.NeuralGas.fit

    def observe(self, data, *args, **kwargs):
        seen.append(data.copy())
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(demo.NeuralGas.NeuralGas, "fit", observe)
    repeated = demo.generate()
    assert len(seen) == 2
    for points in seen:
        np.testing.assert_array_equal(points, states["points"], strict=True)
    for name in states:
        np.testing.assert_array_equal(states[name], repeated[name], strict=True)
    gray = cv2.cvtColor(states["rgb"], cv2.COLOR_RGB2GRAY)
    normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    np.testing.assert_array_equal(states["gray"], gray)
    np.testing.assert_array_equal(states["gaussian"], cv2.GaussianBlur(normalized, (5, 5), 5))


def test_geometry_and_graph(states):
    a = states
    assert a["weights"].shape == (80, 2)
    assert len(a["points"]) == np.count_nonzero(a["mask"]) > 1
    assert np.all(np.abs(a["points"] - np.argwhere(a["mask"])) <= 1)
    raw = demo.pairs(a["links"])
    keep = np.unique(raw)
    np.testing.assert_array_equal(a["clean"], a["weights"][keep])
    np.testing.assert_array_equal(a["edges"], a["links"][np.ix_(keep, keep)])
    x, edge = a["x"], a["edge_index"]
    assert x.shape == (len(keep), 3) and x.dtype == np.float32
    assert np.isfinite(x).all() and (x >= 0).all() and (x[:, :2] < 1).all()
    np.testing.assert_array_equal(x[:, :2], (a["clean"][:, ::-1] / 256).astype("float32"))
    np.testing.assert_array_equal(x[:, 2], a["density"][:, 2].astype("float32"))
    assert edge.dtype == np.int64 and edge.shape == (2, 2 * len(raw))
    assert set(edge.ravel()) == set(range(len(x)))
    expected = demo.pairs(a["edges"])
    assert set(map(tuple, edge.T)) == set(map(tuple, np.vstack([expected, expected[:, ::-1]])))


def test_png_and_exclusive_output(states, monkeypatch, tmp_path):
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    folder = tmp_path / ".venv"
    folder.mkdir()
    path = folder / "pipeline.png"
    data = demo.render(states)
    with Image.open(BytesIO(data)) as image:
        assert image.size == (2400, 1400) and image.format == "PNG"
        image.verify()
    demo.save(path, data)
    with pytest.raises(FileExistsError):
        demo.save(path, b"replacement")
    assert path.read_bytes() == data
    for bad in [tmp_path / "outside.png", folder / "wrong.jpg", folder / ".." / "escape.png"]:
        with pytest.raises(ValueError):
            demo.save(bad, data)
        assert not bad.exists()
    with pytest.raises(FileNotFoundError):
        demo.save(folder / "missing" / "example.png", data)
