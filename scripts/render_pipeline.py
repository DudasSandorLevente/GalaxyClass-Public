"""Render the synthetic quality_v1 example offline.

Run in a dedicated process (temporary module bindings are not thread safe):
python -B scripts/render_pipeline.py --output .venv/example/galaxy-pipeline.png
Create the output directory first. Only new PNGs below .venv are accepted.
"""
import argparse
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from scripts.build_graph_cache import GRAPH_PARAMS
from source import GalaxyGraphBuilder as builder
from source import ImageProcess, NeuralGas

SIZE = 256
RGB_SEED, SAMPLE_SEED, GAS_SEED = 60820, 60821, 60822


def synthetic_rgb():
    """Illustration only. Two log arms, exponential disk and Gaussian nucleus.

    Pixel units, axis ratio 0.80, rotation 0.48 rad. Intensities are additive
    RGB values with a seeded Gaussian sky and small correlated arm fluctuations.
    """
    rng = np.random.default_rng(RGB_SEED)
    y, x = np.indices((SIZE, SIZE)) - (SIZE - 1) / 2
    c, s = np.cos(0.48), np.sin(0.48)
    u, v = c*x - s*y, (s*x + c*y) / 0.80
    r = np.hypot(u, v)
    phase = np.arctan2(v, u) - 2.45*np.log1p(r / 12) + 0.55
    arms = np.exp(-0.5 * (np.sin(phase) * r / (6 + 0.045*r))**2)
    texture = cv2.GaussianBlur(rng.normal(size=r.shape), (7, 7), 1.4)
    light = arms * np.exp(-r / 190 - (r / 105)**6) * (1 + 0.45*texture)
    disk = np.exp(-r / 34)
    core = np.exp(-0.5 * (r / 13)**2)
    rgb = (np.array([6, 10, 19]) + rng.normal(0, 3, (*r.shape, 3))
           + disk[..., None] * [110, 82, 61]
           + light[..., None] * [104, 151, 214]
           + core[..., None] * [193, 124, 54])
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


@contextmanager
def seeded_epoch():
    """Inject fresh RNGs through existing constructors, including for the oracle."""
    with patch.object(NeuralGas, "ImageProcess",
                      partial(ImageProcess.ImageProcess, random_state=SAMPLE_SEED)), \
         patch.object(NeuralGas, "NeuralGas",
                      partial(NeuralGas.NeuralGas, random_state=GAS_SEED)):
        yield


class BlurRecorder:
    """Observe only ImageProcess's OpenCV calls without altering their results."""
    def __init__(self):
        self.first = None

    def __getattr__(self, name):
        return getattr(cv2, name)

    def GaussianBlur(self, *args, **kwargs):
        result = cv2.GaussianBlur(*args, **kwargs)
        if self.first is None:
            self.first = result.copy()
        return result


def generate():
    """Expose the stages of one run, then verify against an independent builder run."""
    p = GRAPH_PARAMS
    rgb = synthetic_rgb()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    recorder = BlurRecorder()
    with seeded_epoch(), patch.object(ImageProcess, "cv2", recorder):
        epoch = NeuralGas.NeuralGasEpoch(gray)
        filtered, clahe = epoch.preparedImages(p["blur"], p["bottom"], p["top"])
        mask, points = builder._sample_graph_points(epoch, p["window_half_size"])
        params = builder.create_neural_gas_params(neuron_count=p["neuron_count"])
        weights, links = epoch.runEpoch(params, points, PlotFlag=False)
    clean, edges = builder.remove_isolated_nodes(weights, links)
    density = epoch.calculateDensity(mask, clean, p["density_window"])
    # Required placeholders only. No classifier, predictions or real metadata.
    metadata = np.zeros(4, dtype=np.float32)
    graph = builder.create_pyg_graph(clean, edges, density, gray.shape, metadata, 0)
    with seeded_epoch():
        reference = builder.build_galaxy_graph(rgb, metadata, 0, **p)
    for field in ("x", "edge_index", "metadata", "y"):
        np.testing.assert_array_equal(graph[field].numpy(), reference[field].numpy(),
                                      strict=True, err_msg=field)
    return dict(rgb=rgb, gray=gray, gaussian=recorder.first, filtered=filtered,
                clahe=clahe, mask=mask, points=points, weights=weights, links=links,
                clean=clean, edges=edges, density=density, x=graph.x.numpy(),
                edge_index=graph.edge_index.numpy())


def pairs(links):
    adjacency = (links > 0) | (links.T > 0)
    return np.argwhere(np.triu(adjacency, 1))


def render(a):
    """Fixed pixel layout. All panels use x=column, y=row, origin upper left."""
    fig = Figure(figsize=(16, 1400/150), dpi=150, facecolor="#f5f7fa")
    FigureCanvasAgg(fig)
    ink, muted = "#102337", "#364d60"

    def label(x, y, text, size=15, color=ink, weight="normal", align="left"):
        fig.text(x/2400, 1-y/1400, text, fontsize=size, color=color,
                 va="center", ha=align, weight=weight, family="DejaVu Sans")

    label(42, 52, "Synthetic galaxy  /  From pixels to graph", 23, weight="bold")
    label(2358, 54, "quality_v1    •    Graph only, metadata excluded", 16, muted, align="right")
    titles = ["Original RGB image", "Grayscale", "Gaussian blur", "CLAHE",
              "Sampled points", "Neural Gas", "Cleaned graph overlay",
              "GNN graph representation"]
    axes = []
    for i, title in enumerate(titles):
        left, top = 42 + (i % 4)*588, 148 + (i // 4)*620
        label(left, top-33, str(i+1).zfill(2), 14, "#036a78", "bold")
        label(left+56, top-33, title, 15, weight="bold")
        ax = fig.add_axes([left/2400, 1-(top+552)/1400, 552/2400, 552/1400])
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set(xlim=(-0.5, SIZE-0.5), ylim=(SIZE-0.5, -0.5))
        axes.append(ax)
    for ax, key in zip(axes, ("rgb", "gray", "gaussian", "clahe",
                               "clahe", "clahe", "rgb")):
        ax.imshow(a[key], origin="upper", interpolation="nearest", cmap="gray",
                  vmin=0, vmax=255)
    axes[7].imshow(np.full((SIZE, SIZE), 15, dtype=np.uint8), cmap="gray",
                   vmin=0, vmax=255, origin="upper")
    axes[4].scatter(*a["points"][:, ::-1].T, s=6, c="#ff5c32",
                    edgecolors="#421018", linewidths=0.28)
    raw = pairs(a["links"])
    isolated = ~np.isin(np.arange(len(a["weights"])), raw)
    xy = a["weights"][:, ::-1]
    axes[5].scatter(*xy[isolated].T, marker="x", s=58, linewidths=2, c="#ff3030")
    src, dst = a["edge_index"]
    pyg = np.column_stack((src, dst))[src < dst]
    for ax, coords, idx in [(axes[5], xy, raw),
                            (axes[6], a["clean"][:, ::-1], pairs(a["edges"])),
                            (axes[7], a["x"][:, :2]*SIZE, pyg)]:
        for color, width in [("#07212d", 2.6), ("#61ebff", 1.35)]:
            ax.add_collection(LineCollection(coords[idx], colors=color, linewidths=width))
        nodes = coords[~isolated] if ax is axes[5] else coords
        if ax is axes[7]:
            dots = ax.scatter(*nodes.T, c=a["x"][:, 2], cmap="viridis", s=15,
                              edgecolors="white", linewidths=0.48, zorder=3)
        else:
            ax.scatter(*nodes.T, c="#c6ff55", s=11, edgecolors="#071925",
                       linewidths=0.6, zorder=3)
    label(42, 1360, f"{len(a['points'])} input points", color=muted)
    label(630, 1360, f"×  {isolated.sum()} isolated neurons" if isolated.any() else f"{len(xy)} neurons   /   0 isolated",
          color="#b42324" if isolated.any() else muted)
    label(1218, 1360, f"{len(a['x'])} nodes   /   {len(pyg)} edges", color=muted)
    label(1806, 1360, "Density", 14)
    lo, hi = dots.get_clim()
    label(1930, 1360, f"{lo:.3f}", 12)
    bar = fig.add_axes([2024/2400, 29/1400, 237/2400, 22/1400])
    fig.colorbar(dots, cax=bar, orientation="horizontal", ticks=[])
    label(2358, 1360, f"{hi:.3f}", 12, align="right")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    rgb = Image.open(buffer).convert("RGB")
    output = BytesIO()
    rgb.save(output, format="PNG", optimize=True)
    return output.getvalue()


def save(output, data):
    root = ROOT / ".venv"
    path = Path(output)
    if (path.suffix != ".png" or not path.parent.resolve().is_relative_to(root)
            or path.is_symlink()):
        raise ValueError("Choose a new PNG in an existing directory under .venv")
    with path.open("xb") as stream:
        stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    states = generate()
    png = render(states)
    save(args.output, png)
    print(json.dumps(dict(profile=GRAPH_PARAMS, seeds=[RGB_SEED, SAMPLE_SEED, GAS_SEED],
                          builder_exact=True, bytes=len(png), size=Image.open(BytesIO(png)).size,
                          sha256=sha256(png).hexdigest(),
                          stages={k: [v.shape, str(v.dtype), sha256(v.tobytes()).hexdigest()]
                                  for k, v in states.items()}), indent=2))


if __name__ == "__main__":
    main()
