import h5py
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from source.BatchAwareSampler import BatchAwareSampler
from source.CachedGalaxyDataset import CachedGalaxyDataset
from source.DataHandler import DataHandler
from source.GalaxyGNN import GalaxyGNN
from source.GalaxyGraphBuilder import build_and_cache_dataset, create_cache_fingerprint, load_cached_dataset
from source.MetadataPreprocessing import fit_metadata_preprocessing, transform_metadata


def test_synthetic_hdf5_to_v2_cache_and_gnn(tmp_path):
    indices = np.array([2, 0, 1])
    images = np.random.default_rng(160).integers(90, 256, (3, 48, 48, 3), dtype=np.uint8)
    labels = np.array([4, 1, 7], dtype=np.uint8)
    raw = np.arange(12, dtype=np.float64).reshape(3, 4)
    raw[0, 3] = np.nan
    with h5py.File(tmp_path / "Galaxy10_DECals.h5", "w") as data:
        data["images"], data["ans"] = images, labels
        for col, name in enumerate(("ra", "dec", "pxscale", "redshift")):
            data[name] = raw[:, col]
    cache = tmp_path / "graphs"
    graph_params = {"neuron_count": 8, "window_half_size": 2}
    with DataHandler(tmp_path) as data:
        selected_images, selected_labels, *fields = data.selectByIndices(indices)
        np.testing.assert_array_equal(selected_images, images[indices], strict=True)
        np.testing.assert_array_equal(selected_labels, labels[indices], strict=True)
        selected_metadata = np.column_stack(fields)
        np.testing.assert_array_equal(selected_metadata, raw[indices], strict=True)
        preprocessing = fit_metadata_preprocessing(selected_metadata[:2])
        metadata = transform_metadata(selected_metadata, preprocessing)
        build_and_cache_dataset(data, indices, metadata, cache, batch_size=2, **graph_params)
        fingerprint = create_cache_fingerprint(
            indices, metadata, 2, graph_params, source_sha256=data.get_source_sha256(),
        )

    full = load_cached_dataset(cache, expected_fingerprint=fingerprint)
    lazy = CachedGalaxyDataset(cache, expected_fingerprint=fingerprint)
    assert len(full) == len(lazy) == 3
    for position, graph in enumerate(full):
        assert {"x", "edge_index", "metadata", "y"} <= set(graph.keys())
        assert 0 < graph.num_nodes <= 8 and graph.x.shape == (graph.num_nodes, 3)
        assert graph.x.dtype == torch.float32 and torch.isfinite(graph.x).all()
        assert ((graph.x[:, :2] >= 0) & (graph.x[:, :2] <= 1)).all()
        assert graph.edge_index.shape == (2, graph.num_edges) and graph.edge_index.dtype == torch.long
        assert graph.num_edges > 0
        assert ((graph.edge_index >= 0) & (graph.edge_index < graph.num_nodes)).all()
        assert graph.y.item() == selected_labels[position]
        np.testing.assert_array_equal(graph.metadata.numpy(), metadata[position:position+1], strict=True)
        for key in graph.keys():
            assert torch.equal(graph[key], lazy[position][key])

    sampler = BatchAwareSampler(lazy, seed=42)
    order = list(sampler)
    loader = DataLoader(lazy, batch_size=2, sampler=sampler, num_workers=0)
    model = GalaxyGNN().eval()
    with torch.no_grad():
        logits = model(full[0], full[0].metadata)
        assert logits.shape == (1, 10) and torch.isfinite(logits).all()
        offset = 0
        for batch in loader:
            positions = order[offset:offset + batch.num_graphs]
            assert batch.y.tolist() == selected_labels[positions].tolist()
            assert len(set(batch.y.tolist())) == batch.num_graphs
            np.testing.assert_array_equal(batch.metadata.numpy(), metadata[positions], strict=True)
            logits = model(batch, batch.metadata)
            assert logits.shape == (batch.num_graphs, 10) and torch.isfinite(logits).all()
            offset += batch.num_graphs
    assert offset == 3
