import numpy as np
import torch

from source.GraphDataset import create_pyg_graph


def test_graph_converter_preserves_feature_edge_and_payload_contract():
    graph = create_pyg_graph(
        weight=np.array([[2, 8], [6, 4], [0, 12]]),
        connection=np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0]]),
        weight_density=np.array([[0, 0, .25], [0, 0, .5], [0, 0, .75]]),
        image_shape=(8, 16), metadata=[4, 3, 2, 1], label=7,
    )
    torch.testing.assert_close(graph.x, torch.tensor([[.5, .25, .25], [.25, .75, .5], [.75, 0, .75]]))
    assert graph.x.dtype == graph.metadata.dtype == torch.float32
    assert graph.edge_index.dtype == graph.y.dtype == torch.long
    assert graph.edge_index.shape == (2, 4)
    edges = set(map(tuple, graph.edge_index.T.tolist()))
    assert edges == {(0, 1), (1, 0), (0, 2), (2, 0)}
    assert all(0 <= i < graph.num_nodes for edge in edges for i in edge)
    assert graph.metadata.tolist() == [[4, 3, 2, 1]] and graph.y.tolist() == [7]
