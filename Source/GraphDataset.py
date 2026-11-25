import numpy as np
import torch

from torch_geometric.data import Data


def create_pyg_graph(
    weight, connection, weight_density,
    image_shape, metadata, label
):

    """Convert a Neural Gas graph into a labeled PyG Data object."""

    height, width = image_shape[:2]

    # Node features: normalized x, y and local density
    node_features = np.column_stack([
        weight[:, 1] / width, weight[:, 0] / height, weight_density[:, 2]
    ])

    # Undirected adjacency represented by directed edges
    adjacency = (connection > 0) | (connection.T > 0)
    np.fill_diagonal(adjacency, False)

    source, target = np.nonzero(adjacency)

    return Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor(np.vstack([source, target]), dtype=torch.long),
        metadata=torch.tensor(np.asarray(metadata, dtype=np.float32).reshape(1, -1)),
        y=torch.tensor([label], dtype=torch.long)
    )