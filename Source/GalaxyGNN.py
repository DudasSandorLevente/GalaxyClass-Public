import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv, global_mean_pool


class GalaxyGNN(nn.Module):

    def __init__(
            self, node_features=3, metadata_features=4, 
            hidden_channels=64, num_classes=10
        ):

        super().__init__()

        self.conv1 = GCNConv(node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels + metadata_features, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, graph, metadata):

        x = graph.x
        edge_index = graph.edge_index

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))

        batch = getattr(graph, "batch", None)
        if batch is None:
            batch = torch.zeros(
                x.size(0),
                dtype=torch.long,
                device=x.device,
            )

        graph_embedding = global_mean_pool(x, batch)
        combined = torch.cat([graph_embedding, metadata], dim=1)

        return self.classifier(combined)