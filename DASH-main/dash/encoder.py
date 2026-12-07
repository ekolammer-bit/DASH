import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import FAConv


class FAGCNLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.convolution = FAConv(output_dim)

    def forward(self, features, edge_index):
        features = self.linear(features)
        return self.convolution(features, features, edge_index)


class Encoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        activation: str,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError("DASH requires at least two FAGCN layers")

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        dimensions = [hidden_dim, 2 * hidden_dim]
        dimensions.extend([2 * hidden_dim] * (num_layers - 2))
        dimensions.append(hidden_dim)
        self.layers = nn.ModuleList(
            FAGCNLayer(dimensions[index], dimensions[index + 1])
            for index in range(num_layers)
        )
        if activation not in {"relu", "prelu"}:
            raise ValueError("activation must be relu or prelu")
        self.activation_name = activation
        self.prelu = nn.PReLU() if activation == "prelu" else None

    def input_embedding(self, features):
        return self.input_projection(features)

    def _activate(self, features):
        if self.activation_name == "prelu":
            return self.prelu(features)
        return F.relu(features)

    def forward(self, features, edge_index, input_override=None):
        hidden = (
            self.input_embedding(features)
            if input_override is None
            else input_override
        )
        for layer in self.layers:
            hidden = self._activate(layer(hidden, edge_index))
        return hidden
