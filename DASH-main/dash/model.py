import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import Encoder
from .pretrain_prompt import NeighborhoodBiasPrompt


class DASH(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_nodes: int,
        model_config: dict,
        prompt_config: dict,
        contrastive_temperature: float,
    ):
        super().__init__()
        hidden_dim = int(model_config["hidden_dim"])
        projection_dim = int(model_config["projection_dim"])
        self.temperature = float(contrastive_temperature)
        self.encoder = Encoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=int(model_config["num_layers"]),
            activation=model_config["activation"],
        )
        self.pretrain_prompt = NeighborhoodBiasPrompt(
            num_nodes=num_nodes,
            hidden_dim=hidden_dim,
            alpha=float(prompt_config["alpha"]),
            tau=float(prompt_config["temperature"]),
            regularization_weight=float(
                prompt_config["regularization_weight"]
            ),
        )
        self.projection_1 = nn.Linear(hidden_dim, projection_dim)
        self.projection_2 = nn.Linear(projection_dim, hidden_dim)

    def encode(self, features, edge_index, input_override=None):
        return self.encoder(
            features,
            edge_index,
            input_override=input_override,
        )

    def prompted_input(self, features, edge_index):
        embedded = self.encoder.input_embedding(features)
        return self.pretrain_prompt(embedded, edge_index)

    def forward(self, features, edge_index):
        prompted, _, _ = self.prompted_input(features, edge_index)
        return self.encode(
            features,
            edge_index,
            input_override=prompted,
        )

    def project(self, representations):
        hidden = F.elu(self.projection_1(representations))
        return self.projection_2(hidden)

    @staticmethod
    def similarity(first, second):
        return F.normalize(first, dim=1) @ F.normalize(second, dim=1).t()

    def _semi_loss(self, first, second):
        reflected = torch.exp(
            self.similarity(first, first) / self.temperature
        )
        between = torch.exp(
            self.similarity(first, second) / self.temperature
        )
        denominator = (
            reflected.sum(dim=1)
            + between.sum(dim=1)
            - reflected.diag()
        )
        return -torch.log(between.diag() / denominator)

    def contrastive_loss(self, first, second):
        projected_first = self.project(first)
        projected_second = self.project(second)
        forward_loss = self._semi_loss(
            projected_first,
            projected_second,
        )
        backward_loss = self._semi_loss(
            projected_second,
            projected_first,
        )
        loss = 0.5 * (forward_loss + backward_loss)
        return (
            loss.mean()
            + self.pretrain_prompt.regularization_loss()
        )


def drop_features(features, probability):
    mask = (
        torch.empty(
            features.size(1),
            dtype=torch.float32,
            device=features.device,
        ).uniform_(0, 1)
        < probability
    )
    augmented = features.clone()
    augmented[:, mask] = 0
    return augmented
