import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_softmax


class NeighborhoodBiasPrompt(nn.Module):
    """Node-wise prompt initialized with negative neighborhood bias."""

    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int,
        alpha: float,
        tau: float,
        regularization_weight: float,
    ):
        super().__init__()
        if alpha < 0:
            raise ValueError("prompt alpha must be non-negative")
        if tau <= 0:
            raise ValueError("prompt temperature must be positive")
        if regularization_weight < 0:
            raise ValueError("prompt regularization must be non-negative")

        self.alpha = alpha
        self.tau = tau
        self.regularization_weight = regularization_weight
        self.prompt = nn.Parameter(torch.zeros(num_nodes, hidden_dim))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer(
            "initial_prompt",
            torch.zeros(num_nodes, hidden_dim),
        )
        self.register_buffer(
            "initial_bias",
            torch.zeros(num_nodes, hidden_dim),
        )

    def estimate_bias(self, features, edge_index):
        source, target = edge_index
        detached = features.detach()
        if source.numel() == 0:
            return torch.zeros_like(detached)

        normalized = F.normalize(detached, dim=1)
        cosine = (
            normalized[source] * normalized[target]
        ).sum(dim=1).clamp(-1.0, 1.0)
        risk = 1.0 - cosine
        weights = scatter_softmax(risk / self.tau, target, dim=0)
        messages = detached[source] * weights.unsqueeze(1)
        return scatter_add(
            messages,
            target,
            dim=0,
            dim_size=detached.size(0),
        )

    def _initialize(self, bias):
        if bool(self.initialized.item()):
            return
        with torch.no_grad():
            initial_prompt = -bias
            self.prompt.copy_(initial_prompt)
            self.initial_prompt.copy_(initial_prompt)
            self.initial_bias.copy_(bias)
            self.initialized.fill_(True)

    def forward(self, features, edge_index):
        if features.shape != self.prompt.shape:
            raise ValueError(
                "input embeddings and node prompts must have the same shape"
            )
        bias = self.estimate_bias(features, edge_index)
        self._initialize(bias)
        scaled_prompt = self.alpha * self.prompt
        return features + scaled_prompt, scaled_prompt, bias

    def regularization_loss(self):
        if (
            self.regularization_weight <= 0
            or not bool(self.initialized.item())
        ):
            return self.prompt.new_zeros(())
        drift = self.prompt - self.initial_prompt
        return (
            self.regularization_weight
            * drift.pow(2).sum(dim=1).mean()
        )

    def stats(self):
        if not bool(self.initialized.item()):
            return {"initialized": False}
        valid = self.initial_bias.norm(dim=1) > 1e-12
        cosine = F.cosine_similarity(
            self.prompt,
            -self.initial_bias,
            dim=1,
        )
        cosine_mean = (
            cosine[valid].mean().item() if valid.any() else float("nan")
        )
        return {
            "initialized": True,
            "prompt_norm": self.prompt.norm(dim=1).mean().item(),
            "bias_norm": self.initial_bias.norm(dim=1).mean().item(),
            "cos_prompt_neg_bias": cosine_mean,
            "alpha": self.alpha,
            "tau": self.tau,
            "regularization_weight": self.regularization_weight,
        }
