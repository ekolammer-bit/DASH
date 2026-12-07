import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskAdapter(nn.Module):
    def __init__(self, hidden_dim: int, prompt_temperature: float):
        super().__init__()
        self.prompt_temperature = prompt_temperature
        self.prompt_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, support_features, support_labels, query_features):
        class_ids, support_local_labels = torch.unique(
            support_labels,
            sorted=True,
            return_inverse=True,
        )
        prototypes = torch.stack(
            [
                support_features[support_labels == class_id].mean(dim=0)
                for class_id in class_ids
            ],
            dim=0,
        )
        prototypes = F.normalize(
            prototypes,
            p=2,
            dim=1,
            eps=1e-12,
        )
        class_prompts = self.prompt_mlp(prototypes)

        support_prompts = class_prompts[support_local_labels]
        adapted_support = support_features * support_prompts

        query_normalized = F.normalize(query_features, dim=1)
        prompt_normalized = F.normalize(class_prompts, dim=1)
        similarity = query_normalized @ prompt_normalized.t()
        attention = torch.softmax(
            similarity / self.prompt_temperature,
            dim=1,
        )
        query_prompts = attention @ class_prompts
        adapted_query = query_features * query_prompts
        return adapted_support, adapted_query
