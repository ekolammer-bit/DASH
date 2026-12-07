import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_adapter import TaskAdapter


def sample_episode(
    node_ids_by_class,
    class_ids,
    n_way,
    k_shot,
    m_query,
):
    sample_count = k_shot + m_query
    eligible = [
        class_id
        for class_id in class_ids
        if len(node_ids_by_class[class_id]) >= sample_count
    ]
    class_pool = eligible if len(eligible) >= n_way else class_ids
    selected_classes = random.sample(
        class_pool,
        min(n_way, len(class_pool)),
    )

    support_ids = []
    query_ids = []
    for class_id in selected_classes:
        class_nodes = node_ids_by_class[class_id]
        if len(class_nodes) >= sample_count:
            sampled = random.sample(class_nodes, sample_count)
        else:
            sampled = random.choices(class_nodes, k=sample_count)
        support_ids.extend(sampled[:k_shot])
        query_ids.extend(sampled[k_shot:])

    return (
        np.asarray(support_ids, dtype=np.int64),
        np.asarray(query_ids, dtype=np.int64),
    )


def evaluate_episode(
    representations,
    labels,
    support_ids,
    query_ids,
    adapter_config,
):
    device = representations.device
    support_index = torch.as_tensor(
        support_ids,
        dtype=torch.long,
        device=device,
    )
    query_index = torch.as_tensor(
        query_ids,
        dtype=torch.long,
        device=device,
    )
    support_features = representations[support_index]
    query_features = representations[query_index]
    support_labels = labels[support_index].long()
    query_labels = labels[query_index].long()

    class_ids, support_local_labels = torch.unique(
        support_labels,
        sorted=True,
        return_inverse=True,
    )
    query_matches = query_labels.unsqueeze(1).eq(class_ids.unsqueeze(0))
    if not query_matches.any(dim=1).all():
        raise ValueError("query labels must be represented in the support set")
    query_local_labels = query_matches.long().argmax(dim=1)

    adapter = TaskAdapter(
        hidden_dim=representations.size(1),
        prompt_temperature=float(adapter_config["temperature"]),
    ).to(device)
    classifier = nn.Linear(
        representations.size(1),
        class_ids.numel(),
    ).to(device)
    optimizer = torch.optim.Adam(
        list(adapter.parameters()) + list(classifier.parameters()),
        lr=float(adapter_config["learning_rate"]),
        weight_decay=float(adapter_config["weight_decay"]),
    )

    adapter.train()
    classifier.train()
    for _ in range(int(adapter_config["steps"])):
        optimizer.zero_grad()
        adapted_support, _ = adapter(
            support_features,
            support_labels,
            query_features,
        )
        logits = classifier(adapted_support)
        loss = F.cross_entropy(logits, support_local_labels)
        loss.backward()
        optimizer.step()

    adapter.eval()
    classifier.eval()
    with torch.no_grad():
        _, adapted_query = adapter(
            support_features,
            support_labels,
            query_features,
        )
        predictions = classifier(adapted_query).argmax(dim=1)
        return float(
            (predictions == query_local_labels).float().mean().item()
        )


def evaluate_few_shot(
    model,
    data,
    node_ids_by_class,
    class_ids,
    episode_config,
    adapter_config,
):
    model.eval()
    with torch.no_grad():
        representations = F.normalize(
            model(data.x, data.edge_index),
            dim=1,
        ).detach()
    labels = torch.squeeze(data.y).to(representations.device)

    accuracies = []
    for _ in range(int(episode_config["test_tasks"])):
        support_ids, query_ids = sample_episode(
            node_ids_by_class=node_ids_by_class,
            class_ids=class_ids,
            n_way=int(episode_config["n_way"]),
            k_shot=int(episode_config["k_shot"]),
            m_query=int(episode_config["m_query"]),
        )
        accuracies.append(
            evaluate_episode(
                representations,
                labels,
                support_ids,
                query_ids,
                adapter_config,
            )
        )
    return float(np.mean(accuracies)), float(np.std(accuracies))
