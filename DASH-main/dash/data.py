from dataclasses import dataclass
from pathlib import Path

import torch
from torch_geometric.datasets import Actor, Planetoid, WebKB, WikipediaNetwork


SUPPORTED_DATASETS = (
    "Cora",
    "CiteSeer",
    "Wisconsin",
    "Cornell",
    "Texas",
    "chameleon",
    "Squirrel",
    "Actor",
)


@dataclass
class DatasetBundle:
    dataset: object
    data: object
    class_ids: list[int]
    node_ids_by_class: dict[int, list[int]]


def _dataset_root(data_root: Path, dataset_name: str) -> Path:
    directory_name = {
        "chameleon": "Chameleon",
    }.get(dataset_name, dataset_name)
    return data_root / directory_name


def load_dataset(dataset_name: str, data_root: str | Path) -> DatasetBundle:
    if dataset_name not in SUPPORTED_DATASETS:
        choices = ", ".join(SUPPORTED_DATASETS)
        raise ValueError(f"Unsupported dataset {dataset_name!r}. Choose: {choices}")

    data_root = Path(data_root).expanduser().resolve()
    root = _dataset_root(data_root, dataset_name)
    cache_existed = root.exists() and any(root.rglob("processed/*.pt"))
    status = "using cached data" if cache_existed else "cache missing; downloading"
    print(f"[data] {dataset_name}: {status} under {root}", flush=True)

    if dataset_name == "Cora":
        dataset = Planetoid(root=str(root), name="Cora")
    elif dataset_name == "CiteSeer":
        dataset = Planetoid(root=str(root), name="CiteSeer")
    elif dataset_name in {"Wisconsin", "Cornell", "Texas"}:
        dataset = WebKB(root=str(root), name=dataset_name)
    elif dataset_name == "chameleon":
        dataset = WikipediaNetwork(root=str(root), name="chameleon")
    elif dataset_name == "Squirrel":
        dataset = WikipediaNetwork(root=str(root), name="Squirrel")
    else:
        dataset = Actor(root=str(root))

    data = dataset[0]
    labels = torch.squeeze(data.y).tolist()
    class_ids = list(range(dataset.num_classes))
    node_ids_by_class = {class_id: [] for class_id in class_ids}
    for node_id, class_id in enumerate(labels):
        node_ids_by_class[int(class_id)].append(node_id)

    return DatasetBundle(
        dataset=dataset,
        data=data,
        class_ids=class_ids,
        node_ids_by_class=node_ids_by_class,
    )
