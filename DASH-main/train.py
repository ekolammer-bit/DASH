import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.utils import dropout_edge

from dash.data import load_dataset
from dash.episodic import evaluate_few_shot
from dash.model import DASH, drop_features
from dash.utils import (
    load_config,
    load_state_dict,
    set_seed,
    write_csv,
    write_json,
)


ROOT = Path(__file__).resolve().parent


EXPECTED_KEYS = {
    "seed",
    "model",
    "augmentation",
    "pretrain_prompt",
    "pretrain",
    "task_adapter",
    "episode",
}
SECTION_KEYS = {
    "model": {
        "hidden_dim",
        "projection_dim",
        "activation",
        "num_layers",
    },
    "augmentation": {
        "drop_edge_rate_1",
        "drop_edge_rate_2",
        "drop_feature_rate_1",
        "drop_feature_rate_2",
    },
    "pretrain_prompt": {
        "alpha",
        "temperature",
        "regularization_weight",
    },
    "pretrain": {
        "learning_rate",
        "weight_decay",
        "contrastive_temperature",
        "epochs",
        "patience",
        "eval_interval",
        "runs",
    },
    "task_adapter": {
        "temperature",
        "steps",
        "learning_rate",
        "weight_decay",
    },
    "episode": {
        "n_way",
        "k_shot",
        "m_query",
        "test_tasks",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate DASH on one dataset."
    )
    parser.add_argument("--dataset", default="Cora")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "dash.yaml"),
    )
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=str(ROOT / "checkpoints"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results"),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run a short end-to-end validation without changing dash.yaml."
        ),
    )
    return parser.parse_args()


def validate_config(config):
    keys = set(config)
    if keys != EXPECTED_KEYS:
        missing = sorted(EXPECTED_KEYS - keys)
        extra = sorted(keys - EXPECTED_KEYS)
        raise ValueError(
            f"Invalid top-level config keys; missing={missing}, extra={extra}"
        )
    for section, expected in SECTION_KEYS.items():
        actual = set(config[section])
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"Invalid {section} keys; missing={missing}, extra={extra}"
            )


def apply_smoke_overrides(config):
    config["pretrain"]["epochs"] = 2
    config["pretrain"]["patience"] = 2
    config["pretrain"]["eval_interval"] = 1
    config["pretrain"]["runs"] = 1
    config["task_adapter"]["steps"] = 2
    config["episode"]["test_tasks"] = 2


def build_model(bundle, config, device):
    model = DASH(
        input_dim=bundle.dataset.num_features,
        num_nodes=bundle.data.num_nodes,
        model_config=config["model"],
        prompt_config=config["pretrain_prompt"],
        contrastive_temperature=config["pretrain"][
            "contrastive_temperature"
        ],
    )
    return model.to(device)


def pretrain_step(model, data, optimizer, augmentation):
    model.train()
    optimizer.zero_grad()

    edge_index_1 = dropout_edge(
        data.edge_index,
        p=float(augmentation["drop_edge_rate_1"]),
    )[0]
    edge_index_2 = dropout_edge(
        data.edge_index,
        p=float(augmentation["drop_edge_rate_2"]),
    )[0]
    prompted_input, _, _ = model.prompted_input(
        data.x,
        data.edge_index,
    )
    input_1 = drop_features(
        prompted_input,
        float(augmentation["drop_feature_rate_1"]),
    )
    input_2 = drop_features(
        prompted_input,
        float(augmentation["drop_feature_rate_2"]),
    )
    representation_1 = model.encode(
        data.x,
        edge_index_1,
        input_override=input_1,
    )
    representation_2 = model.encode(
        data.x,
        edge_index_2,
        input_override=input_2,
    )
    loss = model.contrastive_loss(
        representation_1,
        representation_2,
    )
    loss.backward()
    optimizer.step()
    return float(loss.item())


def train_one_run(bundle, config, run_id, device, checkpoint_path):
    run_seed = int(config["seed"]) + run_id
    set_seed(run_seed)
    data = bundle.data.to(device)
    model = build_model(bundle, config, device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["pretrain"]["learning_rate"]),
        weight_decay=float(config["pretrain"]["weight_decay"]),
    )

    best_dev_accuracy = -float("inf")
    best_dev_std = 0.0
    stale_evaluations = 0
    best_epoch = 0
    epoch_rows = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = int(config["pretrain"]["epochs"])
    interval = int(config["pretrain"]["eval_interval"])
    patience = int(config["pretrain"]["patience"])
    for epoch in range(1, epochs + 1):
        loss = pretrain_step(
            model,
            data,
            optimizer,
            config["augmentation"],
        )
        evaluated = (epoch - 1) % interval == 0
        dev_accuracy = None
        dev_std = None
        if evaluated:
            dev_accuracy, dev_std = evaluate_few_shot(
                model=model,
                data=data,
                node_ids_by_class=bundle.node_ids_by_class,
                class_ids=bundle.class_ids,
                episode_config=config["episode"],
                adapter_config=config["task_adapter"],
            )
            print(
                f"[run {run_id:02d}] epoch={epoch:05d} "
                f"loss={loss:.6f} dev={dev_accuracy:.4f}"
                f"+/-{dev_std:.4f}",
                flush=True,
            )
            if dev_accuracy > best_dev_accuracy:
                best_dev_accuracy = dev_accuracy
                best_dev_std = dev_std
                best_epoch = epoch
                stale_evaluations = 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                stale_evaluations += 1

        epoch_rows.append(
            {
                "run": run_id,
                "epoch": epoch,
                "pretrain_loss": loss,
                "dev_accuracy": dev_accuracy,
                "dev_std": dev_std,
                "evaluated": evaluated,
            }
        )
        if stale_evaluations >= patience:
            print(
                f"[run {run_id:02d}] early stopping at epoch {epoch}",
                flush=True,
            )
            break

    if not checkpoint_path.exists():
        raise RuntimeError("pretraining finished without a checkpoint")
    model.load_state_dict(load_state_dict(checkpoint_path, device))
    test_accuracy, test_std = evaluate_few_shot(
        model=model,
        data=data,
        node_ids_by_class=bundle.node_ids_by_class,
        class_ids=bundle.class_ids,
        episode_config=config["episode"],
        adapter_config=config["task_adapter"],
    )
    print(
        f"[run {run_id:02d}] final test={test_accuracy:.4f}"
        f"+/-{test_std:.4f} best_epoch={best_epoch}",
        flush=True,
    )
    return (
        {
            "run": run_id,
            "seed": run_seed,
            "best_epoch": best_epoch,
            "best_dev_accuracy": best_dev_accuracy,
            "best_dev_std": best_dev_std,
            "test_accuracy": test_accuracy,
            "test_std": test_std,
            "checkpoint": str(checkpoint_path),
        },
        epoch_rows,
    )


def main():
    args = parse_args()
    if torch.cuda.is_available():
        if args.gpu_id < 0 or args.gpu_id >= torch.cuda.device_count():
            raise ValueError(f"Invalid GPU id: {args.gpu_id}")
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f"cuda:{args.gpu_id}")
    else:
        device = torch.device("cpu")

    config, config_path = load_config(args.config, args.dataset)
    validate_config(config)
    if args.smoke_test:
        apply_smoke_overrides(config)
        print("[mode] smoke-test overrides are active", flush=True)

    bundle = load_dataset(args.dataset, args.data_root)
    print(
        f"[data] nodes={bundle.data.num_nodes} "
        f"edges={bundle.data.num_edges} "
        f"features={bundle.dataset.num_features} "
        f"classes={bundle.dataset.num_classes}",
        flush=True,
    )

    checkpoint_dir = (
        Path(args.checkpoint_dir).expanduser().resolve() / args.dataset
    )
    output_dir = (
        Path(args.output_dir).expanduser().resolve() / args.dataset
    )
    run_rows = []
    epoch_rows = []
    for run_id in range(int(config["pretrain"]["runs"])):
        checkpoint_path = checkpoint_dir / f"run_{run_id:02d}.pt"
        run_row, run_epochs = train_one_run(
            bundle=bundle,
            config=config,
            run_id=run_id,
            device=device,
            checkpoint_path=checkpoint_path,
        )
        run_rows.append(run_row)
        epoch_rows.extend(run_epochs)

    write_csv(output_dir / "per_run_results.csv", run_rows)
    write_csv(output_dir / "training_history.csv", epoch_rows)
    test_values = np.asarray(
        [row["test_accuracy"] for row in run_rows],
        dtype=float,
    )
    summary = {
        "dataset": args.dataset,
        "config": str(config_path),
        "device": str(device),
        "runs": len(run_rows),
        "test_accuracy_mean": float(test_values.mean()),
        "test_accuracy_std": float(test_values.std()),
        "n_way": int(config["episode"]["n_way"]),
        "k_shot": int(config["episode"]["k_shot"]),
        "m_query": int(config["episode"]["m_query"]),
        "test_tasks": int(config["episode"]["test_tasks"]),
        "smoke_test": bool(args.smoke_test),
    }
    write_json(output_dir / "summary.json", summary)
    print(
        f"[done] mean test accuracy="
        f"{summary['test_accuracy_mean']:.4f}"
        f"+/-{summary['test_accuracy_std']:.4f}",
        flush=True,
    )
    print(f"[done] results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
