"""
src/server.py - Central Flower Orchestrator & Global IDS Evaluator
Project: Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Dataset: data/processed/global_test.parquet (auto-detects 77 features & 15 classes)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import Metrics, Scalar
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from src.client import IDSEdgeClient, ParquetFlowDataset, create_data_loaders
    from src.model import IDSModel, clear_vram, get_device, get_parameters, set_parameters
except ImportError:
    from client import IDSEdgeClient, ParquetFlowDataset, create_data_loaders
    from model import IDSModel, clear_vram, get_device, get_parameters, set_parameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregates client-side evaluation metrics weighted by sample count."""
    total_examples = sum(num_samples for num_samples, _ in metrics)
    if total_examples == 0:
        return {}

    acc = sum(n * float(m["accuracy"]) for n, m in metrics if "accuracy" in m)
    f1 = sum(n * float(m["macro_f1"]) for n, m in metrics if "macro_f1" in m)

    return {
        "client_weighted_accuracy": acc / total_examples,
        "client_weighted_macro_f1": f1 / total_examples,
    }


def fit_config(server_round: int) -> Dict[str, Scalar]:
    """Broadcasts per-round training hyperparameters to all edge clients."""
    lr = 1e-3 if server_round <= 10 else 5e-4
    return {
        "server_round": server_round,
        "local_epochs": 2,
        "lr": lr,
    }


def compute_tpr_at_fixed_fpr(
    y_true_binary: np.ndarray, y_attack_prob: np.ndarray, target_fpr: float = 0.01
) -> float:
    """Computes Attack Recall (TPR) at a fixed False Positive Rate (e.g. 1% FPR)."""
    try:
        fpr, tpr, _ = roc_curve(y_true_binary, y_attack_prob)
        idx = np.where(fpr <= target_fpr)[0]
        return float(tpr[idx[-1]]) if len(idx) > 0 else 0.0
    except Exception:
        return 0.0


def get_evaluate_fn(
    test_dataset: ParquetFlowDataset,
    batch_size: int = 2048,
    device: Optional[torch.device] = None,
    benign_label: int = 0,
) -> Callable[[int, List[np.ndarray], Dict[str, Scalar]], Optional[Tuple[float, Dict[str, Scalar]]]]:
    """
    Creates the server-side evaluation callback executed on global_test.parquet
    after every FedAvg aggregation round.
    """
    dev = device or get_device(prefer_cuda=True)
    use_amp = dev.type == "cuda"
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=use_amp,
        num_workers=2,
    )

    input_dim = test_dataset.input_dim
    num_classes = max(2, test_dataset.num_classes)
    criterion = nn.CrossEntropyLoss()

    def evaluate(
        server_round: int,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        model = IDSModel(
            input_dim=input_dim,
            hidden_dims=(128, 64),
            num_classes=num_classes,
            dropout_rate=0.0,
        ).to(dev)

        set_parameters(model, parameters)
        model.eval()

        total_loss = 0.0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        all_attack_probs: List[np.ndarray] = []

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(dev, non_blocking=True)
                batch_y = batch_y.to(dev, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(batch_x)
                    loss = criterion(logits, batch_y)

                total_loss += float(loss.item()) * batch_x.size(0)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)

                # Probability of any attack (1 - P(Benign)) for binary FPR/ROC analysis
                attack_prob = 1.0 - probs[:, benign_label]

                all_preds.append(preds.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())
                all_attack_probs.append(attack_prob.cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        y_attack_prob = np.concatenate(all_attack_probs)

        test_loss = float(total_loss / max(1, len(y_true)))
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

        # Binary Benign-vs-Attack metrics (works for both 2-class and 15-class labels)
        y_true_bin = (y_true != benign_label).astype(np.int64)
        y_pred_bin = (y_pred != benign_label).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        attack_tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        tpr_1pct = compute_tpr_at_fixed_fpr(y_true_bin, y_attack_prob, target_fpr=0.01)

        print(
            f"\n--- [Round {server_round}] Global Evaluation ({len(y_true):,} flows, {num_classes} classes) ---\n"
            f"  Loss: {test_loss:.4f} | Accuracy: {acc * 100:.2f}% | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}\n"
            f"  Attack Recall (TPR): {attack_tpr * 100:.2f}% | FPR: {fpr * 100:.3f}% | TPR @ 1% FPR: {tpr_1pct * 100:.2f}%\n"
        )

        del model
        clear_vram(dev)

        return test_loss, {
            "global_accuracy": acc,
            "global_macro_f1": macro_f1,
            "global_weighted_f1": weighted_f1,
            "global_macro_precision": macro_precision,
            "global_macro_recall": macro_recall,
            "global_attack_tpr": attack_tpr,
            "global_fpr": fpr,
            "global_tpr_at_1pct_fpr": tpr_1pct,
        }

    return evaluate


def create_strategy(
    test_parquet: str | Path,
    min_clients: int = 3,
    benign_label: int = 0,
) -> fl.server.strategy.FedAvg:
    """Builds FedAvg strategy with schema auto-detected from global_test.parquet."""
    test_dataset = ParquetFlowDataset(test_parquet)
    input_dim = test_dataset.input_dim
    num_classes = max(2, test_dataset.num_classes)

    print(
        f"[*] Global Test Set Loaded: {len(test_dataset):,} flows "
        f"({input_dim} features, {num_classes} classes)"
    )

    initial_model = IDSModel(
        input_dim=input_dim,
        hidden_dims=(128, 64),
        num_classes=num_classes,
    )
    initial_parameters = fl.common.ndarrays_to_parameters(get_parameters(initial_model))

    return fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        initial_parameters=initial_parameters,
        on_fit_config_fn=fit_config,
        evaluate_metrics_aggregation_fn=weighted_average,
        evaluate_fn=get_evaluate_fn(test_dataset, benign_label=benign_label),
    )


def run_standalone_server(
    server_address: str,
    num_rounds: int,
    test_parquet: str,
    min_clients: int,
    benign_label: int,
) -> None:
    """Starts the Flower gRPC server waiting for edge client processes."""
    strategy = create_strategy(
        test_parquet=test_parquet,
        min_clients=min_clients,
        benign_label=benign_label,
    )
    print(f"[*] Starting Flower FedAvg Server on {server_address} (Rounds={num_rounds}, MinClients={min_clients})...")
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def run_simulation(
    num_clients: int,
    num_rounds: int,
    test_parquet: str,
    benign_label: int,
) -> None:
    """
    Runs an in-memory Flower simulation (flwr>=1.10 ServerApp/ClientApp API)
    across client_1..3_train.parquet on the RTX 4060 GPU.
    """
    resolved_test_parquet = str(Path(test_parquet).resolve())

    def client_fn(context: fl.common.Context) -> fl.client.Client:
        partition_id = context.node_config.get("partition-id", None)
        if partition_id is not None:
            client_idx = int(partition_id) + 1
        else:
            client_idx = (abs(hash(str(context.node_id))) % num_clients) + 1

        data_path = PROJECT_ROOT / "data" / "processed" / f"client_{client_idx}_train.parquet"
        train_loader, val_loader, input_dim, num_classes = create_data_loaders(
            parquet_path=data_path,
            batch_size=1024,
            num_workers=0,  # Avoid multiprocessing fork conflicts inside Ray simulation workers
        )
        return IDSEdgeClient(
            client_id=str(client_idx),
            train_loader=train_loader,
            val_loader=val_loader,
            input_dim=input_dim,
            num_classes=max(2, num_classes),
        ).to_client()

    def server_fn(context: fl.common.Context) -> fl.server.ServerAppComponents:
        strategy = create_strategy(
            test_parquet=resolved_test_parquet,
            min_clients=num_clients,
            benign_label=benign_label,
        )
        config = fl.server.ServerConfig(num_rounds=num_rounds)
        return fl.server.ServerAppComponents(strategy=strategy, config=config)

    server_app = fl.server.ServerApp(server_fn=server_fn)
    client_app = fl.client.ClientApp(client_fn=client_fn)

    # Fractional GPU allocation keeps 3 simulated clients safely inside 8GB VRAM
    client_resources = {"num_cpus": 2, "num_gpus": 0.3} if torch.cuda.is_available() else {"num_cpus": 1}

    print(f"[*] Launching Flower Simulation ({num_clients} supernodes, {num_rounds} rounds)...")
    fl.simulation.run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=num_clients,
        backend_config={"client_resources": client_resources},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Flower Central Orchestrator for Privacy-Preserving IDS")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["server", "simulation"],
        default="server",
        help="Run standalone gRPC server (multi-terminal) or single-command simulation",
    )
    parser.add_argument("--rounds", type=int, default=20, help="Number of federated rounds (default: 20)")
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/processed/global_test.parquet",
        help="Path to global test parquet file",
    )
    parser.add_argument("--min-clients", type=int, default=3, help="Minimum participating clients (default: 3)")
    parser.add_argument("--server-address", type=str, default="0.0.0.0:8080", help="Server bind address")
    parser.add_argument("--benign-label", type=int, default=0, help="Integer label ID for Benign traffic (default: 0)")
    args = parser.parse_args()

    if not Path(args.test_data).exists():
        raise FileNotFoundError(f"Global test file not found: {Path(args.test_data).resolve()}")

    if args.mode == "server":
        run_standalone_server(
            server_address=args.server_address,
            num_rounds=args.rounds,
            test_parquet=args.test_data,
            min_clients=args.min_clients,
            benign_label=args.benign_label,
        )
    else:
        run_simulation(
            num_clients=args.min_clients,
            num_rounds=args.rounds,
            test_parquet=args.test_data,
            benign_label=args.benign_label,
        )


if __name__ == "__main__":
    main()


