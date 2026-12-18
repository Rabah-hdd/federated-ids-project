"""
src/server.py - Central Flower Orchestrator, Checkpointing & Global IDS Evaluator
Project: Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Dataset: data/processed/global_test.parquet (auto-detects 77 features & 15 classes)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
    from src.privacy import DPConfig
except ImportError:
    from client import IDSEdgeClient, ParquetFlowDataset, create_data_loaders
    from model import IDSModel, clear_vram, get_device, get_parameters, set_parameters
    from privacy import DPConfig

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


def make_fit_metrics_aggregator(
    latest_privacy_state: Dict[str, float],
) -> Callable[[List[Tuple[int, Metrics]]], Metrics]:
    """Aggregates client training loss, accuracy, and DP-SGD epsilon across edge nodes."""

    def aggregate_fit_metrics(metrics: List[Tuple[int, Metrics]]) -> Metrics:
        total_examples = sum(num_samples for num_samples, _ in metrics)
        if total_examples == 0:
            return {}

        train_loss = sum(n * float(m["train_loss"]) for n, m in metrics if "train_loss" in m)
        train_acc = sum(n * float(m["train_accuracy"]) for n, m in metrics if "train_accuracy" in m)
        epsilons = [float(m["epsilon"]) for _, m in metrics if "epsilon" in m]

        max_eps = max(epsilons) if epsilons else 0.0
        avg_eps = float(np.mean(epsilons)) if epsilons else 0.0
        latest_privacy_state["max_epsilon"] = max_eps
        latest_privacy_state["avg_epsilon"] = avg_eps

        return {
            "client_train_loss": train_loss / total_examples,
            "client_train_accuracy": train_acc / total_examples,
            "max_epsilon": max_eps,
            "avg_epsilon": avg_eps,
        }

    return aggregate_fit_metrics


def make_fit_config(dp_config: DPConfig) -> Callable[[int], Dict[str, Scalar]]:
    """Broadcasts per-round training hyperparameters and DP settings to all edge clients."""

    def fit_config(server_round: int) -> Dict[str, Scalar]:
        lr = 1e-3 if server_round <= 10 else 5e-4
        return {
            "server_round": server_round,
            "local_epochs": 2,
            "lr": lr,
            "dp_enabled": dp_config.enabled,
            "noise_multiplier": dp_config.noise_multiplier,
            "max_grad_norm": dp_config.max_grad_norm,
            "target_delta": dp_config.target_delta,
        }

    return fit_config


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
    run_name: str,
    dp_config: DPConfig,
    latest_privacy_state: Dict[str, float],
    batch_size: int = 2048,
    device: Optional[torch.device] = None,
    benign_label: int = 0,
) -> Callable[[int, List[np.ndarray], Dict[str, Scalar]], Optional[Tuple[float, Dict[str, Scalar]]]]:
    """
    Creates the server-side evaluation callback executed on global_test.parquet
    after every FedAvg aggregation round, saving best checkpoints and JSON history.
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

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    results_dir = PROJECT_ROOT / "results"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    history_path = results_dir / f"{run_name}_history.json"

    best_loss = float("inf")
    history_records: List[Dict[str, Any]] = []

    def evaluate(
        server_round: int,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar],
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        nonlocal best_loss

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

        y_true_bin = (y_true != benign_label).astype(np.int64)
        y_pred_bin = (y_pred != benign_label).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        attack_tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        tpr_1pct = compute_tpr_at_fixed_fpr(y_true_bin, y_attack_prob, target_fpr=0.01)

        round_eps = latest_privacy_state.get("max_epsilon", 0.0) if server_round > 0 else 0.0

        # Save best model checkpoint (skip untrained Round 0)
        saved_marker = ""
        if server_round > 0 and test_loss < best_loss:
            best_loss = test_loss
            torch.save(
                {
                    "round": server_round,
                    "input_dim": input_dim,
                    "hidden_dims": (128, 64),
                    "num_classes": num_classes,
                    "benign_label": benign_label,
                    "dp_enabled": dp_config.enabled,
                    "noise_multiplier": dp_config.noise_multiplier,
                    "max_grad_norm": dp_config.max_grad_norm,
                    "epsilon": round_eps,
                    "metrics": {
                        "loss": test_loss,
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "weighted_f1": weighted_f1,
                        "attack_tpr": attack_tpr,
                        "fpr": fpr,
                        "tpr_at_1pct_fpr": tpr_1pct,
                    },
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            saved_marker = f" [Saved Best -> {checkpoint_path.name}]"

        # Persist round history to JSON for Streamlit dashboard
        history_records.append(
            {
                "round": server_round,
                "loss": test_loss,
                "accuracy": acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "macro_precision": macro_precision,
                "macro_recall": macro_recall,
                "attack_tpr": attack_tpr,
                "fpr": fpr,
                "tpr_at_1pct_fpr": tpr_1pct,
                "max_epsilon": round_eps,
            }
        )
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_name": run_name,
                    "dp_enabled": dp_config.enabled,
                    "noise_multiplier": dp_config.noise_multiplier,
                    "max_grad_norm": dp_config.max_grad_norm,
                    "target_delta": dp_config.target_delta,
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "rounds": history_records,
                },
                f,
                indent=2,
            )

        eps_str = f" | ε: {round_eps:.4f}" if dp_config.enabled else ""
        print(
            f"\n--- [Round {server_round}] Global Evaluation ({len(y_true):,} flows, {num_classes} classes){saved_marker} ---\n"
            f"  Loss: {test_loss:.4f} | Accuracy: {acc * 100:.2f}% | Macro-F1: {macro_f1:.4f} | Weighted-F1: {weighted_f1:.4f}{eps_str}\n"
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
            "max_epsilon": round_eps,
        }

    return evaluate


def create_strategy(
    test_parquet: str | Path,
    run_name: str,
    dp_config: DPConfig,
    min_clients: int = 3,
    benign_label: int = 0,
) -> fl.server.strategy.FedAvg:
    """Builds FedAvg strategy with schema auto-detected from global_test.parquet."""
    test_dataset = ParquetFlowDataset(test_parquet)
    input_dim = test_dataset.input_dim
    num_classes = max(2, test_dataset.num_classes)

    print(
        f"[*] Global Test Set Loaded: {len(test_dataset):,} flows "
        f"({input_dim} features, {num_classes} classes) | Run: '{run_name}'"
    )

    initial_model = IDSModel(
        input_dim=input_dim,
        hidden_dims=(128, 64),
        num_classes=num_classes,
    )
    initial_parameters = fl.common.ndarrays_to_parameters(get_parameters(initial_model))
    latest_privacy_state: Dict[str, float] = {"max_epsilon": 0.0, "avg_epsilon": 0.0}

    return fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        initial_parameters=initial_parameters,
        on_fit_config_fn=make_fit_config(dp_config),
        fit_metrics_aggregation_fn=make_fit_metrics_aggregator(latest_privacy_state),
        evaluate_metrics_aggregation_fn=weighted_average,
        evaluate_fn=get_evaluate_fn(
            test_dataset=test_dataset,
            run_name=run_name,
            dp_config=dp_config,
            latest_privacy_state=latest_privacy_state,
            benign_label=benign_label,
        ),
    )


def run_standalone_server(
    server_address: str,
    num_rounds: int,
    test_parquet: str,
    min_clients: int,
    benign_label: int,
    run_name: str,
    dp_config: DPConfig,
) -> None:
    """Starts the Flower gRPC server waiting for edge client processes."""
    strategy = create_strategy(
        test_parquet=test_parquet,
        run_name=run_name,
        dp_config=dp_config,
        min_clients=min_clients,
        benign_label=benign_label,
    )
    print(
        f"[*] Starting Flower FedAvg Server on {server_address} "
        f"(Rounds={num_rounds}, MinClients={min_clients}, DP={dp_config.enabled})..."
    )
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
    run_name: str,
    dp_config: DPConfig,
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
            dp_config=dp_config,
            benign_label=benign_label,
        ).to_client()

    def server_fn(context: fl.common.Context) -> fl.server.ServerAppComponents:
        strategy = create_strategy(
            test_parquet=resolved_test_parquet,
            run_name=run_name,
            dp_config=dp_config,
            min_clients=num_clients,
            benign_label=benign_label,
        )
        config = fl.server.ServerConfig(num_rounds=num_rounds)
        return fl.server.ServerAppComponents(strategy=strategy, config=config)

    server_app = fl.server.ServerApp(server_fn=server_fn)
    client_app = fl.client.ClientApp(client_fn=client_fn)

    # 1 CPU + 0.3 GPU per simulated client prevents Ray RAM exhaustion
    client_resources = {"num_cpus": 1, "num_gpus": 0.3} if torch.cuda.is_available() else {"num_cpus": 1}

    print(
        f"[*] Launching Flower Simulation ({num_clients} supernodes, {num_rounds} rounds, DP={dp_config.enabled})..."
    )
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
    parser.add_argument("--run-name", type=str, default=None, help="Experiment name for checkpoints & JSON logs")
    parser.add_argument("--dp", action="store_true", help="Enable Opacus DP-SGD on all clients")
    parser.add_argument("--noise-multiplier", type=float, default=0.8, help="DP-SGD noise multiplier sigma")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="DP-SGD gradient clipping norm C")
    parser.add_argument("--target-delta", type=float, default=1e-5, help="DP-SGD target delta")
    args = parser.parse_args()

    if not Path(args.test_data).exists():
        raise FileNotFoundError(f"Global test file not found: {Path(args.test_data).resolve()}")

    dp_config = DPConfig(
        enabled=args.dp,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.max_grad_norm,
        target_delta=args.target_delta,
    )
    run_name = args.run_name or ("dp_sgd" if args.dp else "baseline")

    if args.mode == "server":
        run_standalone_server(
            server_address=args.server_address,
            num_rounds=args.rounds,
            test_parquet=args.test_data,
            min_clients=args.min_clients,
            benign_label=args.benign_label,
            run_name=run_name,
            dp_config=dp_config,
        )
    else:
        run_simulation(
            num_clients=args.min_clients,
            num_rounds=args.rounds,
            test_parquet=args.test_data,
            benign_label=args.benign_label,
            run_name=run_name,
            dp_config=dp_config,
        )


if __name__ == "__main__":
    main()
