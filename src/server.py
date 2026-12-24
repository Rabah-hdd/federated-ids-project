"""
src/server.py - Central Flower Orchestrator, Safe Checkpointing & Global IDS Evaluator
Project: AEGIS-FL — Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

import argparse
import hashlib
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
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "data" / "processed" / "schema.json"


def set_global_seed(seed: int = 42) -> None:
    """Enforces deterministic initialization across NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_schema_contract(
    test_dataset: ParquetFlowDataset,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    cli_benign_label: Optional[int] = None,
) -> Tuple[int, int, int, Optional[str]]:
    """
    Loads global (input_dim, num_classes, benign_label, partition_mode) from
    data/processed/schema.json so server and clients share one strict contract.
    """
    if schema_path.exists():
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        input_dim = int(schema["input_dim"])
        num_classes = int(schema["num_classes"])
        benign_label = int(cli_benign_label if cli_benign_label is not None else schema["benign_label"])
        partition_mode = schema.get("partition_mode", "iid")
        if test_dataset.input_dim != input_dim:
            raise ValueError(
                f"Schema mismatch: schema.json expects {input_dim} features, "
                f"but global_test.parquet has {test_dataset.input_dim}."
            )
        return input_dim, num_classes, benign_label, partition_mode

    # Fallback if schema.json hasn't been generated yet
    input_dim = test_dataset.input_dim
    num_classes = max(2, test_dataset.num_classes)
    benign_label = int(cli_benign_label if cli_benign_label is not None else 0)
    return input_dim, num_classes, benign_label, None


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregates all client-side evaluation metrics weighted by sample count."""
    total_examples = sum(num_samples for num_samples, _ in metrics)
    if total_examples == 0:
        return {}

    result: Dict[str, Scalar] = {}
    metric_keys = {
        "accuracy": "client_weighted_accuracy",
        "macro_f1": "client_weighted_macro_f1",
        "precision": "client_weighted_precision",
        "recall_tpr": "client_weighted_recall_tpr",
        "fpr": "client_weighted_fpr",
    }
    for src_key, dst_key in metric_keys.items():
        vals = [(n, float(m[src_key])) for n, m in metrics if src_key in m]
        if vals:
            result[dst_key] = sum(n * v for n, v in vals) / sum(n for n, _ in vals)

    return result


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

        # Prefer cumulative_epsilon from stateful client; fall back to epsilon
        epsilons = [
            float(m["cumulative_epsilon"])
            if "cumulative_epsilon" in m
            else float(m["epsilon"])
            for _, m in metrics
            if ("cumulative_epsilon" in m or "epsilon" in m)
        ]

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


def make_fit_config(dp_config: DPConfig, seed: int = 42) -> Callable[[int], Dict[str, Scalar]]:
    """Broadcasts per-round training hyperparameters and DP settings to all edge clients."""

    def fit_config(server_round: int) -> Dict[str, Scalar]:
        lr = 1e-3 if server_round <= 10 else 5e-4
        return {
            "server_round": server_round,
            "local_epochs": 2,
            "lr": lr,
            "seed": seed,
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
    input_dim: int,
    num_classes: int,
    benign_label: int,
    partition_mode: Optional[str] = None,
    batch_size: int = 2048,
    device: Optional[torch.device] = None,
) -> Callable[[int, List[np.ndarray], Dict[str, Scalar]], Optional[Tuple[float, Dict[str, Scalar]]]]:
    """
    Creates the server-side evaluation callback executed on global_test.parquet
    after every FedAvg round, saving tensors-only checkpoints + sidecar JSON metadata.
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

    criterion = nn.CrossEntropyLoss()

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    results_dir = PROJECT_ROOT / "results"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    meta_path = checkpoints_dir / f"{run_name}_best.meta.json"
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

        if len(y_true) == 0:
            raise ValueError("Global test evaluation produced zero samples.")

        test_loss = float(total_loss / len(y_true))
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

        max_eps = latest_privacy_state.get("max_epsilon", 0.0) if server_round > 0 else 0.0
        avg_eps = latest_privacy_state.get("avg_epsilon", 0.0) if server_round > 0 else 0.0

        # Save tensors-only checkpoint + sidecar JSON metadata (safe for weights_only=True)
        saved_marker = ""
        if server_round > 0 and test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), checkpoint_path)
            meta_payload = {
                "round": server_round,
                "input_dim": input_dim,
                "hidden_dims": [128, 64],
                "num_classes": num_classes,
                "benign_label": benign_label,
                "partition_mode": partition_mode,
                "dp_enabled": dp_config.enabled,
                "noise_multiplier": dp_config.noise_multiplier,
                "max_grad_norm": dp_config.max_grad_norm,
                "target_delta": dp_config.target_delta,
                "epsilon": max_eps,
                "avg_epsilon": avg_eps,
                "metrics": {
                    "loss": test_loss,
                    "accuracy": acc,
                    "macro_f1": macro_f1,
                    "weighted_f1": weighted_f1,
                    "attack_tpr": attack_tpr,
                    "fpr": fpr,
                    "tpr_at_1pct_fpr": tpr_1pct,
                },
            }
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta_payload, mf, indent=2)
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
                "max_epsilon": max_eps,
                "avg_epsilon": avg_eps,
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
                    "benign_label": benign_label,
                    "partition_mode": partition_mode,
                    "rounds": history_records,
                },
                f,
                indent=2,
            )

        eps_str = f" | ε: {max_eps:.4f}" if dp_config.enabled else ""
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
            "max_epsilon": max_eps,
            "avg_epsilon": avg_eps,
        }

    return evaluate


def create_strategy(
    test_parquet: str | Path,
    run_name: str,
    dp_config: DPConfig,
    min_clients: int = 3,
    benign_label: Optional[int] = None,
    seed: int = 42,
) -> fl.server.strategy.FedAvg:
    """Builds FedAvg strategy with schema contract loaded from data/processed/schema.json."""
    set_global_seed(seed)
    test_dataset = ParquetFlowDataset(test_parquet)
    input_dim, num_classes, resolved_benign, partition_mode = load_schema_contract(
        test_dataset=test_dataset,
        cli_benign_label=benign_label,
    )

    print(
        f"[*] Global Test Set Loaded: {len(test_dataset):,} flows "
        f"({input_dim} features, {num_classes} classes, BENIGN={resolved_benign}) | Run: '{run_name}'"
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
        on_fit_config_fn=make_fit_config(dp_config, seed=seed),
        fit_metrics_aggregation_fn=make_fit_metrics_aggregator(latest_privacy_state),
        evaluate_metrics_aggregation_fn=weighted_average,
        evaluate_fn=get_evaluate_fn(
            test_dataset=test_dataset,
            run_name=run_name,
            dp_config=dp_config,
            latest_privacy_state=latest_privacy_state,
            input_dim=input_dim,
            num_classes=num_classes,
            benign_label=resolved_benign,
            partition_mode=partition_mode,
        ),
    )


def run_standalone_server(
    server_address: str,
    num_rounds: int,
    test_parquet: str,
    min_clients: int,
    benign_label: Optional[int],
    run_name: str,
    dp_config: DPConfig,
    seed: int = 42,
) -> None:
    """Starts the Flower gRPC server waiting for edge client processes."""
    strategy = create_strategy(
        test_parquet=test_parquet,
        run_name=run_name,
        dp_config=dp_config,
        min_clients=min_clients,
        benign_label=benign_label,
        seed=seed,
    )
    print(
        f"[*] Starting Flower FedAvg Server on {server_address} "
        f"(Rounds={num_rounds}, MinClients={min_clients}, DP={dp_config.enabled}, Seed={seed})..."
    )
    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def _deterministic_client_index(node_id: Any, num_clients: int) -> int:
    digest = hashlib.md5(str(node_id).encode("utf-8")).hexdigest()
    return (int(digest, 16) % num_clients) + 1


def run_simulation(
    num_clients: int,
    num_rounds: int,
    test_parquet: str,
    benign_label: Optional[int],
    run_name: str,
    dp_config: DPConfig,
    seed: int = 42,
) -> None:
    """
    Runs an in-memory Flower simulation (flwr>=1.10 ServerApp/ClientApp API)
    across client_1..N_train.parquet on the RTX 4060 GPU.
    """
    resolved_test_parquet = str(Path(test_parquet).resolve())
    # Resolve global schema once so every simulated client uses identical output dims
    global_input_dim: Optional[int] = None
    global_num_classes: Optional[int] = None
    global_benign_label: int = benign_label if benign_label is not None else 0

    if DEFAULT_SCHEMA_PATH.exists():
        with open(DEFAULT_SCHEMA_PATH, "r", encoding="utf-8") as f:
            schema = json.load(f)
        global_input_dim = int(schema["input_dim"])
        global_num_classes = int(schema["num_classes"])
        if benign_label is None:
            global_benign_label = int(schema["benign_label"])

    def client_fn(context: fl.common.Context) -> fl.client.Client:
        np.random.seed(seed); torch.manual_seed(seed)
        partition_id = context.node_config.get("partition-id", None)
        if partition_id is not None:
            client_idx = int(partition_id) + 1
        else:
            client_idx = _deterministic_client_index(context.node_id, num_clients)

        data_path = PROJECT_ROOT / "data" / "processed" / f"client_{client_idx}_train.parquet"
        train_loader, val_loader, input_dim, local_num_classes = create_data_loaders(
            parquet_path=data_path,
            batch_size=1024,
            num_workers=0,  # Avoid multiprocessing fork conflicts inside Ray workers
        )
        return IDSEdgeClient(
            client_id=str(client_idx),
            train_loader=train_loader,
            val_loader=val_loader,
            input_dim=global_input_dim or input_dim,
            num_classes=global_num_classes or max(2, local_num_classes),
            dp_config=dp_config,
            benign_label=global_benign_label,
        ).to_client()

    def server_fn(context: fl.common.Context) -> fl.server.ServerAppComponents:
        strategy = create_strategy(
            test_parquet=resolved_test_parquet,
            run_name=run_name,
            dp_config=dp_config,
            min_clients=num_clients,
            benign_label=global_benign_label,
            seed=seed,
        )
        config = fl.server.ServerConfig(num_rounds=num_rounds)
        return fl.server.ServerAppComponents(strategy=strategy, config=config)

    server_app = fl.server.ServerApp(server_fn=server_fn)
    client_app = fl.client.ClientApp(client_fn=client_fn)

    # 1 CPU + 0.3 GPU per simulated client prevents Ray RAM exhaustion
    client_resources = {"num_cpus": 1, "num_gpus": 0.3} if torch.cuda.is_available() else {"num_cpus": 1}

    print(
        f"[*] Launching Flower Simulation ({num_clients} supernodes, {num_rounds} rounds, "
        f"DP={dp_config.enabled}, Seed={seed})..."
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
    parser.add_argument(
        "--server-address",
        type=str,
        default="127.0.0.1:8080",
        help="Server bind address (default: 127.0.0.1:8080 for local-only safety)",
    )
    parser.add_argument(
        "--benign-label",
        type=int,
        default=None,
        help="Override Benign class ID (default: auto-loaded from data/processed/schema.json)",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Experiment name for checkpoints & JSON logs")
    parser.add_argument("--dp", action="store_true", help="Enable Opacus DP-SGD on all clients")
    parser.add_argument("--noise-multiplier", type=float, default=0.8, help="DP-SGD noise multiplier sigma")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="DP-SGD gradient clipping norm C")
    parser.add_argument("--target-delta", type=float, default=1e-5, help="DP-SGD target delta")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42)")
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
            seed=args.seed,
        )
    else:
        run_simulation(
            num_clients=args.min_clients,
            num_rounds=args.rounds,
            test_parquet=args.test_data,
            benign_label=args.benign_label,
            run_name=run_name,
            dp_config=dp_config,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
