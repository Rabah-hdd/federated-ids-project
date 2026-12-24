"""
src/client.py - Edge Node Flower NumPyClient with Cumulative Opacus DP-SGD & Class-Weighted Loss
Project: AEGIS-FL — Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Dataset: data/processed/client_{1,2,3}_train.parquet (CICIDS2017 standardized flows)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import Scalar
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split

try:
    from src.model import IDSModel, clear_vram, get_device, get_parameters, set_parameters
    from src.privacy import (
        AccountantHistory,
        DPConfig,
        attach_privacy_engine,
        cleanup_privacy_hooks,
        compute_privacy_budget,
        get_accountant_history,
        unwrap_model,
    )
except ImportError:
    from model import IDSModel, clear_vram, get_device, get_parameters, set_parameters
    from privacy import (
        AccountantHistory,
        DPConfig,
        attach_privacy_engine,
        cleanup_privacy_hooks,
        compute_privacy_budget,
        get_accountant_history,
        unwrap_model,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "data" / "processed" / "schema.json"
DP_STATE_DIR = PROJECT_ROOT / "results" / ".dp_state"


class ParquetFlowDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for preprocessed CICIDS2017 parquet partitions.
    Loads standardized float32 features and int64 labels into writable contiguous tensors.
    """

    def __init__(self, parquet_path: str | Path, label_col: Optional[str] = None) -> None:
        super().__init__()
        df = pd.read_parquet(parquet_path)

        if label_col is None:
            candidates = [
                col
                for col in df.columns
                if col.strip().lower() in ("label", "attack", "target", "class")
            ]
            label_col = candidates[0] if candidates else df.columns[-1]

        feature_cols = [col for col in df.columns if col != label_col]

        # Writable contiguous arrays without redundant double-copying
        features_np = np.ascontiguousarray(df[feature_cols].to_numpy(dtype=np.float32, copy=True))
        labels_np = np.ascontiguousarray(df[label_col].to_numpy(dtype=np.int64, copy=True))

        self.features = torch.from_numpy(features_np)
        self.labels = torch.from_numpy(labels_np)
        self.input_dim = int(self.features.shape[1])
        self.num_classes = int(torch.unique(self.labels).numel())

        del df, features_np, labels_np
        gc.collect()

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def compute_smoothed_class_weights(
    train_dataset: Dataset,
    num_classes: int,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """
    Computes square-root smoothed inverse-frequency class weights from the local
    training split, capped at `max_weight` so rare CICIDS2017 classes improve
    Macro-F1 without destabilizing DP-SGD per-sample gradient clipping.
    """
    if isinstance(train_dataset, Subset) and isinstance(train_dataset.dataset, ParquetFlowDataset):
        labels = train_dataset.dataset.labels[train_dataset.indices]
    elif isinstance(train_dataset, ParquetFlowDataset):
        labels = train_dataset.labels
    else:
        return torch.ones(num_classes, dtype=torch.float32)

    counts = torch.bincount(labels, minlength=num_classes).float()
    total = float(counts.sum().item())
    weights = torch.ones(num_classes, dtype=torch.float32)

    present = counts > 0
    if present.any():
        raw_inv = total / (num_classes * counts[present])
        smoothed = torch.sqrt(raw_inv)
        weights[present] = torch.clamp(smoothed, min=0.5, max=max_weight)
        # Normalize so average weight across present classes is 1.0
        weights[present] = weights[present] / weights[present].mean()

    return weights


def create_data_loaders(
    parquet_path: str | Path,
    batch_size: int = 1024,
    val_split: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """
    Builds seeded, pinned-memory DataLoaders optimized for DMA host-to-GPU transfers
    between the CPU and NVIDIA RTX 4060 GPU.
    """
    dataset = ParquetFlowDataset(parquet_path)
    total_len = len(dataset)
    val_len = max(1, int(total_len * val_split))
    train_len = total_len - val_len

    split_gen = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_len, val_len], generator=split_gen)

    use_cuda = torch.cuda.is_available()
    loader_gen = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_gen,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    return train_loader, val_loader, dataset.input_dim, dataset.num_classes


class IDSEdgeClient(fl.client.NumPyClient):
    """
    Flower NumPyClient executing local PyTorch training (with cumulative Opacus DP-SGD
    and class-weighted loss) and IDS evaluation on an isolated edge partition.
    """

    def __init__(
        self,
        client_id: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        input_dim: int = 77,
        num_classes: int = 15,
        device: Optional[torch.device] = None,
        dp_config: Optional[DPConfig] = None,
        benign_label: int = 0,
        use_class_weights: bool = True,
    ) -> None:
        self.client_id = client_id
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or get_device(prefer_cuda=True)
        self.dp_config = dp_config or DPConfig(enabled=False)
        self.benign_label = benign_label

        self.model = IDSModel(
            input_dim=input_dim,
            hidden_dims=(128, 64),
            num_classes=num_classes,
            dropout_rate=0.2,
        ).to(self.device)

        if use_class_weights:
            class_weights = compute_smoothed_class_weights(
                train_loader.dataset, num_classes=num_classes
            ).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Persists RDP accountant history across rounds even when Ray recreates clients
        DP_STATE_DIR.mkdir(parents=True, exist_ok=True)
        self._dp_state_path = DP_STATE_DIR / f"client_{self.client_id}_rdp.json"

    def _load_dp_history(self, server_round: int) -> AccountantHistory:
        """Resets history on Round 1; loads accumulated RDP history on Rounds >= 2."""
        if server_round <= 1:
            if self._dp_state_path.exists():
                self._dp_state_path.unlink()
            return []
        if not self._dp_state_path.exists():
            return []
        try:
            with open(self._dp_state_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return [(float(nm), float(sr), int(steps)) for nm, sr, steps in raw]
        except Exception:
            return []

    def _save_dp_history(self, history: AccountantHistory) -> None:
        with open(self._dp_state_path, "w", encoding="utf-8") as f:
            json.dump([[float(nm), float(sr), int(steps)] for nm, sr, steps in history], f)

    def get_parameters(self, config: Dict[str, Scalar]) -> List[np.ndarray]:
        return get_parameters(unwrap_model(self.model))

    def fit(
        self, parameters: List[np.ndarray], config: Dict[str, Scalar]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        # 1. Load global server weights onto target device
        set_parameters(self.model, parameters)

        server_round = int(config.get("server_round", 1))
        local_epochs = int(config.get("local_epochs", 2))
        lr = float(config.get("lr", 1e-3))
        seed = int(config.get("seed", 42))

        torch.manual_seed(seed + server_round)
        np.random.seed(seed + server_round)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        dp_enabled = bool(config.get("dp_enabled", self.dp_config.enabled))
        round_dp_config = DPConfig(
            enabled=dp_enabled,
            noise_multiplier=float(config.get("noise_multiplier", self.dp_config.noise_multiplier)),
            max_grad_norm=float(config.get("max_grad_norm", self.dp_config.max_grad_norm)),
            target_delta=float(config.get("target_delta", self.dp_config.target_delta)),
            secure_mode=self.dp_config.secure_mode,
        )

        # Opacus per-sample gradient hooks require FP32 (disable FP16 AMP when DP is active)
        use_amp_this_round = self.use_amp and not round_dp_config.enabled
        privacy_engine = None
        train_model: nn.Module = self.model
        train_loader = self.train_loader

        total_loss = 0.0
        correct = 0
        total_samples = 0
        cumulative_epsilon = 0.0

        try:
            if round_dp_config.enabled:
                prior_history = self._load_dp_history(server_round)
                privacy_engine, train_model, optimizer, train_loader = attach_privacy_engine(
                    model=self.model,
                    optimizer=optimizer,
                    data_loader=self.train_loader,
                    dp_config=round_dp_config,
                    prior_history=prior_history,
                )

            train_model.train()

            for _epoch in range(local_epochs):
                for batch_x, batch_y in train_loader:
                    # Poisson sampling in Opacus can occasionally yield an empty batch
                    if batch_x.size(0) == 0:
                        continue

                    batch_x = batch_x.to(self.device, non_blocking=True)
                    batch_y = batch_y.to(self.device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)

                    if use_amp_this_round:
                        with torch.amp.autocast("cuda", enabled=True):
                            logits = train_model(batch_x)
                            loss = self.criterion(logits, batch_y)
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=1.0)
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        logits = train_model(batch_x)
                        loss = self.criterion(logits, batch_y)
                        loss.backward()
                        if not round_dp_config.enabled:
                            torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=1.0)
                        optimizer.step()

                    batch_size = batch_x.size(0)
                    total_loss += float(loss.item()) * batch_size
                    preds = torch.argmax(logits, dim=1)
                    correct += int((preds == batch_y).sum().item())
                    total_samples += batch_size

            if privacy_engine is not None:
                cumulative_epsilon = compute_privacy_budget(
                    privacy_engine, round_dp_config.target_delta
                )
                self._save_dp_history(get_accountant_history(privacy_engine))

            # 2. Extract updated CPU NumPy weights from the unwrapped base model
            updated_weights = get_parameters(unwrap_model(train_model))

        finally:
            self.model = cleanup_privacy_hooks(train_model)
            clear_vram(self.device)

        avg_loss = total_loss / max(1, total_samples)
        accuracy = correct / max(1, total_samples)

        return (
            updated_weights,
            len(self.train_loader.dataset),
            {
                "client_id": self.client_id,
                "train_loss": float(avg_loss),
                "train_accuracy": float(accuracy),
                "dp_enabled": bool(round_dp_config.enabled),
                "epsilon": float(cumulative_epsilon),
                "cumulative_epsilon": float(cumulative_epsilon),
            },
        )

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        set_parameters(self.model, parameters)
        self.model.eval()

        total_loss = 0.0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        with torch.no_grad():
            for batch_x, batch_y in self.val_loader:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(batch_x)
                    loss = self.criterion(logits, batch_y)

                total_loss += float(loss.item()) * batch_x.size(0)
                preds = torch.argmax(logits, dim=1)

                all_preds.append(preds.cpu().numpy())
                all_targets.append(batch_y.cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)

        val_loss = total_loss / max(1, len(y_true))
        accuracy = float((y_pred == y_true).mean())
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        recall_tpr = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

        # Binary Benign-vs-Attack FPR
        y_true_bin = (y_true != self.benign_label).astype(np.int64)
        y_pred_bin = (y_pred != self.benign_label).astype(np.int64)
        tn, fp, _fn, _tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        clear_vram(self.device)

        return (
            float(val_loss),
            len(self.val_loader.dataset),
            {
                "client_id": self.client_id,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "precision": precision,
                "recall_tpr": recall_tpr,
                "fpr": fpr,
            },
        )


def _load_schema_defaults() -> Tuple[Optional[int], Optional[int], int]:
    if DEFAULT_SCHEMA_PATH.exists():
        with open(DEFAULT_SCHEMA_PATH, "r", encoding="utf-8") as f:
            schema = json.load(f)
        return int(schema["input_dim"]), int(schema["num_classes"]), int(schema["benign_label"])
    return None, None, 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Flower Edge Client for Privacy-Preserving IDS")
    parser.add_argument("--client-id", type=str, default="1", help="Edge node ID (1, 2, or 3)")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to client parquet file (defaults to data/processed/client_{id}_train.parquet)",
    )
    parser.add_argument(
        "--server-address",
        type=str,
        default="127.0.0.1:8080",
        help="Flower server gRPC address",
    )
    parser.add_argument("--batch-size", type=int, default=1024, help="Training batch size")
    parser.add_argument(
        "--benign-label",
        type=int,
        default=None,
        help="Override Benign label ID (default: loaded from data/processed/schema.json)",
    )
    parser.add_argument("--dp", action="store_true", help="Enable Meta Opacus DP-SGD training")
    parser.add_argument("--noise-multiplier", type=float, default=0.8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--target-delta", type=float, default=1e-5)
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class-weighted loss")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 2 local fit rounds + evaluation on GPU to verify cumulative DP-SGD",
    )
    args = parser.parse_args()

    data_file = Path(args.data_path or f"data/processed/client_{args.client_id}_train.parquet")
    if not data_file.exists():
        raise FileNotFoundError(f"Partition file not found: {data_file.resolve()}")

    schema_dim, schema_classes, schema_benign = _load_schema_defaults()
    benign_label = args.benign_label if args.benign_label is not None else schema_benign

    device = get_device(prefer_cuda=True)
    dp_config = DPConfig(
        enabled=args.dp,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.max_grad_norm,
        target_delta=args.target_delta,
    )

    dp_status = (
        f"DP-SGD ON (sigma={dp_config.noise_multiplier}, C={dp_config.max_grad_norm}, delta={dp_config.target_delta})"
        if dp_config.enabled
        else "DP-SGD OFF"
    )
    print(f"[*] Edge Node {args.client_id} | Device: {device} | {dp_status} | Loading: {data_file}")

    train_loader, val_loader, local_dim, local_classes = create_data_loaders(
        parquet_path=data_file,
        batch_size=args.batch_size,
    )
    input_dim = schema_dim or local_dim
    num_classes = schema_classes or max(2, local_classes)
    print(
        f"[*] Loaded {len(train_loader.dataset):,} train / {len(val_loader.dataset):,} val flows "
        f"({input_dim} features, {num_classes} classes, BENIGN={benign_label})"
    )

    client = IDSEdgeClient(
        client_id=args.client_id,
        train_loader=train_loader,
        val_loader=val_loader,
        input_dim=input_dim,
        num_classes=num_classes,
        device=device,
        dp_config=dp_config,
        benign_label=benign_label,
        use_class_weights=not args.no_class_weights,
    )

    if args.dry_run:
        print("[*] Running 2-round local dry-run on GPU...")
        params = client.get_parameters({})
        for rnd in (1, 2):
            params, n_train, train_metrics = client.fit(
                params, {"server_round": rnd, "local_epochs": 1, "lr": 1e-3}
            )
            print(f"[OK] Round {rnd} Fit ({n_train:,} samples): {train_metrics}")
        val_loss, n_val, val_metrics = client.evaluate(params, {})
        print(f"[OK] Dry-run Eval ({n_val:,} samples, loss={val_loss:.4f}): {val_metrics}")
        return

    print(f"[*] Connecting to Flower server at {args.server_address}...")
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
