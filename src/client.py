"""
src/client.py - Edge Node Flower NumPyClient with RTX 4060 Hardware Acceleration
Project: Decentralized Privacy-Preserving Intrusion Detection System (IDS)
Dataset: data/processed/client_{1,2,3}_train.parquet (78 features, binary labels)
Hardware Target: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM, CUDA 12.4)
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import Scalar
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from src.model import IDSModel, clear_vram, get_device, get_parameters, set_parameters
except ImportError:
    from model import IDSModel, clear_vram, get_device, get_parameters, set_parameters


class ParquetFlowDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for preprocessed CICIDS2017 parquet partitions.
    Loads standardized float32 features and int64 labels into contiguous tensors.
    """

    def __init__(self, parquet_path: str | Path, label_col: Optional[str] = None) -> None:
        super().__init__()
        df = pd.read_parquet(parquet_path)

        if label_col is None:
            candidates = [
                col for col in df.columns if col.strip().lower() in ("label", "attack", "target", "class")
            ]
            label_col = candidates[0] if candidates else df.columns[-1]

        feature_cols = [col for col in df.columns if col != label_col]

        # Contiguous float32 / int64 arrays avoid runtime casting overhead on GPU
        self.features = torch.from_numpy(
            np.ascontiguousarray(df[feature_cols].to_numpy(dtype=np.float32))
        )
        self.labels = torch.from_numpy(
            np.ascontiguousarray(df[label_col].to_numpy(dtype=np.int64))
        )
        self.input_dim = int(self.features.shape[1])
        self.num_classes = int(torch.unique(self.labels).numel())

        del df
        gc.collect()

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def create_data_loaders(
    parquet_path: str | Path,
    batch_size: int = 1024,
    val_split: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """
    Builds pinned-memory DataLoaders optimized for DMA host-to-GPU transfers
    between the AMD Ryzen CPU and NVIDIA RTX 4060 GPU.
    """
    dataset = ParquetFlowDataset(parquet_path)
    total_len = len(dataset)
    val_len = max(1, int(total_len * val_split))
    train_len = total_len - val_len

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_len, val_len], generator=generator)

    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,  # Inference requires no activation cache; 2x batch for speed
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )

    return train_loader, val_loader, dataset.input_dim, dataset.num_classes


class IDSEdgeClient(fl.client.NumPyClient):
    """
    Flower NumPyClient executing local PyTorch training and IDS evaluation
    on an isolated edge partition with 8GB VRAM memory management.
    """

    def __init__(
        self,
        client_id: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        input_dim: int = 78,
        num_classes: int = 2,
        device: Optional[torch.device] = None,
    ) -> None:
        self.client_id = client_id
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or get_device(prefer_cuda=True)

        self.model = IDSModel(
            input_dim=input_dim,
            hidden_dims=(128, 64),
            num_classes=num_classes,
            dropout_rate=0.2,
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def get_parameters(self, config: Dict[str, Scalar]) -> List[np.ndarray]:
        return get_parameters(self.model)

    def fit(
        self, parameters: List[np.ndarray], config: Dict[str, Scalar]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        # 1. Load global server weights onto cuda:0
        set_parameters(self.model, parameters)

        local_epochs = int(config.get("local_epochs", 2))
        lr = float(config.get("lr", 1e-3))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        self.model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for _epoch in range(local_epochs):
            for batch_x, batch_y in self.train_loader:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(batch_x)
                    loss = self.criterion(logits, batch_y)

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(optimizer)
                self.scaler.update()

                batch_size = batch_x.size(0)
                total_loss += float(loss.item()) * batch_size
                preds = torch.argmax(logits, dim=1)
                correct += int((preds == batch_y).sum().item())
                total_samples += batch_size

        avg_loss = total_loss / max(1, total_samples)
        accuracy = correct / max(1, total_samples)

        # 2. Extract updated CPU NumPy weights and free 8GB VRAM cache
        updated_weights = get_parameters(self.model)
        clear_vram(self.device)

        return (
            updated_weights,
            len(self.train_loader.dataset),
            {
                "client_id": self.client_id,
                "train_loss": float(avg_loss),
                "train_accuracy": float(accuracy),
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

        fpr = 0.0
        if len(np.unique(y_true)) <= 2:
            tn, fp, _fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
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
        "--dry-run",
        action="store_true",
        help="Run 1 local fit + evaluate cycle on cuda:0 without connecting to a Flower server",
    )
    args = parser.parse_args()

    data_file = Path(args.data_path or f"data/processed/client_{args.client_id}_train.parquet")
    if not data_file.exists():
        raise FileNotFoundError(f"Partition file not found: {data_file.resolve()}")

    device = get_device(prefer_cuda=True)
    print(f"[*] Edge Node {args.client_id} | Device: {device} | Loading: {data_file}")

    train_loader, val_loader, input_dim, num_classes = create_data_loaders(
        parquet_path=data_file,
        batch_size=args.batch_size,
    )
    print(
        f"[*] Loaded {len(train_loader.dataset):,} train / {len(val_loader.dataset):,} val flows "
        f"({input_dim} features, {num_classes} classes)"
    )

    client = IDSEdgeClient(
        client_id=args.client_id,
        train_loader=train_loader,
        val_loader=val_loader,
        input_dim=input_dim,
        num_classes=max(2, num_classes),
        device=device,
    )

    if args.dry_run:
        print("[*] Running local dry-run (1 epoch fit + evaluation on GPU)...")
        init_params = client.get_parameters({})
        updated_params, n_train, train_metrics = client.fit(init_params, {"local_epochs": 1, "lr": 1e-3})
        val_loss, n_val, val_metrics = client.evaluate(updated_params, {})
        print(f"[OK] Dry-run Fit ({n_train:,} samples): {train_metrics}")
        print(f"[OK] Dry-run Eval ({n_val:,} samples, loss={val_loss:.4f}): {val_metrics}")
        return

    print(f"[*] Connecting to Flower server at {args.server_address}...")
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
    )


if __name__ == "__main__":
    main()
