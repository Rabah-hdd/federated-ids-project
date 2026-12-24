"""
src/data_pipeline.py - Leak-Free Preprocessing & Federated Partitioning Pipeline
Fixes:
  - CRITICAL-2: Fits StandardScaler strictly on training split (zero test leakage)
  - HIGH-4: Persists LabelEncoder, StandardScaler, and explicit BENIGN class contract
  - MEDIUM-1: Supports both IID and Non-IID (Dirichlet) client partitioning
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
NUM_CLIENTS = 3
SEED = 42


def load_and_clean_data(raw_dir: str) -> pd.DataFrame:
    print(f"[*] Loading parquet files from {raw_dir}...")
    file_paths = sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))

    if not file_paths:
        raise FileNotFoundError(
            f"No .parquet files found in {raw_dir}. Please check your raw dataset directory."
        )

    df_list = [pd.read_parquet(file) for file in file_paths]
    df = pd.concat(df_list, ignore_index=True)
    print(f"[*] Original dataset shape: {df.shape}")

    # Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()

    # Handle infinite and missing values
    print("[*] Cleaning infinite and missing values...")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[*] Cleaned dataset shape: {df.shape}")

    return df


def resolve_benign_label(encoder: LabelEncoder) -> int:
    """Explicitly finds the integer ID for BENIGN instead of relying on alphabetical order."""
    for idx, cls_name in enumerate(encoder.classes_):
        if str(cls_name).strip().lower() == "benign":
            return int(idx)
    raise ValueError(f"'BENIGN' class not found in LabelEncoder classes: {list(encoder.classes_)}")


def partition_indices_iid(n_samples: int, num_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    return [chunk for chunk in np.array_split(indices, num_clients)]


def partition_indices_dirichlet(
    y: np.ndarray, num_clients: int, alpha: float, seed: int
) -> List[np.ndarray]:
    """Creates Non-IID client partitions using a Dirichlet distribution over class labels."""
    rng = np.random.default_rng(seed)
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        splits = (np.cumsum(proportions)[:-1] * len(cls_idx)).astype(int)
        for client_id, chunk in enumerate(np.split(cls_idx, splits)):
            client_indices[client_id].extend(chunk.tolist())

    result = []
    for idx_list in client_indices:
        arr = np.array(idx_list, dtype=np.int64)
        rng.shuffle(arr)
        result.append(arr)
    return result


def process_and_partition(
    df: pd.DataFrame,
    num_clients: int,
    processed_dir: str,
    partition_mode: str = "iid",
    alpha: float = 0.5,
    seed: int = SEED,
) -> None:
    if "Label" not in df.columns:
        raise KeyError("Column 'Label' not found in dataset columns. Check dataset schema.")

    feature_cols = [c for c in df.columns if c != "Label"]
    X_raw = df[feature_cols].to_numpy(dtype=np.float32)
    y_raw = df["Label"].astype(str).str.strip().to_numpy()

    # 1. Encode labels globally so every client and server shares the exact same class IDs
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_raw).astype(np.int64)
    benign_label = resolve_benign_label(encoder)
    num_classes = len(encoder.classes_)
    class_mapping: Dict[str, int] = {
        str(cls_name): int(idx) for idx, cls_name in enumerate(encoder.classes_)
    }

    # 2. Split Train / Global Test BEFORE scaling (prevents test-set leakage)
    print("[*] Splitting 80% Train / 20% Global Test (stratified, pre-scaling)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_encoded,
        test_size=0.2,
        random_state=seed,
        stratify=y_encoded,
    )

    # 3. Fit StandardScaler strictly on training data, then transform both splits
    print("[*] Fitting StandardScaler on training split only...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_raw).astype(np.float32)

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4. Save preprocessors and human-readable schema contract
    joblib.dump(
        {
            "scaler": scaler,
            "label_encoder": encoder,
            "feature_cols": feature_cols,
            "benign_label": benign_label,
            "num_classes": num_classes,
        },
        out_dir / "preprocessors.joblib",
    )

    schema = {
        "input_dim": len(feature_cols),
        "num_classes": num_classes,
        "benign_label": benign_label,
        "partition_mode": partition_mode,
        "dirichlet_alpha": alpha if partition_mode == "dirichlet" else None,
        "seed": seed,
        "feature_cols": feature_cols,
        "class_mapping": class_mapping,
    }
    with open(out_dir / "schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    print(
        f"[OK] Saved preprocessors.joblib & schema.json "
        f"({len(feature_cols)} features, {num_classes} classes, BENIGN={benign_label})"
    )

    # 5. Save Global Test Set with original feature names
    test_df = pd.DataFrame(X_test_scaled, columns=feature_cols)
    test_df["Label"] = y_test
    test_path = out_dir / "global_test.parquet"
    test_df.to_parquet(test_path, index=False)
    print(f"[OK] Saved {test_path} with shape {test_df.shape}")

    # 6. Partition training data across federated clients
    print(f"[*] Partitioning training data into {num_clients} clients (mode={partition_mode})...")
    if partition_mode == "dirichlet":
        client_splits = partition_indices_dirichlet(y_train, num_clients, alpha=alpha, seed=seed)
    else:
        client_splits = partition_indices_iid(len(X_train_scaled), num_clients, seed=seed)

    for i, idx in enumerate(client_splits, start=1):
        client_df = pd.DataFrame(X_train_scaled[idx], columns=feature_cols)
        client_df["Label"] = y_train[idx]
        client_path = out_dir / f"client_{i}_train.parquet"
        client_df.to_parquet(client_path, index=False)
        n_unique = int(client_df["Label"].nunique())
        print(f"[OK] Saved {client_path} with shape {client_df.shape} ({n_unique}/{num_classes} classes)")

    print("[OK] Leak-free data pipeline complete!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leak-free CICIDS2017 Federated Data Pipeline")
    parser.add_argument("--raw-dir", type=str, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=str, default=PROCESSED_DIR)
    parser.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--partition", type=str, choices=["iid", "dirichlet"], default="iid")
    parser.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha for Non-IID mode")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    dataset = load_and_clean_data(args.raw_dir)
    process_and_partition(
        df=dataset,
        num_clients=args.num_clients,
        processed_dir=args.processed_dir,
        partition_mode=args.partition,
        alpha=args.alpha,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
