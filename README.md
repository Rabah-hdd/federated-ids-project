# AEGIS-FL — Federated Privacy-Preserving Intrusion Detection System

A decentralized, privacy-preserving network Intrusion Detection System (IDS) built with **PyTorch**, **Flower (`FedAvg`)**, **Meta Opacus (`DP-SGD`)**, and a **Streamlit + Plotly SOC telemetry console**. Raw network flows remain isolated on edge nodes while model weight updates are aggregated across rounds, paired with client-side Differential Privacy and an interactive console for live simulation, inspection, and 3D visualization.

## Key Capabilities

* **Federated Orchestration (`Flower FedAvg`):** Supports both standalone multi-process gRPC execution (`--mode server`) and single-command simulation (`--mode simulation`) across partitioned edge datasets without exporting raw traffic.
* **Opacus-Compatible Neural Architecture (`src/model.py`):** Tabular MLP (`77 -> 128 -> 64 -> 15`) using `LayerNorm` and non-inplace `ReLU` so per-sample gradient hooks work cleanly without `BatchNorm` cross-sample leakage.
* **Local Differential Privacy (`src/privacy.py` & `src/client.py`):** Integrates `DP-SGD` (per-sample gradient clipping `C`, Gaussian noise multiplier `sigma`, Rényi-DP `epsilon` accounting at `delta = 1e-5`), automatic hook cleanup via `try/finally`, state-dict unwrapping, and automatic FP32 switching (disabling AMP when DP is active).
* **Checkpointing & Experiment Logging (`src/server.py`):** Saves best global checkpoints to `checkpoints/<run_name>_best.pt` and round-by-round telemetry to `results/<run_name>_history.json`, including accuracy, loss, weighted/macro F1, attack recall (TPR), FPR, TPR @ 1% FPR, and per-round `epsilon`.
* **SOC Telemetry & Simulation Console (`src/dashboard.py`):**
  * Dual **Dark** and **Light** themes with inline SVG symbols and high-contrast axes.
  * Executive KPI cards with round-history SVG sparklines, 360-degree SLA ring gauges, 6-axis security radar, and automated privacy/threat advisories.
  * Interactive 3D plots: **3D Federated Convergence Trajectory**, **3D PCA Traffic Feature Space**, and **3D Federated Network Topology**.
  * **Real-Time Simulation Runner** with live progress bar, live KPIs, live accuracy/loss charts, and streamed logs.
  * **Live Packet Inspector** for sampling benign/attack flows, injecting specific classes, tuning alert thresholds, and running batch CSV/Parquet scans.

## Repository Structure

```text
federated-ids-project/
├── checkpoints/               # Best saved global models (*.pt, gitignored)
├── data/
│   └── processed/             # client_{1,2,3}_train.parquet & global_test.parquet
├── results/                   # Per-run JSON telemetry logs (*_history.json)
├── src/
│   ├── client.py              # Flower NumPyClient, ParquetFlowDataset, Opacus DP-SGD loop
│   ├── dashboard.py           # Streamlit + Plotly SOC console & real-time runner
│   ├── model.py               # IDSModel MLP, parameter helpers, VRAM cleanup
│   ├── privacy.py             # DPConfig, ModuleValidator, PrivacyEngine wrapper & unwrap
│   └── server.py              # FedAvg strategy, checkpointing, JSON export, simulation/gRPC
├── .gitignore
└── README.md






Dataset & Hardware Profile

    Dataset: UNB CICIDS2017 (2,313,810 flows, 77 standardized features, 15 classes; global test split of 462,762 flows).

    Reference Hardware: Tested on Ubuntu with an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.4) and Python 3.12 inside .venv.

Setup
Bash

cd ~/federated-ids-project
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch flwr opacus streamlit plotly scikit-learn pandas pyarrow numpy

Usage
1. Verify Opacus DP-SGD & Client Dry-Run
Bash

python3.12 src/privacy.py
python3.12 src/client.py --client-id 1 --dry-run --dp --noise-multiplier 0.8 --max-grad-norm 1.0

2. Run Federated Experiments (Simulation Mode)
Bash

# Baseline (no DP)
python3.12 src/server.py --mode simulation --rounds 5 --run-name baseline

# Differential Privacy (DP-SGD)
python3.12 src/server.py --mode simulation --rounds 5 --dp --noise-multiplier 0.8 --max-grad-norm 1.0 --run-name dp_sgd

3. Run Standalone Multi-Process gRPC Mode

Terminal 1 (Server):
Bash

python3.12 src/server.py --mode server --rounds 5 --run-name grpc_baseline

Terminals 2–4 (Clients):
Bash

source .venv/bin/activate
python3.12 src/client.py --client-id 1
python3.12 src/client.py --client-id 2
python3.12 src/client.py --client-id 3

4. Launch the SOC Dashboard
Bash

streamlit run src/dashboard.py
