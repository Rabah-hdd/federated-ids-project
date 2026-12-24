# AEGIS-FL — Federated Privacy-Preserving Intrusion Detection System

A decentralized, privacy-preserving network Intrusion Detection System (IDS) built with **PyTorch**, **Flower (`FedAvg`)**, **Meta Opacus (`DP-SGD`)**, and a **Streamlit + Plotly SOC telemetry console**. Raw network flows remain isolated on edge nodes while model weights are aggregated across federated rounds with client-side Differential Privacy.

## Key Features

* **Leak-Free Data Pipeline (`src/data_pipeline.py`):** Performs stratified 80/20 train/test splitting *before* fitting `StandardScaler` to eliminate test-set leakage, persists `preprocessors.joblib` and a global `schema.json` contract (`input_dim`, `num_classes`, explicit `BENIGN` label ID), and supports both **IID** and **Non-IID (Dirichlet)** client partitioning.
* **Cumulative Differential Privacy (`src/privacy.py` & `src/client.py`):** Integrates Meta Opacus `DP-SGD` (per-sample gradient clipping `C`, Gaussian noise `sigma`, Poisson sampling) with a **stateful Rényi-DP (RDP) accountant** persisted across rounds so reported `epsilon` tracks true cumulative privacy spend.
* **Imbalance-Aware Edge Training (`src/client.py`):** Uses square-root smoothed, capped class weights in `CrossEntropyLoss` to improve minority-class Macro-F1 on CICIDS2017 without destabilizing DP-SGD gradients, alongside seeded `DataLoader`s and automatic FP32 switching under DP.
* **Safe Checkpointing & Local-First Server (`src/server.py`):** Defaults to `127.0.0.1:8080`, enforces the global `schema.json` contract across server and clients, saves tensors-only checkpoints (`checkpoints/<run>_best.pt`, compatible with `torch.load(..., weights_only=True)`) with sidecar `.meta.json` files, and logs round-by-round telemetry to `results/<run>_history.json`.
* **SOC Telemetry & Live Simulation Console (`src/dashboard.py`):** Dual Dark/Light theme dashboard with KPI sparklines, 360-degree SLA ring gauges, 6-axis security radar, 3D convergence & PCA flow space plots, live packet inspector, and a real-time simulation runner.

## Repository Structure

```text
federated-ids-project/
├── checkpoints/               # Tensors-only best models (*.pt) + *.meta.json (gitignored)
├── data/
│   ├── raw/                   # Raw UNB CICIDS2017 daily parquet files (gitignored)
│   └── processed/             # client_{1,2,3}_train.parquet, global_test.parquet, schema.json
├── results/                   # Per-run JSON telemetry logs (*_history.json)
├── src/
│   ├── data_pipeline.py       # Leak-free scaling, schema contract & IID/Dirichlet partitioning
│   ├── model.py               # Opacus-safe IDSModel MLP (LayerNorm + non-inplace ReLU)
│   ├── privacy.py             # DPConfig, ModuleValidator, stateful RDP accountant helpers
│   ├── client.py              # Flower NumPyClient, class-weighted loss, cumulative DP-SGD
│   ├── server.py              # FedAvg strategy, safe checkpointing, gRPC & simulation modes
│   └── dashboard.py           # Streamlit + Plotly SOC console & real-time runner
├── tests/                     # Unit & regression tests
├── requirements.txt
├── LICENSE
└── README.md


# 1. Create virtual environment & install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Run leak-free preprocessing & partitioning (IID or Dirichlet Non-IID)
python3.12 src/data_pipeline.py --partition iid
# Optional Non-IID: python3.12 src/data_pipeline.py --partition dirichlet --alpha 0.5

# 3. Verify cumulative DP-SGD accounting
python3.12 src/privacy.py
python3.12 src/client.py --client-id 1 --dry-run --dp --noise-multiplier 0.8 --max-grad-norm 1.0

# 4. Run Federated Simulations (Baseline vs. DP-SGD)
python3.12 src/server.py --mode simulation --rounds 5 --run-name baseline
python3.12 src/server.py --mode simulation --rounds 5 --dp --noise-multiplier 0.8 --max-grad-norm 1.0 --run-name dp_sgd

# 5. Launch the SOC Telemetry Dashboard
streamlit run src/dashboard.py
