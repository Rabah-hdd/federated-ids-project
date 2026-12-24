"""
src/dashboard.py - Executive SOC & MLOps Console for Federated Privacy-Preserving IDS
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
import streamlit as st
import torch

try:
    from src.model import IDSModel, get_device
except ImportError:
    from model import IDSModel, get_device

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_SCHEMA_PATH = PROCESSED_DIR / "schema.json"
DEFAULT_TEST_PARQUET = PROCESSED_DIR / "global_test.parquet"

st.set_page_config(
    page_title="AEGIS-FL · Federated IDS Console",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Unified Design Tokens (Linear / Vercel / Grafana-Inspired Dual Themes)
# ---------------------------------------------------------------------------
THEMES: Dict[str, Dict[str, str]] = {
    "Dark": {
        "bg": "#090A0F",
        "sidebar_bg": "#0D0F16",
        "surface": "#12151F",
        "surface_subtle": "#181C28",
        "input_bg": "#151924",
        "border": "#242938",
        "border_hover": "#3B4259",
        "text": "#F3F4F6",
        "muted": "#9CA3AF",
        "primary": "#6366F1",       # Indigo CTA
        "primary_hover": "#4F46E5",
        "accent": "#38BDF8",        # Sky telemetry
        "accent_alt": "#A855F7",    # Purple privacy / epsilon
        "success": "#10B981",       # Emerald healthy / benign
        "warning": "#F59E0B",       # Amber caution
        "danger": "#F43F5E",        # Rose intrusion / alert
        "grid": "rgba(255, 255, 255, 0.07)",
        "axis_line": "#2D3348",
        "shadow": "0 1px 3px rgba(0, 0, 0, 0.35)",
        "pill_bg": "rgba(255, 255, 255, 0.04)",
        "plotly_template": "plotly_dark",
    },
    "Light": {
        "bg": "#FAFAFB",
        "sidebar_bg": "#F4F5F7",
        "surface": "#FFFFFF",
        "surface_subtle": "#F4F5F7",
        "input_bg": "#FFFFFF",
        "border": "#E4E6EB",
        "border_hover": "#C5C9D3",
        "text": "#111827",
        "muted": "#4B5563",
        "primary": "#4F46E5",
        "primary_hover": "#4338CA",
        "accent": "#0284C7",
        "accent_alt": "#7C3AED",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#E11D48",
        "grid": "rgba(17, 24, 39, 0.07)",
        "axis_line": "#D1D5DB",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
        "pill_bg": "#F4F5F7",
        "plotly_template": "plotly_white",
    },
}

NAV_ITEMS = [
    "Overview",
    "Simulation Runner",
    "Packet Inspector",
    "Topology & Audit",
]


# ---------------------------------------------------------------------------
# Typography, Theme CSS & Minimal Micro-Visual Helpers
# ---------------------------------------------------------------------------
def inject_theme_css(t: Dict[str, str]) -> None:
    st.html(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {t["sidebar_bg"]};
            border-right: 1px solid {t["border"]};
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div {{
            color: {t["text"]};
        }}
        .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
            color: {t["text"]};
        }}
        .stApp [data-testid="stCaptionContainer"] p {{
            color: {t["muted"]};
        }}
        /* Subtle 1px borders on native Streamlit bordered containers */
        div[data-testid="stVerticalBlockBorderWrapper"] > div {{
            border-color: {t["border"]} !important;
            background-color: {t["surface"]};
            border-radius: 10px;
            box-shadow: {t["shadow"]};
        }}
        /* Inputs & selects */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input {{
            background-color: {t["input_bg"]} !important;
            border-color: {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {{
            color: {t["text"]} !important;
        }}
        /* Code blocks & logs strictly monospace */
        code, pre, [data-testid="stCode"] code {{
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
        }}
        /* Tabs refinement */
        button[data-baseweb="tab"] {{
            font-family: 'Inter', sans-serif !important;
            font-weight: 500 !important;
            font-size: 0.875rem !important;
            color: {t["muted"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {t["text"]} !important;
            font-weight: 600 !important;
        }}
        /* Primary vs secondary buttons */
        button[kind="primary"] {{
            background-color: {t["primary"]} !important;
            border-color: {t["primary"]} !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        button[kind="primary"]:hover {{
            background-color: {t["primary_hover"]} !important;
            border-color: {t["primary_hover"]} !important;
        }}
        button[kind="secondary"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        button[kind="secondary"]:hover {{
            border-color: {t["border_hover"]} !important;
        }}
        /* Sidebar vertical nav styling */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 4px;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"] {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 7px 10px;
            margin: 0 !important;
            font-size: 0.86rem;
            font-weight: 500;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {{
            background: {t["surface_subtle"]};
            border-color: {t["border"]};
        }}
        /* Clean Top Executive Header Bar */
        .aegis-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 10px;
            padding: 14px 20px;
            margin-bottom: 18px;
            box-shadow: {t["shadow"]};
        }}
        .aegis-header-left {{
            display: flex;
            flex-direction: column;
            gap: 2px;
        }}
        .aegis-header-title {{
            font-size: 1.08rem;
            font-weight: 600;
            letter-spacing: -0.015em;
            color: {t["text"]};
            margin: 0;
        }}
        .aegis-header-sub {{
            font-size: 0.8rem;
            color: {t["muted"]};
        }}
        .aegis-pill-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
        }}
        .aegis-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            background: {t["pill_bg"]};
            border: 1px solid {t["border"]};
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 500;
            color: {t["text"]};
            white-space: nowrap;
        }}
        .aegis-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}
        /* KPI Cards */
        .kpi-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 10px;
            padding: 14px 16px 12px 16px;
            box-shadow: {t["shadow"]};
            transition: border-color 0.15s ease;
            height: 100%;
        }}
        .kpi-card:hover {{
            border-color: {t["border_hover"]};
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 500;
            color: {t["muted"]};
        }}
        .kpi-accent-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.45rem;
            font-weight: 600;
            color: {t["text"]};
            margin-top: 6px;
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-delta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            font-weight: 500;
            margin-top: 4px;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-spark {{
            margin-top: 10px;
        }}
        /* Advisory & Audit Cards */
        .adv-item {{
            display: flex;
            flex-direction: column;
            gap: 4px;
            padding: 11px 14px;
            border-radius: 8px;
            background: {t["surface_subtle"]};
            border: 1px solid {t["border"]};
            border-left: 3px solid var(--adv-color);
            margin-bottom: 8px;
        }}
        .adv-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }}
        .adv-title {{
            font-size: 0.85rem;
            font-weight: 600;
            color: {t["text"]};
        }}
        .adv-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            font-weight: 600;
            padding: 2px 7px;
            border-radius: 999px;
            color: var(--adv-color);
            border: 1px solid var(--adv-color);
        }}
        .adv-desc {{
            font-size: 0.79rem;
            color: {t["muted"]};
            line-height: 1.45;
        }}
        /* Verdict Banner */
        .verdict-banner {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-left: 4px solid var(--v-color);
            border-radius: 10px;
            padding: 16px 20px;
            margin: 10px 0 16px 0;
            box-shadow: {t["shadow"]};
        }}
        .verdict-row {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }}
        .verdict-badge {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
            color: var(--v-color);
            border: 1px solid var(--v-color);
            background: {t["pill_bg"]};
        }}
        .verdict-title {{
            font-size: 1.05rem;
            font-weight: 600;
            color: {t["text"]};
            margin-top: 4px;
        }}
        .verdict-meta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            color: {t["muted"]};
            margin-top: 3px;
        }}
        .conf-track {{
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: {t["surface_subtle"]};
            border: 1px solid {t["border"]};
            margin-top: 12px;
            position: relative;
            overflow: hidden;
        }}
        .conf-fill {{
            height: 100%;
            border-radius: 999px;
            background: var(--v-color);
        }}
        .mono {{
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }}
        </style>
        """
    )


def sparkline_svg(values: List[float], color: str, width: int = 180, height: int = 28) -> str:
    """Generates a clean inline SVG sparkline from round-level telemetry."""
    if not values or len(values) < 2:
        y = height / 2
        return (
            f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
            f'<line x1="0" y1="{y}" x2="{width}" y2="{y}" stroke="{color}" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.45"/>'
            "</svg>"
        )
    vmin, vmax = min(values), max(values)
    span = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0
    pad = 3
    pts = []
    for i, v in enumerate(values):
        x = (i / (len(values) - 1)) * width
        y = height - pad - ((v - vmin) / span) * (height - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    area = f"0,{height} {poly} {width},{height}"
    return (
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
        f'<polygon points="{area}" fill="{color}" fill-opacity="0.12"/>'
        f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )


def kpi_card(
    label: str,
    value: str,
    delta: str,
    accent: str,
    delta_color: str,
    spark_values: List[float],
    t: Dict[str, str],
) -> None:
    st.html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-accent-dot" style="background:{accent};"></span>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta" style="color:{delta_color};">{delta}</div>
            <div class="kpi-spark">{sparkline_svg(spark_values, accent)}</div>
        </div>
        """
    )


def render_top_header(
    view_name: str,
    subtitle: str,
    active_run: Optional[str],
    chosen_ckpt: Optional[str],
    dp_enabled: bool,
    eps_val: Optional[float],
    device_label: str,
    t: Dict[str, str],
) -> None:
    dp_color = t["success"] if dp_enabled else t["warning"]
    if dp_enabled and eps_val is not None and eps_val > 0:
        dp_text = f"DP-SGD ON · ε={eps_val:.4f}"
    elif dp_enabled:
        dp_text = "DP-SGD ON"
    else:
        dp_text = "DP-SGD OFF"

    run_text = active_run if active_run else "no run selected"
    ckpt_text = chosen_ckpt if chosen_ckpt else "no checkpoint"

    st.html(
        f"""
        <div class="aegis-header">
            <div class="aegis-header-left">
                <h1 class="aegis-header-title">AEGIS-FL · {view_name}</h1>
                <div class="aegis-header-sub">{subtitle}</div>
            </div>
            <div class="aegis-pill-row">
                <span class="aegis-pill">
                    <span class="aegis-dot" style="background:{t['accent']};"></span>
                    Run: {run_text}
                </span>
                <span class="aegis-pill">
                    <span class="aegis-dot" style="background:{dp_color};"></span>
                    {dp_text}
                </span>
                <span class="aegis-pill">
                    <span class="aegis-dot" style="background:{t['primary']};"></span>
                    Ckpt: {ckpt_text}
                </span>
                <span class="aegis-pill">
                    <span class="aegis-dot" style="background:{t['muted']};"></span>
                    {device_label}
                </span>
            </div>
        </div>
        """
    )


def style_plotly_2d(
    fig: go.Figure,
    t: Dict[str, str],
    height: int = 320,
    hovermode: str = "x unified",
) -> go.Figure:
    fig.update_layout(
        template=t["plotly_template"],
        height=height,
        margin=dict(l=16, r=16, t=28, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor=t["surface_subtle"],
            bordercolor=t["border"],
            font=dict(family="JetBrains Mono, monospace", size=11, color=t["text"]),
        ),
        font=dict(family="Inter, sans-serif", size=12, color=t["text"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=t["muted"]),
        ),
        xaxis=dict(
            showline=True,
            linecolor=t["axis_line"],
            linewidth=1,
            gridcolor=t["grid"],
            zeroline=False,
            tickfont=dict(family="JetBrains Mono, monospace", color=t["muted"], size=10),
            title_font=dict(family="Inter, sans-serif", color=t["muted"], size=11),
        ),
        yaxis=dict(
            showline=False,
            gridcolor=t["grid"],
            zeroline=False,
            tickfont=dict(family="JetBrains Mono, monospace", color=t["muted"], size=10),
            title_font=dict(family="Inter, sans-serif", color=t["muted"], size=11),
        ),
    )
    return fig


def scene_axis_style(title: str, t: Dict[str, str]) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family="Inter, sans-serif", color=t["muted"], size=11)),
        tickfont=dict(family="JetBrains Mono, monospace", color=t["muted"], size=9),
        showbackground=True,
        backgroundcolor=t["surface_subtle"],
        gridcolor=t["grid"],
        showline=True,
        linecolor=t["axis_line"],
        zerolinecolor=t["axis_line"],
    )


def format_class_label(cls_id: int, id_to_name: Dict[int, str]) -> str:
    raw = id_to_name.get(cls_id, f"Class {cls_id}")
    cleaned = raw.replace("\ufffd", "-").strip()
    return f"{cls_id} · {cleaned}"


def extract_batch_features(
    df_batch: pd.DataFrame,
    expected_dim: int,
    schema_features: List[str],
    benign_label: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """Validate and align uploaded CSV/Parquet columns to model input_dim."""
    label_candidates = [
        col for col in df_batch.columns if col.strip().lower() in ("label", "attack", "target", "class")
    ]
    y_true: Optional[np.ndarray] = None
    if label_candidates:
        lcol = label_candidates[0]
        if pd.api.types.is_numeric_dtype(df_batch[lcol]):
            y_true = df_batch[lcol].to_numpy(dtype=np.int64)

    if schema_features and all(col in df_batch.columns for col in schema_features):
        feat_df = df_batch[schema_features]
        return feat_df.to_numpy(dtype=np.float32), y_true, None

    candidate_cols = [col for col in df_batch.columns if col not in label_candidates]
    numeric_cols = [col for col in candidate_cols if pd.api.types.is_numeric_dtype(df_batch[col])]
    if len(numeric_cols) == expected_dim:
        return df_batch[numeric_cols].to_numpy(dtype=np.float32), y_true, None

    return (
        None,
        None,
        f"Expected {expected_dim} numeric feature columns (found {len(numeric_cols)} numeric non-label columns). "
        f"Ensure uploaded data matches the standardized {expected_dim}D schema.",
    )


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders (Newest-First, Safe Deserialization Enforced)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=5)
def load_all_histories() -> Dict[str, Dict[str, Any]]:
    histories: Dict[str, Dict[str, Any]] = {}
    if not RESULTS_DIR.exists():
        return histories
    paths = sorted(RESULTS_DIR.glob("*_history.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            run_name = data.get("run_name", path.stem.replace("_history", ""))
            histories[run_name] = data
        except Exception:
            continue
    return histories


@st.cache_resource
def load_checkpoint(checkpoint_path: str) -> Tuple[IDSModel, Dict[str, Any], torch.device]:
    device = get_device(prefer_cuda=True)
    ckpt_path = Path(checkpoint_path)
    meta_path = ckpt_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing sidecar metadata '{meta_path.name}'. Legacy checkpoints without .meta.json are blocked."
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta: Dict[str, Any] = json.load(f)

    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = IDSModel(
        input_dim=int(meta["input_dim"]),
        hidden_dims=tuple(meta.get("hidden_dims", (128, 64))),
        num_classes=int(meta["num_classes"]),
        dropout_rate=0.0,
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, meta, device


@st.cache_data(ttl=10)
def load_data_telemetry_summary() -> Dict[str, Any]:
    schema: Dict[str, Any] = {}
    if DEFAULT_SCHEMA_PATH.exists():
        try:
            with open(DEFAULT_SCHEMA_PATH, "r", encoding="utf-8") as f:
                schema = json.load(f)
        except Exception:
            schema = {}

    client_rows: Dict[str, int] = {}
    if PROCESSED_DIR.exists():
        for p in sorted(PROCESSED_DIR.glob("client_*_train.parquet")):
            try:
                client_rows[p.stem] = int(pq.read_metadata(p).num_rows)
            except Exception:
                continue

    test_rows = 0
    if DEFAULT_TEST_PARQUET.exists():
        try:
            test_rows = int(pq.read_metadata(DEFAULT_TEST_PARQUET).num_rows)
        except Exception:
            test_rows = 0

    raw_mapping = schema.get("class_mapping", {})
    id_to_name: Dict[int, str] = {}
    for name, idx in raw_mapping.items():
        try:
            id_to_name[int(idx)] = str(name)
        except Exception:
            continue

    total_train_rows = sum(client_rows.values())
    return {
        "schema": schema,
        "feature_cols": list(schema.get("feature_cols", [])),
        "id_to_name": id_to_name,
        "input_dim": int(schema.get("input_dim", 77)),
        "num_classes": int(schema.get("num_classes", 15)),
        "benign_label": int(schema.get("benign_label", 0)),
        "partition_mode": schema.get("partition_mode"),
        "dirichlet_alpha": schema.get("dirichlet_alpha"),
        "client_rows": client_rows,
        "total_train_rows": total_train_rows,
        "test_rows": test_rows,
        "total_flows": total_train_rows + test_rows,
    }


@st.cache_data
def load_test_sample(
    parquet_path: str, max_rows: int = 40_000
) -> Tuple[pd.DataFrame, str, List[str], PCA, np.ndarray]:
    df = pd.read_parquet(parquet_path)
    candidates = [
        col for col in df.columns if col.strip().lower() in ("label", "attack", "target", "class")
    ]
    label_col = candidates[0] if candidates else df.columns[-1]
    feature_cols = [col for col in df.columns if col != label_col]

    if len(df) > max_rows:
        parts = []
        for _cls, group in df.groupby(label_col):
            take = min(len(group), max(150, int(max_rows * len(group) / len(df))))
            parts.append(group.sample(n=take, random_state=42))
        df = pd.concat(parts, ignore_index=True)

    viz_df = df.sample(n=min(1800, len(df)), random_state=42)
    pca = PCA(n_components=3, random_state=42)
    pca.fit(viz_df[feature_cols].to_numpy(dtype=np.float32))
    coords_3d = pca.transform(viz_df[feature_cols].to_numpy(dtype=np.float32))
    viz_labels = viz_df[label_col].to_numpy(dtype=np.int64)
    manifold_pack = np.column_stack([coords_3d, viz_labels])
    return df, label_col, feature_cols, pca, manifold_pack


def predict_flows(
    model: IDSModel,
    features: np.ndarray,
    device: torch.device,
    benign_label: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    x_tensor = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    preds = np.argmax(probs, axis=1)
    attack_probs = 1.0 - probs[:, benign_label]
    return preds, probs, attack_probs, latency_ms


# ---------------------------------------------------------------------------
# Preload Discoveries & Minimal Focused Sidebar
# ---------------------------------------------------------------------------
histories = load_all_histories()
data_summary = load_data_telemetry_summary()
id_to_name: Dict[int, str] = data_summary.get("id_to_name", {})

all_pt_files = (
    sorted(CHECKPOINTS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if CHECKPOINTS_DIR.exists()
    else []
)
available_ckpts = [p for p in all_pt_files if p.with_suffix(".meta.json").exists()]
legacy_ckpts = [p for p in all_pt_files if not p.with_suffix(".meta.json").exists()]

with st.sidebar:
    st.markdown("**AEGIS-FL** · SOC & MLOps Console")
    st.caption("Federated Privacy-Preserving IDS")

    theme_mode = st.segmented_control(
        "Theme",
        options=["Dark", "Light"],
        default="Dark",
        required=True,
        key="theme_mode",
        width="stretch",
    )
    t = THEMES[theme_mode or "Dark"]
    inject_theme_css(t)

    nav_page = st.radio(
        "Workspace",
        options=NAV_ITEMS,
        index=0,
        key="nav_page",
    )

    history_names = list(histories.keys())
    selected_run_name: Optional[str] = None
    if history_names:
        selected_run_name = st.selectbox(
            "Active history run",
            options=history_names,
            index=0,
            key="active_history_run",
        )
    else:
        st.caption("No experiment logs in `results/`.")

    chosen_name: Optional[str] = None
    model: Optional[IDSModel] = None
    ckpt_meta: Dict[str, Any] = {}
    device = get_device(prefer_cuda=True)

    if available_ckpts:
        ckpt_names = [p.name for p in available_ckpts]
        chosen_name = st.selectbox(
            "Active checkpoint",
            options=ckpt_names,
            index=0,
            key="active_checkpoint",
        )
        model, ckpt_meta, device = load_checkpoint(str(CHECKPOINTS_DIR / chosen_name))
    else:
        st.warning(
            "No verified `.pt` + `.meta.json` checkpoints available.",
            title="Checkpoint missing",
            icon=":material/warning:",
        )

    if legacy_ckpts:
        st.badge(
            f"{len(legacy_ckpts)} legacy .pt excluded",
            icon=":material/verified_user:",
            color="orange",
            help="Checkpoints missing a .meta.json sidecar are excluded because weights_only=True is strictly enforced.",
        )

    if st.button("Refresh telemetry", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Derive Header Telemetry Context
# ---------------------------------------------------------------------------
active_payload = histories.get(selected_run_name, {}) if selected_run_name else {}
active_rounds = active_payload.get("rounds", [])
active_latest_eps = float(active_rounds[-1].get("max_epsilon", 0.0)) if active_rounds else None

if nav_page == "Overview" and selected_run_name:
    header_dp_on = bool(active_payload.get("dp_enabled", False))
    header_eps = active_latest_eps
else:
    header_dp_on = bool(ckpt_meta.get("dp_enabled", False))
    header_eps = float(ckpt_meta.get("epsilon", 0.0)) if ckpt_meta else None

view_subtitles = {
    "Overview": "Model convergence, detection SLAs, and cumulative differential privacy telemetry",
    "Simulation Runner": "Configure, launch, and observe live Flower federated training rounds",
    "Packet Inspector": "Real-time single-flow inspection and batch CSV/Parquet intrusion scanning",
    "Topology & Audit": "Federated architecture, dynamic partition counts, and security posture audit",
}

render_top_header(
    view_name=nav_page,
    subtitle=view_subtitles[nav_page],
    active_run=selected_run_name,
    chosen_ckpt=chosen_name,
    dp_enabled=header_dp_on,
    eps_val=header_eps,
    device_label=str(device).upper(),
    t=t,
)


# ===========================================================================
# WORKFLOW 1: COMMAND OVERVIEW
# ===========================================================================
if nav_page == "Overview":
    if not histories:
        st.info(
            "No experiment JSON logs found in `results/`. Switch to **Simulation Runner** to execute a federated run.",
            title="No telemetry yet",
            icon=":material/info:",
        )
    else:
        rows: List[Dict[str, Any]] = []
        summary_rows: List[Dict[str, Any]] = []
        for run_name, payload in histories.items():
            rounds_list = payload.get("rounds", [])
            if not rounds_list:
                continue
            label = (
                f"{run_name} (DP σ={payload.get('noise_multiplier')})"
                if payload.get("dp_enabled")
                else f"{run_name} (Baseline)"
            )
            for r in rounds_list:
                rows.append({"Run": label, "run_key": run_name, **r})

            last = rounds_list[-1]
            summary_rows.append(
                {
                    "run_key": run_name,
                    "Experiment": label,
                    "Round": int(last["round"]),
                    "Accuracy (%)": round(last["accuracy"] * 100, 2),
                    "Macro-F1": round(last["macro_f1"], 4),
                    "Weighted-F1": round(last["weighted_f1"], 4),
                    "Attack TPR (%)": round(last["attack_tpr"] * 100, 2),
                    "TPR @ 1% FPR (%)": round(last["tpr_at_1pct_fpr"] * 100, 2),
                    "FPR (%)": round(last["fpr"] * 100, 3),
                    "Loss": round(last["loss"], 4),
                    "Cumulative ε": round(last.get("max_epsilon", 0.0), 4),
                }
            )

        df_hist = pd.DataFrame(rows)
        df_summary = pd.DataFrame(summary_rows)

        matched_rows = (
            df_summary[df_summary["run_key"] == selected_run_name]
            if selected_run_name
            else pd.DataFrame()
        )
        active_row = matched_rows.iloc[0] if not matched_rows.empty else df_summary.iloc[0]
        active_series = df_hist[(df_hist["run_key"] == active_row["run_key"]) & (df_hist["round"] > 0)]
        active_run_payload = histories.get(active_row["run_key"], {})
        active_delta = float(active_run_payload.get("target_delta", 1e-5))
        active_dp_enabled = bool(active_run_payload.get("dp_enabled", False))

        base_df = df_summary[df_summary["Cumulative ε"] == 0]
        base_row = base_df.iloc[0] if not base_df.empty else None
        show_delta = (base_row is not None) and (active_row["run_key"] != base_row["run_key"])

        # Top KPI Row: 5 high-signal cards
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            d_acc = (
                f"{active_row['Accuracy (%)'] - base_row['Accuracy (%)']:+.2f}% vs baseline"
                if show_delta
                else f"Round {active_row['Round']} final"
            )
            kpi_card(
                "Global Accuracy",
                f"{active_row['Accuracy (%)']:.2f}%",
                d_acc,
                t["accent"],
                t["success"] if (not show_delta or active_row["Accuracy (%)"] >= base_row["Accuracy (%)"] - 1.0) else t["warning"],
                (active_series["accuracy"] * 100).tolist(),
                t,
            )
        with k2:
            d_f1 = (
                f"{active_row['Macro-F1'] - base_row['Macro-F1']:+.4f} vs baseline"
                if show_delta
                else f"{int(active_run_payload.get('num_classes', data_summary['num_classes']))} traffic classes"
            )
            kpi_card(
                "Macro-F1",
                f"{active_row['Macro-F1']:.4f}",
                d_f1,
                t["primary"],
                t["muted"] if not show_delta else (t["success"] if active_row["Macro-F1"] >= base_row["Macro-F1"] else t["warning"]),
                active_series["macro_f1"].tolist(),
                t,
            )
        with k3:
            d_tpr = (
                f"{active_row['Attack TPR (%)'] - base_row['Attack TPR (%)']:+.2f}% vs baseline"
                if show_delta
                else f"TPR@1%FPR: {active_row['TPR @ 1% FPR (%)']:.1f}%"
            )
            kpi_card(
                "Attack Recall (TPR)",
                f"{active_row['Attack TPR (%)']:.2f}%",
                d_tpr,
                t["danger"],
                t["muted"] if not show_delta else (t["success"] if active_row["Attack TPR (%)"] >= base_row["Attack TPR (%)"] else t["warning"]),
                (active_series["attack_tpr"] * 100).tolist(),
                t,
            )
        with k4:
            fpr_diff = (active_row["FPR (%)"] - base_row["FPR (%)"]) if show_delta else 0.0
            d_fpr = f"{fpr_diff:+.3f}% vs baseline" if show_delta else "Benign false alarms"
            kpi_card(
                "FPR",
                f"{active_row['FPR (%)']:.3f}%",
                d_fpr,
                t["success"],
                t["success"] if fpr_diff <= 0 else t["danger"],
                (active_series["fpr"] * 100).tolist(),
                t,
            )
        with k5:
            eps_val = float(active_row["Cumulative ε"])
            eps_spark = active_series["max_epsilon"].tolist() if "max_epsilon" in active_series else []
            eps_delta_color = (
                t["danger"] if eps_val > 5.0 else (t["success"] if active_dp_enabled else t["warning"])
            )
            kpi_card(
                "Cumulative ε",
                f"ε = {eps_val:.4f}" if active_dp_enabled else "DP-SGD OFF",
                f"Cumulative RDP (δ={active_delta:.0E})" if active_dp_enabled else "Unprotected baseline",
                t["accent_alt"],
                eps_delta_color,
                eps_spark,
                t,
            )

        st.space("small")

        # Compact inline chart options bar + checkpoint/dataset metadata drawer
        ctrl_left, ctrl_right = st.columns([2, 1], vertical_alignment="center")
        with ctrl_left:
            skip_r0 = st.toggle(
                "Hide Round 0 initialization noise",
                value=True,
                key="overview_skip_r0",
            )
        with ctrl_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                with st.popover("Run & checkpoint metadata", icon=":material/info:"):
                    st.markdown(f"**Active run:** `{active_row['run_key']}`")
                    st.markdown(f"**Active checkpoint:** `{chosen_name or 'None'}`")
                    st.markdown(
                        f"**Schema:** `{data_summary['input_dim']}D` features · `{data_summary['num_classes']}` classes · "
                        f"Partition `{str(data_summary.get('partition_mode') or 'unknown').upper()}`"
                    )
                    if ckpt_meta:
                        st.markdown(
                            f"**Checkpoint round:** `{ckpt_meta.get('round', 'N/A')}` · "
                            f"Compute: `{str(device).upper()}`"
                        )
                        if ckpt_meta.get("dp_enabled"):
                            st.markdown(
                                f"**Checkpoint DP:** `ε = {float(ckpt_meta.get('epsilon', 0.0)):.4f}` · "
                                f"`σ = {ckpt_meta.get('noise_multiplier')}` · `C = {ckpt_meta.get('max_grad_norm')}`"
                            )

        df_plot = df_hist[df_hist["round"] > 0].copy() if skip_r0 else df_hist.copy()
        df_plot["accuracy_pct"] = df_plot["accuracy"] * 100
        df_plot["macro_f1_pct"] = df_plot["macro_f1"] * 100
        df_plot["tpr_pct"] = df_plot["attack_tpr"] * 100
        df_plot["fpr_pct"] = df_plot["fpr"] * 100
        palette = [t["accent"], t["primary"], t["danger"], t["success"], t["accent_alt"], t["warning"]]

        tab_perf, tab_priv, tab_3d = st.tabs(
            [
                ":material/monitoring: Performance",
                ":material/shield_lock: Privacy vs. Utility",
                ":material/view_in_ar: 3D Views",
            ]
        )

        # ---- TAB 1: Performance ----
        with tab_perf:
            c_left, c_right = st.columns(2)
            with c_left:
                with st.container(border=True):
                    st.markdown("**Global accuracy convergence**")
                    st.caption("Evaluation accuracy across FedAvg communication rounds")
                    fig_acc = go.Figure()
                    for idx, (_run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                        rkey = grp["run_key"].iloc[0]
                        is_selected = rkey == active_row["run_key"]
                        fig_acc.add_trace(
                            go.Scatter(
                                x=grp["round"],
                                y=grp["accuracy_pct"],
                                mode="lines+markers",
                                name=rkey,
                                line=dict(
                                    color=palette[idx % len(palette)],
                                    width=3.0 if is_selected else 1.8,
                                ),
                                marker=dict(size=6 if is_selected else 4),
                                opacity=1.0 if is_selected else 0.72,
                                hovertemplate="Round %{x}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                            )
                        )
                    fig_acc.update_xaxes(title_text="Federated round", dtick=1)
                    fig_acc.update_yaxes(title_text="Accuracy (%)")
                    st.plotly_chart(
                        style_plotly_2d(fig_acc, t, height=300),
                        width="stretch",
                        theme=None,
                        alt="Global accuracy convergence across federated rounds",
                    )

            with c_right:
                with st.container(border=True):
                    st.markdown("**Cross-entropy loss decay**")
                    st.caption("Global test loss per communication round")
                    fig_loss = go.Figure()
                    for idx, (_run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                        rkey = grp["run_key"].iloc[0]
                        is_selected = rkey == active_row["run_key"]
                        fig_loss.add_trace(
                            go.Scatter(
                                x=grp["round"],
                                y=grp["loss"],
                                mode="lines+markers",
                                name=rkey,
                                line=dict(
                                    color=palette[idx % len(palette)],
                                    width=3.0 if is_selected else 1.8,
                                ),
                                marker=dict(size=6 if is_selected else 4),
                                opacity=1.0 if is_selected else 0.72,
                                hovertemplate="Round %{x}: %{y:.4f}<extra>%{fullData.name}</extra>",
                            )
                        )
                    fig_loss.update_xaxes(title_text="Federated round", dtick=1)
                    fig_loss.update_yaxes(title_text="Cross-entropy loss")
                    st.plotly_chart(
                        style_plotly_2d(fig_loss, t, height=300),
                        width="stretch",
                        theme=None,
                        alt="Global cross-entropy loss decay across federated rounds",
                    )

            c_det, c_adv = st.columns([1.15, 1.0])
            with c_det:
                with st.container(border=True):
                    st.markdown("**Attack recall (TPR) & Macro-F1**")
                    st.caption("Intrusion sensitivity alongside multi-class balance")
                    fig_det = go.Figure()
                    for idx, (_run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                        rkey = grp["run_key"].iloc[0]
                        is_selected = rkey == active_row["run_key"]
                        color = palette[idx % len(palette)]
                        fig_det.add_trace(
                            go.Scatter(
                                x=grp["round"],
                                y=grp["tpr_pct"],
                                mode="lines+markers",
                                name=f"{rkey} · TPR",
                                line=dict(color=color, width=2.8 if is_selected else 1.6),
                                opacity=1.0 if is_selected else 0.65,
                                hovertemplate="Round %{x}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                            )
                        )
                    fig_det.add_trace(
                        go.Scatter(
                            x=active_series["round"] if skip_r0 else df_hist[df_hist["run_key"] == active_row["run_key"]]["round"],
                            y=(active_series["macro_f1"] * 100) if skip_r0 else (df_hist[df_hist["run_key"] == active_row["run_key"]]["macro_f1"] * 100),
                            mode="lines+markers",
                            name=f"{active_row['run_key']} · Macro-F1 (%)",
                            line=dict(color=t["accent_alt"], width=2.4, dash="dot"),
                            hovertemplate="Round %{x}: %{y:.2f}%<extra>%{fullData.name}</extra>",
                        )
                    )
                    fig_det.update_xaxes(title_text="Federated round", dtick=1)
                    fig_det.update_yaxes(title_text="Score (%)")
                    st.plotly_chart(
                        style_plotly_2d(fig_det, t, height=320),
                        width="stretch",
                        theme=None,
                        alt="Attack recall TPR across runs and active run Macro-F1",
                    )

            with c_adv:
                with st.container(border=True):
                    st.markdown("**SOC & privacy advisories**")
                    st.caption(f"Live diagnostics for `{active_row['run_key']}`")

                    advisories: List[Tuple[str, str, str, str]] = []
                    rounds_done = int(active_row["Round"])
                    if active_dp_enabled and eps_val > 5.0:
                        advisories.append(
                            (
                                t["danger"],
                                "HIGH SPEND",
                                "High cumulative privacy spend",
                                f"Cumulative ε = {eps_val:.4f} (δ={active_delta:.0e}) across {rounds_done} rounds exceeds ε=5.0. Increase σ or cap training rounds.",
                            )
                        )
                    elif active_dp_enabled and eps_val > 0:
                        advisories.append(
                            (
                                t["success"],
                                "DP ACTIVE",
                                "Differential privacy budget healthy",
                                f"Cumulative ε = {eps_val:.4f} (δ={active_delta:.0e}) across {rounds_done} rounds. Gradient inversion & membership inference mitigated.",
                            )
                        )
                    else:
                        advisories.append(
                            (
                                t["warning"],
                                "NO DP",
                                "Unprotected baseline run",
                                "DP-SGD is disabled on this run. Enable Opacus DP-SGD in Simulation Runner for formal privacy guarantees.",
                            )
                        )

                    if active_row["FPR (%)"] < 0.5:
                        advisories.append(
                            (
                                t["success"],
                                "SLA PASS",
                                "False-alarm SLA met",
                                f"FPR is {active_row['FPR (%)']:.3f}% (< 0.500% target), minimizing analyst alert fatigue on benign flows.",
                            )
                        )
                    else:
                        advisories.append(
                            (
                                t["danger"],
                                "SLA WARN",
                                "Elevated false positive rate",
                                f"FPR at {active_row['FPR (%)']:.3f}% exceeds 0.500%. Tune threshold in Packet Inspector or train more rounds.",
                            )
                        )

                    n_classes_adv = int(active_run_payload.get("num_classes", data_summary["num_classes"]))
                    if active_row["Macro-F1"] < 0.55:
                        advisories.append(
                            (
                                t["warning"],
                                "IMBALANCE",
                                "Minority attack class imbalance",
                                f"Macro-F1 is {active_row['Macro-F1']:.4f} vs Weighted-F1 {active_row['Weighted-F1']:.4f} across {n_classes_adv} classes.",
                            )
                        )
                    else:
                        advisories.append(
                            (
                                t["accent"],
                                "BALANCED",
                                "Strong multi-class separation",
                                f"Macro-F1 reached {active_row['Macro-F1']:.4f} across all {n_classes_adv} traffic classes.",
                            )
                        )

                    param_label = (
                        f"{sum(p.numel() for p in model.parameters()):,} IDSModel weights"
                        if model is not None
                        else "IDSModel weights"
                    )
                    advisories.append(
                        (
                            t["accent_alt"],
                            "FEDAVG",
                            "Zero raw flow exfiltration",
                            f"Only {param_label} synced via Flower FedAvg across {rounds_done} rounds.",
                        )
                    )

                    adv_html = ""
                    for col_hex, tag_txt, title_txt, desc_txt in advisories:
                        adv_html += (
                            f'<div class="adv-item" style="--adv-color:{col_hex};">'
                            f'<div class="adv-head"><span class="adv-title">{title_txt}</span>'
                            f'<span class="adv-tag">{tag_txt}</span></div>'
                            f'<div class="adv-desc">{desc_txt}</div>'
                            "</div>"
                        )
                    st.html(adv_html)

            with st.container(border=True):
                st.markdown("**Experiment telemetry matrix**")
                st.dataframe(
                    df_summary.drop(columns=["run_key"]),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "Attack TPR (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "TPR @ 1% FPR (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "FPR (%)": st.column_config.NumberColumn(format="%.3f%%"),
                        "Macro-F1": st.column_config.NumberColumn(format="%.4f"),
                        "Weighted-F1": st.column_config.NumberColumn(format="%.4f"),
                        "Loss": st.column_config.NumberColumn(format="%.4f"),
                        "Cumulative ε": st.column_config.NumberColumn(format="%.4f"),
                    },
                    alt="Summary table of final round metrics and cumulative epsilon across experiment runs",
                )

        # ---- TAB 2: Privacy vs. Utility ----
        with tab_priv:
            p_left, p_right = st.columns([1.2, 1.0])
            with p_left:
                with st.container(border=True):
                    st.markdown("**Privacy–utility trade-off (Cumulative ε vs. Accuracy)**")
                    st.caption("Tracks how cumulative privacy spend trades off with global accuracy across rounds")
                    dp_runs_df = df_plot[df_plot["max_epsilon"] > 0] if "max_epsilon" in df_plot else pd.DataFrame()
                    fig_pu = go.Figure()
                    if not dp_runs_df.empty:
                        for idx, (_lbl, grp) in enumerate(dp_runs_df.groupby("Run", sort=False)):
                            rkey = grp["run_key"].iloc[0]
                            fig_pu.add_trace(
                                go.Scatter(
                                    x=grp["max_epsilon"],
                                    y=grp["accuracy_pct"],
                                    mode="lines+markers",
                                    name=rkey,
                                    line=dict(color=palette[idx % len(palette)], width=2.5),
                                    marker=dict(size=7),
                                    hovertemplate="ε=%{x:.4f}<br>Accuracy=%{y:.2f}%<extra>%{fullData.name}</extra>",
                                )
                            )
                    if base_row is not None:
                        fig_pu.add_hline(
                            y=float(base_row["Accuracy (%)"]),
                            line_dash="dash",
                            line_color=t["muted"],
                            annotation_text=f"Baseline ({base_row['Accuracy (%)']:.2f}%)",
                            annotation_position="bottom right",
                            annotation_font=dict(size=10, color=t["muted"]),
                        )
                    fig_pu.update_xaxes(title_text="Cumulative ε (RDP)")
                    fig_pu.update_yaxes(title_text="Global Accuracy (%)")
                    st.plotly_chart(
                        style_plotly_2d(fig_pu, t, height=340, hovermode="closest"),
                        width="stretch",
                        theme=None,
                        alt="Privacy utility curve comparing cumulative epsilon against global accuracy",
                    )

            with p_right:
                with st.container(border=True):
                    st.markdown("**6-axis security fingerprint**")
                    st.caption("Normalized capability profile across logged experiments")
                    radar_axes = ["Accuracy", "Weighted-F1", "Macro-F1", "Attack TPR", "TPR@1%FPR", "Low-FPR"]
                    fig_radar = go.Figure()
                    for idx, row_s in df_summary.iterrows():
                        color = palette[idx % len(palette)]
                        vals = [
                            row_s["Accuracy (%)"],
                            row_s["Weighted-F1"] * 100,
                            row_s["Macro-F1"] * 100,
                            row_s["Attack TPR (%)"],
                            row_s["TPR @ 1% FPR (%)"],
                            max(0.0, 100.0 - row_s["FPR (%)"] * 20.0),
                        ]
                        fig_radar.add_trace(
                            go.Scatterpolar(
                                r=vals + [vals[0]],
                                theta=radar_axes + [radar_axes[0]],
                                fill="toself",
                                name=row_s["run_key"],
                                line=dict(color=color, width=2.0),
                                opacity=0.55,
                            )
                        )
                    fig_radar.update_layout(
                        template=t["plotly_template"],
                        height=340,
                        margin=dict(l=36, r=36, t=24, b=36),
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color=t["text"], family="Inter, sans-serif", size=11),
                        polar=dict(
                            bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(
                                visible=True,
                                range=[0, 100],
                                gridcolor=t["grid"],
                                linecolor=t["axis_line"],
                                tickfont=dict(size=9, color=t["muted"]),
                            ),
                            angularaxis=dict(
                                gridcolor=t["grid"],
                                linecolor=t["axis_line"],
                                tickfont=dict(size=10, color=t["text"]),
                            ),
                        ),
                        legend=dict(
                            orientation="h",
                            y=-0.15,
                            x=0.5,
                            xanchor="center",
                            font=dict(size=10, color=t["muted"]),
                        ),
                    )
                    st.plotly_chart(
                        fig_radar,
                        width="stretch",
                        theme=None,
                        alt="Six-axis security fingerprint radar comparing experiment runs",
                    )

        # ---- TAB 3: 3D Views ----
        with tab_3d:
            with st.container(border=True):
                st.markdown("**3D federated convergence trajectory**")
                st.caption("Round × Attack TPR (%) × Global Accuracy (%) — drag to orbit")
                fig_3d = go.Figure()
                for idx, (_run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                    color = palette[idx % len(palette)]
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=grp["round"],
                            y=grp["tpr_pct"],
                            z=grp["accuracy_pct"],
                            mode="lines+markers",
                            name=grp["run_key"].iloc[0],
                            line=dict(color=color, width=5),
                            marker=dict(size=5, color=color, line=dict(color=t["surface"], width=1)),
                        )
                    )
                fig_3d.update_layout(
                    template=t["plotly_template"],
                    height=440,
                    margin=dict(l=0, r=0, t=12, b=0),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=t["text"], family="Inter, sans-serif"),
                    legend=dict(
                        orientation="h",
                        y=0.98,
                        x=0.01,
                        bgcolor="rgba(0,0,0,0)",
                        font=dict(size=11, color=t["muted"]),
                    ),
                    scene=dict(
                        bgcolor="rgba(0,0,0,0)",
                        xaxis=scene_axis_style("Round", t),
                        yaxis=scene_axis_style("Attack TPR (%)", t),
                        zaxis=scene_axis_style("Accuracy (%)", t),
                        camera=dict(eye=dict(x=1.55, y=-1.55, z=0.95)),
                    ),
                )
                st.plotly_chart(
                    fig_3d,
                    width="stretch",
                    theme=None,
                    alt="3D trajectory of round, attack recall, and global accuracy across runs",
                )


# ===========================================================================
# WORKFLOW 2: LIVE SIMULATION RUNNER
# ===========================================================================
elif nav_page == "Simulation Runner":
    col_setup, col_dp = st.columns(2)
    with col_setup:
        with st.container(border=True):
            st.markdown("**Experiment setup**")
            st.caption("Configure run identifier, federated rounds, and edge node count")
            sim_run_name = st.text_input(
                "Experiment run name",
                value="live_dp_run",
                help="Alphanumeric, underscore, and hyphen characters only.",
            )
            c_r, c_c = st.columns(2)
            with c_r:
                sim_rounds = st.number_input("Federated rounds", min_value=1, max_value=30, value=4, step=1)
            with c_c:
                sim_clients = st.number_input("Edge clients", min_value=2, max_value=3, value=3, step=1)

    with col_dp:
        with st.container(border=True):
            st.markdown("**Differential privacy controls**")
            st.caption("Opacus per-sample gradient clipping and Gaussian noise injection")
            sim_dp = st.toggle("Enable Opacus DP-SGD", value=True)
            sim_sigma = st.slider(
                "Noise multiplier (σ)",
                0.1,
                2.5,
                1.2,
                0.1,
                disabled=not sim_dp,
            )
            sim_clip = st.slider(
                "Max gradient norm (C)",
                0.5,
                3.0,
                1.0,
                0.1,
                disabled=not sim_dp,
            )

    clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", sim_run_name).strip("_") or "live_run"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "server.py"),
        "--mode",
        "simulation",
        "--rounds",
        str(int(sim_rounds)),
        "--min-clients",
        str(int(sim_clients)),
        "--run-name",
        clean_name,
    ]
    if sim_dp:
        cmd += ["--dp", "--noise-multiplier", str(sim_sigma), "--max-grad-norm", str(sim_clip)]

    with st.expander(f"Sanitized CLI command · run `{clean_name}`", icon=":material/terminal:"):
        st.code(" ".join(cmd), language="bash")

    launch_clicked = st.button(
        "Launch federated simulation",
        type="primary",
        icon=":material/play_arrow:",
        width="stretch",
    )

    if launch_clicked:
        history_file = RESULTS_DIR / f"{clean_name}_history.json"
        if history_file.exists():
            history_file.unlink()

        status_banner = st.info(
            f"Initializing Flower simulation `{clean_name}` and {int(sim_clients)} edge nodes...",
            title="Simulation running",
            icon=":material/sync:",
        )
        progress_bar = st.progress(0, text="Waiting for Round 0 initialization...")

        tab_live_metrics, tab_live_logs = st.tabs(
            [
                ":material/monitoring: Live Metrics",
                ":material/terminal: Console Logs",
            ]
        )
        with tab_live_metrics:
            live_kpi_slot = st.empty()
            live_chart_slot = st.empty()
        with tab_live_logs:
            log_slot = st.empty()

        log_lines: List[str] = []
        last_mtime = 0.0

        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert process.stdout is not None
        for line in process.stdout:
            log_lines.append(line.rstrip())
            log_slot.code("\n".join(log_lines[-32:]), language="text")

            if history_file.exists():
                mtime = history_file.stat().st_mtime
                if mtime > last_mtime:
                    last_mtime = mtime
                    try:
                        with open(history_file, "r", encoding="utf-8") as f:
                            live_data = json.load(f)
                        rounds_done = live_data.get("rounds", [])
                        if rounds_done:
                            latest = rounds_done[-1]
                            cur_r = int(latest["round"])
                            pct = min(1.0, cur_r / max(1, int(sim_rounds)))
                            progress_bar.progress(
                                pct,
                                text=f"Round {cur_r} / {int(sim_rounds)} · Accuracy {latest['accuracy'] * 100:.2f}%",
                            )

                            df_live = pd.DataFrame(rounds_done)
                            df_live_nz = df_live[df_live["round"] > 0] if len(df_live) > 1 else df_live

                            with live_kpi_slot.container():
                                lk1, lk2, lk3, lk4 = st.columns(4)
                                with lk1:
                                    kpi_card(
                                        "Current Round",
                                        f"{cur_r} / {int(sim_rounds)}",
                                        "Live FedAvg",
                                        t["accent"],
                                        t["muted"],
                                        df_live_nz["round"].tolist(),
                                        t,
                                    )
                                with lk2:
                                    kpi_card(
                                        "Live Accuracy",
                                        f"{latest['accuracy'] * 100:.2f}%",
                                        f"Loss: {latest['loss']:.4f}",
                                        t["success"],
                                        t["success"],
                                        (df_live_nz["accuracy"] * 100).tolist(),
                                        t,
                                    )
                                with lk3:
                                    kpi_card(
                                        "Live Attack TPR",
                                        f"{latest['attack_tpr'] * 100:.2f}%",
                                        f"TPR@1%FPR: {latest['tpr_at_1pct_fpr'] * 100:.2f}%",
                                        t["danger"],
                                        t["muted"],
                                        (df_live_nz["attack_tpr"] * 100).tolist(),
                                        t,
                                    )
                                with lk4:
                                    live_eps_series = (
                                        df_live_nz["max_epsilon"].tolist()
                                        if "max_epsilon" in df_live_nz
                                        else []
                                    )
                                    kpi_card(
                                        "Cumulative ε",
                                        f"ε = {latest.get('max_epsilon', 0.0):.4f}" if sim_dp else "DP-SGD OFF",
                                        "Cumulative DP-SGD" if sim_dp else "Unprotected",
                                        t["accent_alt"],
                                        t["success"] if sim_dp else t["warning"],
                                        live_eps_series,
                                        t,
                                    )

                            fig_live = make_subplots(
                                rows=1,
                                cols=2,
                                subplot_titles=("Live Global Accuracy (%)", "Live Cross-Entropy Loss"),
                            )
                            fig_live.add_trace(
                                go.Scatter(
                                    x=df_live_nz["round"],
                                    y=df_live_nz["accuracy"] * 100,
                                    mode="lines+markers",
                                    name="Accuracy (%)",
                                    line=dict(color=t["accent"], width=2.8),
                                    marker=dict(size=7),
                                ),
                                row=1,
                                col=1,
                            )
                            fig_live.add_trace(
                                go.Scatter(
                                    x=df_live_nz["round"],
                                    y=df_live_nz["loss"],
                                    mode="lines+markers",
                                    name="Loss",
                                    line=dict(color=t["danger"], width=2.8),
                                    marker=dict(size=7),
                                ),
                                row=1,
                                col=2,
                            )
                            fig_live.update_layout(
                                template=t["plotly_template"],
                                height=310,
                                margin=dict(l=16, r=16, t=42, b=28),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                font=dict(family="Inter, sans-serif", size=11, color=t["text"]),
                                showlegend=False,
                            )
                            fig_live.update_xaxes(
                                dtick=1,
                                gridcolor=t["grid"],
                                linecolor=t["axis_line"],
                                tickfont=dict(family="JetBrains Mono, monospace", color=t["muted"]),
                            )
                            fig_live.update_yaxes(
                                gridcolor=t["grid"],
                                linecolor=t["axis_line"],
                                tickfont=dict(family="JetBrains Mono, monospace", color=t["muted"]),
                            )
                            live_chart_slot.plotly_chart(
                                fig_live,
                                width="stretch",
                                theme=None,
                                alt="Live accuracy and loss curves updating during federated simulation",
                            )
                    except Exception:
                        pass

        ret_code = process.wait()
        if ret_code == 0:
            progress_bar.progress(1.0, text=f"Simulation '{clean_name}' completed.")
            status_banner.success(
                f"Simulation `{clean_name}` completed and cache cleared. Switch to **Overview** to inspect full telemetry.",
                title="Run complete",
                icon=":material/check_circle:",
            )
            st.cache_data.clear()
            st.cache_resource.clear()
        else:
            status_banner.error(
                f"Simulation exited with code {ret_code}. Review the **Console Logs** tab.",
                title="Simulation failed",
                icon=":material/error:",
            )


# ===========================================================================
# WORKFLOW 3: LIVE PACKET INSPECTOR (SINGLE FLOW + BATCH CSV/PARQUET)
# ===========================================================================
elif nav_page == "Packet Inspector":
    if model is None:
        st.warning(
            "Load a verified checkpoint in the sidebar or train a model in **Simulation Runner** first.",
            title="No active model",
            icon=":material/warning:",
        )
    else:
        benign_label = int(ckpt_meta.get("benign_label", data_summary.get("benign_label", 0)))
        expected_dim = int(ckpt_meta.get("input_dim", data_summary.get("input_dim", 77)))

        tab_single, tab_batch = st.tabs(
            [
                ":material/radar: Single Flow Inspector",
                ":material/table_view: Batch CSV / Parquet Scan",
            ]
        )

        # ---- TAB 1: Single Flow Inspector ----
        with tab_single:
            if not DEFAULT_TEST_PARQUET.exists():
                st.info(
                    f"Processed test file `{DEFAULT_TEST_PARQUET.name}` was not found. Use **Batch CSV / Parquet Scan** to inspect external files.",
                    title="Test parquet unavailable",
                    icon=":material/info:",
                )
            else:
                df_test, label_col, feature_cols, pca_3d, manifold_pack = load_test_sample(
                    str(DEFAULT_TEST_PARQUET)
                )
                if "sample_row" not in st.session_state:
                    st.session_state.sample_row = df_test.sample(1, random_state=11).iloc[0]

                # Compact top control bar: sampling, target class injection, and alert threshold
                with st.container(border=True):
                    c1, c2, c3, c4, c5 = st.columns([1.0, 1.0, 1.35, 0.9, 1.35], vertical_alignment="bottom")
                    with c1:
                        if st.button("Sample benign", icon=":material/verified:", width="stretch"):
                            st.session_state.sample_row = df_test[df_test[label_col] == benign_label].sample(1).iloc[0]
                    with c2:
                        if st.button("Sample attack", icon=":material/gpp_maybe:", width="stretch"):
                            st.session_state.sample_row = df_test[df_test[label_col] != benign_label].sample(1).iloc[0]
                    with c3:
                        cls_list = sorted(df_test[label_col].unique().tolist())
                        chosen_cls = st.selectbox(
                            "Target class",
                            options=cls_list,
                            format_func=lambda cid: format_class_label(int(cid), id_to_name),
                            key="inspector_target_cls",
                        )
                    with c4:
                        if st.button("Inject class", type="primary", icon=":material/bolt:", width="stretch"):
                            st.session_state.sample_row = df_test[df_test[label_col] == chosen_cls].sample(1).iloc[0]
                    with c5:
                        attack_threshold = st.slider(
                            "Alert threshold P(Attack)",
                            0.05,
                            0.95,
                            0.50,
                            0.05,
                            key="inspector_threshold",
                        )

                row = st.session_state.sample_row
                x_single = row[feature_cols].to_numpy(dtype=np.float32).reshape(1, -1)
                true_cls = int(row[label_col])

                preds, probs, attack_probs, latency_ms = predict_flows(
                    model, x_single, device, benign_label=benign_label
                )
                pred_cls = int(preds[0])
                atk_prob = float(attack_probs[0])
                is_attack = atk_prob >= attack_threshold
                v_color = t["danger"] if is_attack else t["success"]
                v_label = "ATTACK DETECTED" if is_attack else "BENIGN"
                pred_display = format_class_label(pred_cls, id_to_name)
                true_display = format_class_label(true_cls, id_to_name)
                match_str = "Exact match" if pred_cls == true_cls else f"Ground truth: {true_display}"
                conf_pct = max(0.0, min(100.0, atk_prob * 100.0))

                # Clear Verdict Banner with Confidence Bar
                st.html(
                    f"""
                    <div class="verdict-banner" style="--v-color:{v_color};">
                        <div class="verdict-row">
                            <div>
                                <span class="verdict-badge">{v_label}</span>
                                <div class="verdict-title">Predicted: {pred_display}</div>
                                <div class="verdict-meta">P(Attack): {conf_pct:.2f}% · Threshold: {attack_threshold:.2f} · {match_str} · Latency: {latency_ms:.2f} ms</div>
                            </div>
                            <div class="mono" style="font-size:1.35rem;font-weight:600;color:{v_color};">{conf_pct:.1f}%</div>
                        </div>
                        <div class="conf-track" role="progressbar" aria-valuenow="{conf_pct:.1f}" aria-valuemin="0" aria-valuemax="100">
                            <div class="conf-fill" style="width:{conf_pct:.1f}%;"></div>
                        </div>
                    </div>
                    """
                )

                left_dist, right_3d = st.columns([1.0, 1.25])
                with left_dist:
                    with st.container(border=True):
                        st.markdown("**Top-class probability breakdown**")
                        st.caption("Top-6 softmax class probabilities for this flow")
                        top_k = min(6, probs.shape[1])
                        top_idx = np.argsort(probs[0])[::-1][:top_k]
                        labels = [format_class_label(int(i), id_to_name) for i in top_idx]
                        vals = [float(probs[0][i] * 100) for i in top_idx]
                        bar_colors = [t["success"] if i == benign_label else t["danger"] for i in top_idx]

                        fig_bar = go.Figure(
                            go.Bar(
                                x=vals,
                                y=labels,
                                orientation="h",
                                marker=dict(color=bar_colors, line=dict(width=0)),
                                text=[f"{v:.2f}%" for v in vals],
                                textposition="outside",
                                textfont=dict(family="JetBrains Mono, monospace", color=t["text"], size=10),
                                hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
                            )
                        )
                        fig_bar.update_yaxes(autorange="reversed")
                        fig_bar.update_xaxes(range=[0, 116], title_text="Probability (%)")
                        st.plotly_chart(
                            style_plotly_2d(fig_bar, t, height=360, hovermode="y"),
                            width="stretch",
                            theme=None,
                            alt="Top six predicted class probabilities for the inspected flow",
                        )

                with right_3d:
                    with st.container(border=True):
                        st.markdown("**3D PCA traffic feature space**")
                        st.caption("Live projection against sampled global test flows")
                        pt_3d = pca_3d.transform(x_single)[0]
                        is_benign_mask = manifold_pack[:, 3] == benign_label

                        fig_man = go.Figure()
                        fig_man.add_trace(
                            go.Scatter3d(
                                x=manifold_pack[is_benign_mask, 0],
                                y=manifold_pack[is_benign_mask, 1],
                                z=manifold_pack[is_benign_mask, 2],
                                mode="markers",
                                name="Benign cluster",
                                marker=dict(size=2.5, color=t["accent"], opacity=0.38),
                            )
                        )
                        fig_man.add_trace(
                            go.Scatter3d(
                                x=manifold_pack[~is_benign_mask, 0],
                                y=manifold_pack[~is_benign_mask, 1],
                                z=manifold_pack[~is_benign_mask, 2],
                                mode="markers",
                                name="Attack cluster",
                                marker=dict(size=2.8, color=t["danger"], opacity=0.55),
                            )
                        )
                        fig_man.add_trace(
                            go.Scatter3d(
                                x=[pt_3d[0]],
                                y=[pt_3d[1]],
                                z=[pt_3d[2]],
                                mode="markers",
                                name="Inspected flow",
                                marker=dict(
                                    size=10,
                                    symbol="diamond",
                                    color=t["warning"],
                                    line=dict(color=t["text"], width=2),
                                ),
                            )
                        )
                        fig_man.update_layout(
                            template=t["plotly_template"],
                            height=360,
                            margin=dict(l=0, r=0, t=8, b=0),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color=t["text"], family="Inter, sans-serif"),
                            legend=dict(
                                orientation="h",
                                y=0.98,
                                x=0.01,
                                bgcolor="rgba(0,0,0,0)",
                                font=dict(size=10, color=t["muted"]),
                            ),
                            scene=dict(
                                bgcolor="rgba(0,0,0,0)",
                                xaxis=scene_axis_style("PC-1", t),
                                yaxis=scene_axis_style("PC-2", t),
                                zaxis=scene_axis_style("PC-3", t),
                            ),
                        )
                        st.plotly_chart(
                            fig_man,
                            width="stretch",
                            theme=None,
                            alt="3D PCA projection of inspected flow relative to benign and attack clusters",
                        )

                with st.expander(f"Inspect {len(feature_cols)} standardized flow features", icon=":material/data_object:"):
                    st.dataframe(
                        pd.DataFrame({"Feature": feature_cols, "Z-Score": np.round(x_single[0], 4)}),
                        width="stretch",
                        height=240,
                        hide_index=True,
                        alt="Standardized Z-score values for all features of the inspected flow",
                    )

        # ---- TAB 2: Batch CSV / Parquet Scan ----
        with tab_batch:
            with st.container(border=True):
                st.markdown("**Batch flow scanner**")
                st.caption(
                    f"Upload a standardized CSV or Parquet file ({expected_dim} features) or run a 1,000-flow sample from `global_test.parquet`."
                )
                b_up, b_sample, b_thresh = st.columns([2.0, 1.2, 1.2], vertical_alignment="bottom")
                with b_up:
                    uploaded_file = st.file_uploader(
                        "Upload CSV or Parquet flows",
                        type=["csv", "parquet"],
                        key="batch_uploader",
                    )
                with b_sample:
                    use_sample_batch = st.button(
                        "Scan 1,000 test flows",
                        icon=":material/dataset:",
                        disabled=not DEFAULT_TEST_PARQUET.exists(),
                        width="stretch",
                    )
                with b_thresh:
                    batch_threshold = st.slider(
                        "Batch alert threshold",
                        0.05,
                        0.95,
                        float(st.session_state.get("inspector_threshold", 0.50)),
                        0.05,
                        key="batch_threshold",
                    )

            batch_df: Optional[pd.DataFrame] = None
            batch_source_label = ""
            if uploaded_file is not None:
                try:
                    if uploaded_file.name.lower().endswith(".parquet"):
                        batch_df = pd.read_parquet(uploaded_file)
                    else:
                        batch_df = pd.read_csv(uploaded_file)
                    batch_source_label = uploaded_file.name
                    st.session_state["batch_sample_active"] = False
                except Exception as exc:
                    st.error(f"Could not parse `{uploaded_file.name}`: {exc}", title="Parse error")
            elif use_sample_batch or st.session_state.get("batch_sample_active", False):
                if DEFAULT_TEST_PARQUET.exists():
                    st.session_state["batch_sample_active"] = True
                    df_sample_pool, _lc, _fc, _pca, _mp = load_test_sample(str(DEFAULT_TEST_PARQUET))
                    batch_df = df_sample_pool.sample(n=min(1000, len(df_sample_pool)), random_state=42).reset_index(drop=True)
                    batch_source_label = "global_test.parquet (1,000-flow stratified sample)"

            if batch_df is not None:
                x_batch, y_true_batch, err_msg = extract_batch_features(
                    batch_df,
                    expected_dim=expected_dim,
                    schema_features=data_summary.get("feature_cols", []),
                    benign_label=benign_label,
                )
                if err_msg or x_batch is None:
                    st.error(err_msg or "Invalid batch schema.", title="Schema mismatch")
                else:
                    preds, _probs, atk_probs, batch_ms = predict_flows(
                        model, x_batch, device, benign_label=benign_label
                    )
                    flagged_mask = atk_probs >= batch_threshold
                    n_total = len(x_batch)
                    n_flagged = int(flagged_mask.sum())
                    flag_rate = (n_flagged / max(1, n_total)) * 100.0

                    bk1, bk2, bk3, bk4 = st.columns(4)
                    with bk1:
                        kpi_card("Flows Scanned", f"{n_total:,}", batch_source_label[:28], t["accent"], t["muted"], [], t)
                    with bk2:
                        kpi_card("Attacks Flagged", f"{n_flagged:,}", f"Threshold ≥ {batch_threshold:.2f}", t["danger"], t["danger"] if n_flagged > 0 else t["success"], [], t)
                    with bk3:
                        kpi_card("Flag Rate", f"{flag_rate:.2f}%", f"{n_total - n_flagged:,} benign", t["warning"], t["muted"], [], t)
                    with bk4:
                        kpi_card("Batch Latency", f"{batch_ms:.1f} ms", f"{batch_ms / max(1, n_total):.3f} ms/flow", t["success"], t["success"], [], t)

                    st.space("small")

                    results_df = pd.DataFrame(
                        {
                            "Flow #": np.arange(1, n_total + 1),
                            "Verdict": np.where(flagged_mask, "ATTACK DETECTED", "BENIGN"),
                            "Predicted Class": [format_class_label(int(c), id_to_name) for c in preds],
                            "P(Attack)": np.round(atk_probs.astype(float), 4),
                        }
                    )
                    if y_true_batch is not None:
                        results_df["Ground Truth"] = [format_class_label(int(c), id_to_name) for c in y_true_batch]

                    with st.container(border=True):
                        c_hdr, c_dl = st.columns([3, 1], vertical_alignment="center")
                        with c_hdr:
                            st.markdown("**Scored flow results**")
                        with c_dl:
                            with st.container(horizontal=True, horizontal_alignment="right"):
                                st.download_button(
                                    "Export CSV",
                                    data=results_df.to_csv(index=False).encode("utf-8"),
                                    file_name="aegis_batch_predictions.csv",
                                    mime="text/csv",
                                    icon=":material/download:",
                                )

                        st.dataframe(
                            results_df.head(500),
                            width="stretch",
                            hide_index=True,
                            height=360,
                            column_config={
                                "P(Attack)": st.column_config.ProgressColumn(
                                    "P(Attack)",
                                    min_value=0.0,
                                    max_value=1.0,
                                    format="%.2f",
                                ),
                            },
                            alt="Batch flow inference results with verdict, predicted class, and attack probability",
                        )


# ===========================================================================
# WORKFLOW 4: TOPOLOGY & SECURITY AUDIT
# ===========================================================================
elif nav_page == "Topology & Audit":
    dp_on = bool(ckpt_meta.get("dp_enabled", False))
    client_rows = data_summary.get("client_rows", {})
    test_rows = int(data_summary.get("test_rows", 0))
    total_flows = int(data_summary.get("total_flows", 0))
    total_train_rows = int(data_summary.get("total_train_rows", 0))
    arch_in = int(ckpt_meta.get("input_dim", data_summary.get("input_dim", 77)))
    arch_cls = int(ckpt_meta.get("num_classes", data_summary.get("num_classes", 15)))
    hidden_dims = ckpt_meta.get("hidden_dims", [128, 64])
    hidden_str = " → ".join(str(d) for d in hidden_dims)
    part_mode = ckpt_meta.get("partition_mode") or data_summary.get("partition_mode") or "unknown"
    benign_id = ckpt_meta.get("benign_label", data_summary.get("benign_label", 0))

    # Top Architecture Summary Cards (4 scannable cards)
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        kpi_card(
            "Edge Nodes",
            f"{len(client_rows) if client_rows else 0} Active",
            f"Partition: {str(part_mode).upper()}",
            t["accent"],
            t["muted"],
            [],
            t,
        )
    with a2:
        kpi_card(
            "Dataset Flows",
            f"{total_flows:,}" if total_flows > 0 else "Unavailable",
            f"{total_train_rows:,} train / {test_rows:,} test" if total_flows > 0 else "No parquet files",
            t["primary"],
            t["muted"],
            [],
            t,
        )
    with a3:
        param_count = sum(p.numel() for p in model.parameters()) if model is not None else 0
        kpi_card(
            "IDSModel Topology",
            f"{arch_in} → {hidden_str} → {arch_cls}",
            f"{param_count:,} parameters" if param_count > 0 else "No checkpoint loaded",
            t["success"],
            t["muted"],
            [],
            t,
        )
    with a4:
        eps_ckpt = float(ckpt_meta.get("epsilon", 0.0))
        kpi_card(
            "Cumulative ε",
            f"ε = {eps_ckpt:.4f}" if dp_on else "DP-SGD OFF",
            f"σ={ckpt_meta.get('noise_multiplier')} · C={ckpt_meta.get('max_grad_norm')}" if dp_on else "Unprotected baseline",
            t["accent_alt"],
            t["success"] if dp_on else t["warning"],
            [],
            t,
        )

    st.space("small")

    t_left, t_right = st.columns([1.15, 1.0])

    with t_left:
        with st.container(border=True):
            st.markdown("**3D federated network topology**")
            st.caption("Flower FedAvg gRPC weight synchronization · zero raw data exfiltration")

            nodes_x = [0.0]
            nodes_y = [0.0]
            nodes_z = [2.0]
            node_names = ["Flower FedAvg Server<br>(Central Aggregator)"]
            node_texts = ["FedAvg Server"]
            node_colors = [t["primary"]]
            node_sizes = [17]

            dp_tag = "+ Opacus DP-SGD" if dp_on else "(Baseline)"
            dp_short = "(DP)" if dp_on else "(Base)"
            client_items = (
                list(client_rows.items())
                if client_rows
                else [("client_1", 0), ("client_2", 0), ("client_3", 0)]
            )
            n_edge = len(client_items)
            radius = 1.6
            for idx, (c_name, c_count) in enumerate(client_items):
                angle = (2.0 * np.pi * idx) / max(1, n_edge) - np.pi / 2.0
                nodes_x.append(float(radius * np.cos(angle)))
                nodes_y.append(float(radius * np.sin(angle)))
                nodes_z.append(0.0)
                node_num = idx + 1
                flow_label = f"{c_count:,} flows" if c_count > 0 else "partition unavailable"
                node_names.append(f"Edge Node {node_num} ({c_name})<br>{flow_label} {dp_tag}")
                node_texts.append(f"Edge-{node_num} {dp_short}")
                node_colors.append(t["success"] if dp_on else t["accent"])
                node_sizes.append(12)

            nodes_x.append(0.0)
            nodes_y.append(0.0)
            nodes_z.append(-1.2)
            test_label = f"{test_rows:,} unseen flows" if test_rows > 0 else "unseen test split"
            node_names.append(f"Global Test Evaluator<br>{test_label}")
            node_texts.append("Global Eval")
            node_colors.append(t["accent_alt"])
            node_sizes.append(13)

            eval_idx = len(nodes_x) - 1
            edges = [(0, i) for i in range(1, eval_idx + 1)]
            edge_x, edge_y, edge_z = [], [], []
            for a, b in edges:
                edge_x += [nodes_x[a], nodes_x[b], None]
                edge_y += [nodes_y[a], nodes_y[b], None]
                edge_z += [nodes_z[a], nodes_z[b], None]

            fig_topo = go.Figure()
            fig_topo.add_trace(
                go.Scatter3d(
                    x=edge_x,
                    y=edge_y,
                    z=edge_z,
                    mode="lines",
                    line=dict(color=t["accent"], width=3.5),
                    hoverinfo="none",
                )
            )
            fig_topo.add_trace(
                go.Scatter3d(
                    x=nodes_x,
                    y=nodes_y,
                    z=nodes_z,
                    mode="markers+text",
                    text=node_texts,
                    textposition="top center",
                    textfont=dict(size=10, family="JetBrains Mono, monospace", color=t["text"]),
                    hovertext=node_names,
                    hoverinfo="text",
                    marker=dict(
                        size=node_sizes,
                        color=node_colors,
                        symbol="diamond",
                        line=dict(color=t["text"], width=1.5),
                    ),
                )
            )
            fig_topo.update_layout(
                template=t["plotly_template"],
                height=340,
                margin=dict(l=0, r=0, t=8, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                scene=dict(
                    bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False),
                    zaxis=dict(visible=False),
                    camera=dict(eye=dict(x=1.7, y=1.4, z=0.8)),
                ),
            )
            st.plotly_chart(
                fig_topo,
                width="stretch",
                theme=None,
                alt="3D federated network topology linking central server, edge nodes, and global evaluator",
            )

        with st.container(border=True):
            st.markdown("**Node partition telemetry**")
            if client_rows:
                node_table = [
                    {
                        "Node Partition": c_name,
                        "Role": "Edge Client (Train)",
                        "Flows": c_count,
                        "Share (%)": round((c_count / max(1, total_train_rows)) * 100, 2),
                    }
                    for c_name, c_count in client_rows.items()
                ]
            else:
                node_table = []
            node_table.append(
                {
                    "Node Partition": "global_test",
                    "Role": "Central Evaluator (Test)",
                    "Flows": test_rows,
                    "Share (%)": 100.0 if test_rows > 0 else 0.0,
                }
            )
            st.dataframe(
                pd.DataFrame(node_table),
                width="stretch",
                hide_index=True,
                column_config={
                    "Flows": st.column_config.NumberColumn(format="%d"),
                    "Share (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                },
                alt="Dynamic flow counts per federated client partition and global test split",
            )

    with t_right:
        with st.container(border=True):
            st.markdown("**Security & hardening checklist**")
            st.caption("Control verification and production hardening roadmap")

            controls = [
                (
                    t["success"],
                    "PASS",
                    "Safe checkpoint deserialization",
                    "torch.load(..., weights_only=True) paired with <stem>.meta.json sidecar; legacy .pt files without metadata are blocked.",
                ),
                (
                    t["success"],
                    "PASS",
                    "Subprocess argument sanitization",
                    "Strict regex allowlist applied to run names before constructing file paths or spawning src/server.py.",
                ),
                (
                    t["success"],
                    "PASS",
                    "DP-compatible normalization & leakage guard",
                    "nn.LayerNorm + ReLU(inplace=False) with StandardScaler fit strictly on training splits.",
                ),
                (
                    t["success"] if dp_on else t["warning"],
                    "PASS" if dp_on else "OFF",
                    "Opacus DP-SGD & RDP accounting",
                    (
                        f"Active: cumulative ε={float(ckpt_meta.get('epsilon', 0.0)):.4f} (δ={float(ckpt_meta.get('target_delta', 1e-5)):.0e}, round {ckpt_meta.get('round', 'N/A')})."
                        if dp_on
                        else "Disabled on active checkpoint (baseline evaluation mode)."
                    ),
                ),
                (
                    t["accent"],
                    "HARDENING ROADMAP",
                    "Transport encryption (mTLS)",
                    "Simulation runs over local loopback gRPC; enable Flower TLS/mTLS certificates before multi-host deployment.",
                ),
                (
                    t["accent"],
                    "HARDENING ROADMAP",
                    "Secure aggregation (SecAgg+)",
                    "Standard FedAvg aggregates plaintext client updates; add cryptographic masking to protect individual client deltas.",
                ),
            ]
            ctrl_html = ""
            for c_hex, status_txt, title_txt, desc_txt in controls:
                ctrl_html += (
                    f'<div class="adv-item" style="--adv-color:{c_hex};">'
                    f'<div class="adv-head"><span class="adv-title">{title_txt}</span>'
                    f'<span class="adv-tag">{status_txt}</span></div>'
                    f'<div class="adv-desc">{desc_txt}</div>'
                    "</div>"
                )
            st.html(ctrl_html)

        with st.container(border=True):
            st.markdown("**Runtime specification**")
            if dp_on:
                priv_mech = "Opacus DP-SGD (Poisson Sampling + RDP)"
                clip_str = f"{ckpt_meta.get('max_grad_norm', 'N/A')} L2 norm bound"
                noise_str = f"σ = {ckpt_meta.get('noise_multiplier', 'N/A')}"
                eps_str = f"ε = {float(ckpt_meta.get('epsilon', 0.0)):.4f} (δ = {float(ckpt_meta.get('target_delta', 1e-5)):.0e})"
            else:
                priv_mech = "Disabled (Unprotected Baseline)"
                clip_str = "N/A"
                noise_str = "N/A"
                eps_str = "ε = 0.0 (DP Disabled)"

            spec_df = pd.DataFrame(
                [
                    ("Orchestration", "Flower FedAvg (gRPC 127.0.0.1:8080)"),
                    ("Architecture", f"IDSModel ({arch_in} → {hidden_str} → {arch_cls})"),
                    ("Schema Contract", f"BENIGN={benign_id} · Partition={str(part_mode).upper()}"),
                    ("Privacy Mechanism", priv_mech),
                    ("Gradient Clipping (C)", clip_str),
                    ("Noise Multiplier", noise_str),
                    ("Privacy Budget", eps_str),
                    ("Compute Target", str(device).upper()),
                ],
                columns=["Subsystem", "Specification"],
            )
            st.dataframe(
                spec_df,
                width="stretch",
                hide_index=True,
                alt="Runtime subsystem specification for active checkpoint and dataset",
            )
