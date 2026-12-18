"""
src/dashboard.py - Executive SOC & Privacy Telemetry Console for Federated IDS
Design Language:
  - Dual Theme Engine: Obsidian SOC Dark & SolarWinds-Inspired Enterprise Light
  - Zero Emojis: Custom Inline Vector SVGs Only
  - KPI Cards with Dynamic Round-History SVG Sparklines
  - Full 360-Degree Circular Ring Gauges + Automated Privacy & Threat Advisory Feed
  - Real-Time Simulation Runner (Live Progress, Live KPIs, Live Charts, Streaming Logs)
  - Interactive 3D Convergence Trajectory, 3D PCA Flow Space & 3D Federated Topology
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
DEFAULT_TEST_PARQUET = PROJECT_ROOT / "data" / "processed" / "global_test.parquet"

st.set_page_config(
    page_title="AEGIS-FL // Federated Privacy-Preserving IDS",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dual Enterprise Palettes (Obsidian SOC Dark & SolarWinds-Inspired Light)
# ---------------------------------------------------------------------------
THEMES: Dict[str, Dict[str, str]] = {
    "Dark": {
        "bg": "#070B14",
        "sidebar_bg": "#0A101D",
        "header_bg": "#0D1526",
        "header_text": "#F1F5F9",
        "header_muted": "#94A3B8",
        "panel_bg": "#0E1627",
        "panel_header": "#131D33",
        "input_bg": "#131D33",
        "border": "#1E2B45",
        "border_hover": "#334A75",
        "text": "#ECF2FA",
        "muted": "#8B9BB8",
        "primary": "#F59E0B",      # Amber CTA accent (AI Alarm Agent)
        "accent": "#00D8FF",       # Cyan telemetry
        "accent_alt": "#8B5CF6",   # Violet privacy
        "success": "#10B981",      # Emerald benign/healthy
        "warning": "#F59E0B",
        "danger": "#F43F5E",       # Crimson intrusion
        "grid": "rgba(148, 163, 184, 0.16)",
        "axis_line": "#334155",
        "ring_track": "#1B263B",
        "shadow": "0 12px 28px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.04)",
        "plotly_template": "plotly_dark",
    },
    "Light": {
        "bg": "#EFF3F8",
        "sidebar_bg": "#FFFFFF",
        "header_bg": "#111827",    # Crisp dark enterprise top bar (SolarWinds SEM)
        "header_text": "#F8FAFC",
        "header_muted": "#94A3B8",
        "panel_bg": "#FFFFFF",
        "panel_header": "#F8FAFC",
        "input_bg": "#F8FAFC",
        "border": "#D1D9E6",
        "border_hover": "#64748B",
        "text": "#0F172A",
        "muted": "#475569",
        "primary": "#D97706",
        "accent": "#0284C7",
        "accent_alt": "#7C3AED",
        "success": "#059669",
        "warning": "#D97706",
        "danger": "#E11D48",
        "grid": "rgba(15, 23, 42, 0.14)",
        "axis_line": "#475569",
        "ring_track": "#E2E8F0",
        "shadow": "0 6px 20px rgba(15, 23, 42, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.9)",
        "plotly_template": "plotly_white",
    },
}


# ---------------------------------------------------------------------------
# Custom Inline SVG Symbolic Shapes (Zero Emojis)
# ---------------------------------------------------------------------------
def svg_icon(name: str, color: str, size: int = 18) -> str:
    icons = {
        "shield": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3z"/>'
            '<polygon points="12 7.5 15 11 12 16 9 11 12 7.5"/></svg>'
        ),
        "pulse": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<polyline points="22 12 18 12 15 20 9 4 6 12 2 12"/></svg>'
        ),
        "cube": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/>'
            '<polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>'
        ),
        "radar": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/>'
            f'<line x1="12" y1="12" x2="18.36" y2="5.64"/><circle cx="12" cy="12" r="1.5" fill="{color}"/></svg>'
        ),
        "play": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<polygon points="6 4 20 12 6 20 6 4"/></svg>'
        ),
        "lock": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>'
        ),
        "nodes": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="5" r="2.5"/><circle cx="5" cy="18" r="2.5"/><circle cx="19" cy="18" r="2.5"/>'
            '<line x1="10.8" y1="7.2" x2="6.2" y2="15.8"/><line x1="13.2" y1="7.2" x2="17.8" y2="15.8"/>'
            '<line x1="7.5" y1="18" x2="16.5" y2="18"/></svg>'
        ),
        "alert": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<polygon points="12 2 22 19 2 19 12 2"/><line x1="12" y1="9" x2="12" y2="13"/>'
            f'<circle cx="12" cy="16.5" r="0.8" fill="{color}"/></svg>'
        ),
        "check": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2"/>'
            '<polyline points="8.5 12.5 11 15 16 9.5"/></svg>'
        ),
        "spark": (
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            '<polygon points="12 2 14.8 9.2 22 12 14.8 14.8 12 22 9.2 14.8 2 12 9.2 9.2 12 2"/></svg>'
        ),
    }
    return icons.get(name, "")


def sparkline_svg(values: List[float], color: str, width: int = 210, height: int = 34) -> str:
    """Generates a crisp inline SVG micro-sparkline from real round metrics."""
    if not values or len(values) < 2:
        y = height / 2
        return (
            f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
            f'<line x1="0" y1="{y}" x2="{width}" y2="{y}" stroke="{color}" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.6"/>'
            "</svg>"
        )
    vmin, vmax = min(values), max(values)
    span = (vmax - vmin) if (vmax - vmin) > 1e-9 else 1.0
    pad = 4
    pts = []
    for i, v in enumerate(values):
        x = (i / (len(values) - 1)) * width
        y = height - pad - ((v - vmin) / span) * (height - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    area = f"0,{height} {poly} {width},{height}"
    return (
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
        f'<polygon points="{area}" fill="{color}" fill-opacity="0.14"/>'
        f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )


def inject_theme_css(t: Dict[str, str]) -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {t["text"]};
        }}
        .stApp {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {t["sidebar_bg"]};
            border-right: 1px solid {t["border"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {t["text"]};
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: {t["input_bg"]} !important;
            border-color: {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="input"] input {{
            color: {t["text"]} !important;
        }}
        .block-container {{
            padding-top: 1rem;
            padding-bottom: 2.5rem;
            max-width: 1560px;
        }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}
        /* Sidebar vertical control pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 6px;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"] {{
            background: {t["panel_header"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            padding: 8px 12px;
            margin: 0 !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {{
            border-color: {t["primary"]};
        }}
        /* Top Command Bar (Enterprise Dark Header in both themes) */
        .cmd-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            background: {t["header_bg"]};
            border: 1px solid {t["border"]};
            border-left: 4px solid {t["primary"]};
            border-radius: 10px;
            padding: 13px 20px;
            margin-bottom: 16px;
            box-shadow: {t["shadow"]};
        }}
        .cmd-title {{
            display: flex;
            align-items: center;
            gap: 13px;
        }}
        .cmd-title h1 {{
            margin: 0;
            font-size: 1.18rem;
            font-weight: 700;
            color: {t["header_text"]};
            letter-spacing: -0.01em;
        }}
        .cmd-sub {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            color: {t["header_muted"]};
            margin-top: 2px;
        }}
        .pill-group {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 5px 11px;
            border-radius: 6px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.7rem;
            font-weight: 600;
            color: {t["header_text"]};
        }}
        .led {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }}
        /* 3D-Elevated KPI Stat Cards with Circular Icon & Sparkline */
        .kpi-card {{
            background: {t["panel_bg"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 14px 16px 10px 16px;
            box-shadow: {t["shadow"]};
            transition: transform 0.2s ease, border-color 0.2s ease;
            transform: perspective(900px) rotateX(1deg);
        }}
        .kpi-card:hover {{
            transform: perspective(900px) translateY(-3px) rotateX(0deg);
            border-color: var(--card-accent, {t["accent"]});
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .kpi-badge {{
            width: 38px;
            height: 38px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px solid var(--card-accent);
            background: rgba(128, 128, 128, 0.08);
            flex-shrink: 0;
        }}
        .kpi-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.67rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["muted"]};
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: {t["text"]};
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-delta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            font-weight: 600;
            margin-top: 2px;
        }}
        .kpi-spark {{
            margin-top: 8px;
        }}
        /* Grafana / SolarWinds Panel Header */
        .panel-hdr {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: {t["panel_header"]};
            border: 1px solid {t["border"]};
            border-bottom: none;
            border-radius: 10px 10px 0 0;
            padding: 9px 14px;
            margin-top: 10px;
        }}
        .panel-hdr-title {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: {t["text"]};
        }}
        .panel-hdr-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.64rem;
            color: {t["muted"]};
            padding: 2px 7px;
            border-radius: 4px;
            border: 1px solid {t["border"]};
        }}
        /* Advisory Feed Cards (AI Alarm Agent inspired) */
        .adv-wrap {{
            background: {t["panel_bg"]};
            border: 1px solid {t["border"]};
            border-radius: 0 0 10px 10px;
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 9px;
            min-height: 392px;
            box-shadow: {t["shadow"]};
        }}
        .adv-item {{
            display: flex;
            align-items: flex-start;
            gap: 11px;
            padding: 10px 12px;
            border-radius: 8px;
            background: {t["panel_header"]};
            border: 1px solid {t["border"]};
            border-left: 3px solid var(--adv-color);
        }}
        .adv-title {{
            font-family: 'Inter', sans-serif;
            font-size: 0.82rem;
            font-weight: 600;
            color: {t["text"]};
        }}
        .adv-desc {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            color: {t["muted"]};
            margin-top: 3px;
            line-height: 1.45;
        }}
        /* Verdict Banner */
        .verdict-box {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 16px 20px;
            border-radius: 10px;
            box-shadow: {t["shadow"]};
            margin: 12px 0;
            border: 1px solid var(--v-color);
            border-left: 5px solid var(--v-color);
            background: {t["panel_bg"]};
        }}
        .verdict-left {{
            display: flex;
            align-items: center;
            gap: 14px;
        }}
        .verdict-title {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1rem;
            font-weight: 700;
            color: var(--v-color);
        }}
        .verdict-meta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            color: {t["muted"]};
            margin-top: 3px;
        }}
        /* Buttons */
        .stButton > button {{
            background: {t["panel_header"]};
            color: {t["text"]};
            border: 1px solid {t["border"]};
            border-radius: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 600;
        }}
        .stButton > button:hover {{
            border-color: {t["primary"]};
            color: {t["primary"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def panel_header(title: str, icon_name: str, tag: str, t: Dict[str, str]) -> None:
    st.markdown(
        f"""
        <div class="panel-hdr">
            <div class="panel-hdr-title">{svg_icon(icon_name, t["accent"], 15)} <span>{title}</span></div>
            <span class="panel-hdr-tag">{tag}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_spark_card(
    label: str,
    value: str,
    delta: str,
    accent: str,
    delta_color: str,
    icon_name: str,
    spark_values: List[float],
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--card-accent: {accent};">
            <div class="kpi-top">
                <div class="kpi-badge">{svg_icon(icon_name, accent, 17)}</div>
                <div>
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-delta" style="color:{delta_color};">{delta}</div>
                </div>
            </div>
            <div class="kpi-spark">{sparkline_svg(spark_values, accent)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_full_ring_gauge(
    col, title: str, val: float, vmax: float, suffix: str, color: str, t: Dict[str, str]
) -> None:
    """Full 360-degree circular donut ring gauge."""
    clamped = max(0.0, min(val, vmax))
    remainder = max(0.0, vmax - clamped)
    display_val = f"{val:.2f}{suffix}" if vmax <= 1.0 else f"{val:.1f}{suffix}"

    fig = go.Figure(
        go.Pie(
            values=[clamped, remainder],
            hole=0.75,
            sort=False,
            direction="clockwise",
            rotation=0,
            textinfo="none",
            hoverinfo="skip",
            marker=dict(colors=[color, t["ring_track"]], line=dict(width=0)),
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=12, r=12, t=30, b=10),
        paper_bgcolor=t["panel_bg"],
        showlegend=False,
        title=dict(text=title, x=0.5, y=0.96, font=dict(size=11, family="JetBrains Mono", color=t["muted"])),
        annotations=[
            dict(
                text=f"<b>{display_val}</b>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=20, family="JetBrains Mono", color=t["text"]),
            )
        ],
    )
    col.plotly_chart(fig, use_container_width=True)


def style_plotly_2d(fig: go.Figure, t: Dict[str, str], height: int = 290) -> go.Figure:
    fig.update_layout(
        template=t["plotly_template"],
        height=height,
        margin=dict(l=22, r=18, t=22, b=40),
        paper_bgcolor=t["panel_bg"],
        plot_bgcolor=t["panel_bg"],
        font=dict(family="JetBrains Mono, Inter, monospace", size=11, color=t["text"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color=t["text"]),
        ),
        xaxis=dict(
            showline=True,
            linecolor=t["axis_line"],
            linewidth=1.2,
            gridcolor=t["grid"],
            zerolinecolor=t["grid"],
            tickfont=dict(color=t["text"], size=10),
            title_font=dict(color=t["text"], size=11),
        ),
        yaxis=dict(
            showline=True,
            linecolor=t["axis_line"],
            linewidth=1.2,
            gridcolor=t["grid"],
            zerolinecolor=t["grid"],
            tickfont=dict(color=t["text"], size=10),
            title_font=dict(color=t["text"], size=11),
        ),
    )
    return fig


def scene_axis_style(title: str, t: Dict[str, str]) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(color=t["text"], size=11)),
        tickfont=dict(color=t["text"], size=9),
        showbackground=True,
        backgroundcolor=t["panel_header"],
        gridcolor=t["grid"],
        showline=True,
        linecolor=t["axis_line"],
        zerolinecolor=t["axis_line"],
    )


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders (Newest-First)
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
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = IDSModel(
        input_dim=int(ckpt["input_dim"]),
        hidden_dims=tuple(ckpt.get("hidden_dims", (128, 64))),
        num_classes=int(ckpt["num_classes"]),
        dropout_rate=0.0,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, device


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
# Sidebar: Unified SOC Control Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    theme_mode = st.radio("INTERFACE THEME", options=["Dark", "Light"], horizontal=True, index=0)
    t = THEMES[theme_mode]
    inject_theme_css(t)

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;padding:10px 0 8px 0;border-bottom:1px solid {t['border']};">
            {svg_icon("shield", t["primary"], 24)}
            <div>
                <div style="font-family:'JetBrains Mono',monospace;font-weight:700;font-size:0.92rem;">AEGIS-FL SOC</div>
                <div style="font-family:'JetBrains Mono',monospace;font-size:0.64rem;color:{t['muted']};">FEDERATED IDS CONTROL</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    nav_page = st.radio(
        "WORKSPACE NAVIGATION",
        options=[
            "01 // COMMAND OVERVIEW",
            "02 // SIMULATION RUNNER",
            "03 // LIVE INSPECTOR",
            "04 // 3D TOPOLOGY & AUDIT",
        ],
        index=0,
    )

    st.markdown(f"<hr style='border-color:{t['border']};margin:12px 0;'>", unsafe_allow_html=True)

    available_ckpts = (
        sorted(CHECKPOINTS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if CHECKPOINTS_DIR.exists()
        else []
    )
    chosen_name: Optional[str] = None
    model: Optional[IDSModel] = None
    ckpt_meta: Dict[str, Any] = {}
    device = get_device(prefer_cuda=True)

    if available_ckpts:
        ckpt_names = [p.name for p in available_ckpts]
        chosen_name = st.selectbox("ACTIVE CHECKPOINT (NEWEST FIRST)", ckpt_names, index=0)
        model, ckpt_meta, device = load_checkpoint(str(CHECKPOINTS_DIR / chosen_name))

        dp_state = "ENABLED (DP-SGD)" if ckpt_meta.get("dp_enabled") else "DISABLED (BASELINE)"
        dp_color = t["success"] if ckpt_meta.get("dp_enabled") else t["warning"]
        st.markdown(
            f"""
            <div style="background:{t['panel_header']};border:1px solid {t['border']};border-radius:8px;padding:10px 12px;margin-top:8px;font-family:'JetBrains Mono',monospace;font-size:0.7rem;line-height:1.75;">
                <div><span style="color:{t['muted']};">PRIVACY:</span> <span style="color:{dp_color};font-weight:700;">{dp_state}</span></div>
                <div><span style="color:{t['muted']};">BEST ROUND:</span> {ckpt_meta.get('round', 'N/A')}</div>
                <div><span style="color:{t['muted']};">COMPUTE:</span> {str(device).upper()}</div>
                <div><span style="color:{t['muted']};">SCHEMA:</span> {ckpt_meta.get('input_dim', 77)}D -> {ckpt_meta.get('num_classes', 15)} CLS</div>
                {f'<div><span style="color:{t["muted"]};">BUDGET:</span> eps={ckpt_meta.get("epsilon", 0.0):.4f} / sigma={ckpt_meta.get("noise_multiplier")}</div>' if ckpt_meta.get("dp_enabled") else ''}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("No checkpoints found. Use 02 // SIMULATION RUNNER to train.")

    st.write("")
    attack_threshold = st.slider("ALERT THRESHOLD P(ATTACK)", 0.05, 0.95, 0.50, 0.05)
    skip_r0 = st.toggle("HIDE ROUND 0 INIT NOISE", value=True)
    if st.button("REFRESH TELEMETRY CACHE", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Top Enterprise Command Bar
# ---------------------------------------------------------------------------
dp_pill_label = "DP-SGD PROTECTED" if ckpt_meta.get("dp_enabled") else "BASELINE (NO DP)"
dp_pill_color = t["success"] if ckpt_meta.get("dp_enabled") else t["warning"]
st.markdown(
    f"""
    <div class="cmd-bar">
        <div class="cmd-title">
            {svg_icon("shield", t["primary"], 28)}
            <div>
                <h1>AEGIS-FL // Federated Privacy-Preserving Intrusion Detection</h1>
                <div class="cmd-sub">VIEW: {nav_page} // MODEL: {chosen_name or 'NONE'} // UNB CICIDS2017 (2.31M FLOWS)</div>
            </div>
        </div>
        <div class="pill-group">
            <div class="status-pill"><span class="led" style="background:{t['success']};box-shadow:0 0 8px {t['success']};"></span>SOC ONLINE</div>
            <div class="status-pill"><span class="led" style="background:{dp_pill_color};"></span>{dp_pill_label}</div>
            <div class="status-pill"><span class="led" style="background:{t['accent']};"></span>{str(device).upper()}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# PAGE 1: COMMAND OVERVIEW (Sparkline KPIs + 360 Rings + 3D + Advisory Feed)
# ===========================================================================
if nav_page == "01 // COMMAND OVERVIEW":
    histories = load_all_histories()

    if not histories:
        st.info("No experiment JSON logs found in results/. Open '02 // SIMULATION RUNNER' to run one.")
    else:
        rows = []
        summary_rows = []
        for run_name, payload in histories.items():
            rounds_list = payload.get("rounds", [])
            if not rounds_list:
                continue
            label = (
                f"{run_name.upper()} (DP σ={payload.get('noise_multiplier')})"
                if payload.get("dp_enabled")
                else f"{run_name.upper()} (BASELINE)"
            )
            for r in rounds_list:
                rows.append({"Run": label, "run_key": run_name, **r})

            last = rounds_list[-1]
            summary_rows.append(
                {
                    "run_key": run_name,
                    "Experiment": label,
                    "Round": last["round"],
                    "Accuracy (%)": round(last["accuracy"] * 100, 2),
                    "Loss": round(last["loss"], 4),
                    "Weighted-F1": round(last["weighted_f1"], 4),
                    "Macro-F1": round(last["macro_f1"], 4),
                    "Attack TPR (%)": round(last["attack_tpr"] * 100, 2),
                    "TPR @ 1% FPR (%)": round(last["tpr_at_1pct_fpr"] * 100, 2),
                    "FPR (%)": round(last["fpr"] * 100, 3),
                    "Per-Round Eps": round(last.get("max_epsilon", 0.0), 4),
                }
            )

        df_hist = pd.DataFrame(rows)
        df_summary = pd.DataFrame(summary_rows)

        # Dynamically bind to selected sidebar checkpoint
        active_run_key = chosen_name.replace("_best.pt", "") if chosen_name else None
        matched_rows = df_summary[df_summary["run_key"] == active_run_key] if active_run_key else pd.DataFrame()
        active_row = matched_rows.iloc[0] if not matched_rows.empty else df_summary.iloc[0]
        active_series = df_hist[(df_hist["run_key"] == active_row["run_key"]) & (df_hist["round"] > 0)]

        base_df = df_summary[df_summary["Per-Round Eps"] == 0]
        base_row = base_df.iloc[0] if not base_df.empty else None
        show_delta = (base_row is not None) and (active_row["run_key"] != base_row["run_key"])

        # Row 1: 4 Executive KPI Cards with Embedded SVG Sparklines
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            d_acc = f"{active_row['Accuracy (%)'] - base_row['Accuracy (%)']:+.2f}% vs baseline" if show_delta else f"ROUND {active_row['Round']} FINAL"
            kpi_spark_card(
                "GLOBAL ACCURACY",
                f"{active_row['Accuracy (%)']:.2f}%",
                d_acc,
                t["accent"],
                t["warning"] if show_delta else t["muted"],
                "shield",
                (active_series["accuracy"] * 100).tolist(),
            )
        with k2:
            d_tpr = f"{active_row['Attack TPR (%)'] - base_row['Attack TPR (%)']:+.2f}% vs baseline" if show_delta else "INTRUSION RECALL"
            kpi_spark_card(
                "ATTACK RECALL (TPR)",
                f"{active_row['Attack TPR (%)']:.2f}%",
                d_tpr,
                t["danger"],
                t["warning"] if show_delta else t["muted"],
                "alert",
                (active_series["attack_tpr"] * 100).tolist(),
            )
        with k3:
            fpr_diff = (active_row["FPR (%)"] - base_row["FPR (%)"]) if show_delta else 0.0
            d_fpr = f"{fpr_diff:+.3f}% vs baseline" if show_delta else "BENIGN FALSE ALARMS"
            kpi_spark_card(
                "FALSE POSITIVE RATE",
                f"{active_row['FPR (%)']:.3f}%",
                d_fpr,
                t["success"],
                t["success"] if fpr_diff <= 0 else t["danger"],
                "check",
                (active_series["fpr"] * 100).tolist(),
            )
        with k4:
            eps_val = active_row["Per-Round Eps"]
            kpi_spark_card(
                "PRIVACY BUDGET (EPS)",
                f"ε = {eps_val:.4f}" if eps_val > 0 else "NO DP",
                "OPACUS DP-SGD (δ=1E-5)" if eps_val > 0 else "UNPROTECTED BASELINE",
                t["accent_alt"],
                t["success"] if eps_val > 0 else t["warning"],
                "lock",
                active_series["loss"].tolist(),
            )

        st.write("")

        # Row 2: Full 360-Degree Circular SLA Rings
        panel_header("LIVE DETECTION SLA RINGS (360°)", "radar", active_row["Experiment"], t)
        g1, g2, g3, g4 = st.columns(4)
        render_full_ring_gauge(g1, "GLOBAL ACCURACY", active_row["Accuracy (%)"], 100.0, "%", t["accent"], t)
        render_full_ring_gauge(g2, "TPR @ 1% FPR", active_row["TPR @ 1% FPR (%)"], 100.0, "%", t["success"], t)
        render_full_ring_gauge(g3, "MACRO-F1 (15 CLS)", active_row["Macro-F1"] * 100.0, 100.0, "%", t["accent_alt"], t)
        render_full_ring_gauge(g4, "FPR HEADROOM (<1%)", active_row["FPR (%)"], 1.0, "%", t["primary"], t)

        # Row 3: 3D Convergence Trajectory + Automated Privacy & Threat Advisory Feed
        df_plot = df_hist[df_hist["round"] > 0].copy() if skip_r0 else df_hist.copy()
        df_plot["accuracy_pct"] = df_plot["accuracy"] * 100
        df_plot["tpr_pct"] = df_plot["attack_tpr"] * 100
        df_plot["fpr_pct"] = df_plot["fpr"] * 100
        palette = [t["accent"], t["danger"], t["accent_alt"], t["success"], t["primary"]]

        c_3d, c_adv = st.columns([1.45, 1.0])
        with c_3d:
            panel_header("3D FEDERATED CONVERGENCE TRAJECTORY", "cube", "DRAG TO ROTATE // MULTI-RUN", t)
            fig_3d = go.Figure()
            for idx, (run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                color = palette[idx % len(palette)]
                fig_3d.add_trace(
                    go.Scatter3d(
                        x=grp["round"],
                        y=grp["tpr_pct"],
                        z=grp["accuracy_pct"],
                        mode="lines+markers",
                        name=run_label,
                        line=dict(color=color, width=6),
                        marker=dict(size=6, color=color, line=dict(color=t["panel_bg"], width=1)),
                    )
                )
            fig_3d.update_layout(
                template=t["plotly_template"],
                height=392,
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor=t["panel_bg"],
                font=dict(color=t["text"], family="JetBrains Mono"),
                legend=dict(orientation="h", y=0.98, x=0.02, bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=t["text"])),
                scene=dict(
                    bgcolor=t["panel_bg"],
                    xaxis=scene_axis_style("ROUND", t),
                    yaxis=scene_axis_style("ATTACK TPR (%)", t),
                    zaxis=scene_axis_style("ACCURACY (%)", t),
                    camera=dict(eye=dict(x=1.55, y=-1.55, z=0.95)),
                ),
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with c_adv:
            panel_header("SOC & PRIVACY ADVISORIES", "spark", "LIVE DIAGNOSTICS", t)
            advisories = []
            if active_row["Per-Round Eps"] > 0:
                advisories.append((
                    t["success"], "lock", "Differential Privacy Active",
                    f"Per-round ε = {active_row['Per-Round Eps']:.4f} (δ=1e-5). Gradient inversion & membership inference risk mitigated."
                ))
            else:
                advisories.append((
                    t["warning"], "alert", "Unprotected Baseline Model",
                    "DP-SGD is disabled on this checkpoint. Enable Opacus DP-SGD in Simulation Runner for privacy guarantees."
                ))

            if active_row["FPR (%)"] < 0.5:
                advisories.append((
                    t["success"], "check", "SOC False-Alarm SLA Met",
                    f"FPR is {active_row['FPR (%)']:.3f}% (< 0.5% target), preventing analyst alert fatigue on benign flows."
                ))
            else:
                advisories.append((
                    t["danger"], "alert", "Elevated False Positive Rate",
                    f"FPR at {active_row['FPR (%)']:.3f}%. Raise Alert Threshold in sidebar or train additional rounds."
                ))

            if active_row["Macro-F1"] < 0.55:
                advisories.append((
                    t["primary"], "radar", "Minority Attack Class Imbalance",
                    f"Macro-F1 is {active_row['Macro-F1']:.4f} vs Weighted-F1 {active_row['Weighted-F1']:.4f}. Rare CICIDS2017 classes benefit from class weights."
                ))
            else:
                advisories.append((
                    t["accent"], "radar", "Balanced Multi-Class Separation",
                    f"Macro-F1 reached {active_row['Macro-F1']:.4f} across all 15 CICIDS2017 traffic classes."
                ))

            advisories.append((
                t["accent_alt"], "nodes", "Zero Raw Data Exfiltration",
                f"Only 18,882 IDSModel weights synced via Flower FedAvg across {active_row['Round']} rounds."
            ))

            adv_html = '<div class="adv-wrap">'
            for col_hex, ic, title_txt, desc_txt in advisories:
                adv_html += (
                    f'<div class="adv-item" style="--adv-color:{col_hex};">'
                    f'<div style="margin-top:2px;">{svg_icon(ic, col_hex, 17)}</div>'
                    f'<div><div class="adv-title">{title_txt}</div><div class="adv-desc">{desc_txt}</div></div>'
                    "</div>"
                )
            adv_html += "</div>"
            st.markdown(adv_html, unsafe_allow_html=True)

        # Row 4: Security Radar + Accuracy & Loss Time-Series
        r_col1, r_col2, r_col3 = st.columns([1.0, 1.0, 1.0])
        with r_col1:
            panel_header("SECURITY FINGERPRINT RADAR", "radar", "6-AXIS PROFILE", t)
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
                        name=row_s["run_key"].upper(),
                        line=dict(color=color, width=2.2),
                        opacity=0.6,
                    )
                )
            fig_radar.update_layout(
                template=t["plotly_template"],
                height=310,
                margin=dict(l=38, r=38, t=28, b=32),
                paper_bgcolor=t["panel_bg"],
                font=dict(color=t["text"], family="JetBrains Mono"),
                polar=dict(
                    bgcolor=t["panel_bg"],
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor=t["grid"], linecolor=t["axis_line"], tickfont=dict(size=9, color=t["text"])),
                    angularaxis=dict(gridcolor=t["grid"], linecolor=t["axis_line"], tickfont=dict(size=9, family="JetBrains Mono", color=t["text"])),
                ),
                legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center", font=dict(size=9, color=t["text"])),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with r_col2:
            panel_header("GLOBAL ACCURACY CURVE", "pulse", "FEDAVG ROUNDS", t)
            fig_acc = go.Figure()
            for idx, (run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                color = palette[idx % len(palette)]
                fig_acc.add_trace(
                    go.Scatter(
                        x=grp["round"],
                        y=grp["accuracy_pct"],
                        mode="lines+markers",
                        name=grp["run_key"].iloc[0].upper(),
                        line=dict(color=color, width=2.5, shape="spline"),
                    )
                )
            fig_acc.update_xaxes(title_text="Round", dtick=1)
            fig_acc.update_yaxes(title_text="Accuracy (%)")
            st.plotly_chart(style_plotly_2d(fig_acc, t, 310), use_container_width=True)

        with r_col3:
            panel_header("CROSS-ENTROPY LOSS DECAY", "pulse", "CONVERGENCE", t)
            fig_loss = go.Figure()
            for idx, (run_label, grp) in enumerate(df_plot.groupby("Run", sort=False)):
                color = palette[idx % len(palette)]
                fig_loss.add_trace(
                    go.Scatter(
                        x=grp["round"],
                        y=grp["loss"],
                        mode="lines+markers",
                        name=grp["run_key"].iloc[0].upper(),
                        line=dict(color=color, width=2.5, shape="spline"),
                    )
                )
            fig_loss.update_xaxes(title_text="Round", dtick=1)
            fig_loss.update_yaxes(title_text="Loss")
            st.plotly_chart(style_plotly_2d(fig_loss, t, 310), use_container_width=True)

        panel_header("EXPERIMENT TELEMETRY MATRIX", "nodes", f"{len(df_summary)} RUNS LOGGED", t)
        st.dataframe(df_summary.drop(columns=["run_key"]), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 2: REAL-TIME SIMULATION RUNNER
# ===========================================================================
elif nav_page == "02 // SIMULATION RUNNER":
    panel_header("REAL-TIME FEDERATED SIMULATION LAUNCHER", "play", "LIVE ROUND-BY-ROUND TELEMETRY", t)
    st.write("")

    c1, c2, c3 = st.columns(3)
    with c1:
        sim_run_name = st.text_input("EXPERIMENT RUN NAME", value="live_dp_run")
        sim_rounds = st.number_input("FEDERATED ROUNDS", min_value=1, max_value=30, value=4, step=1)
    with c2:
        sim_dp = st.toggle("ENABLE OPACUS DP-SGD", value=True)
        sim_sigma = st.slider("NOISE MULTIPLIER (SIGMA)", 0.1, 2.5, 1.2, 0.1, disabled=not sim_dp)
    with c3:
        sim_clip = st.slider("MAX GRADIENT NORM (C)", 0.5, 3.0, 1.0, 0.1, disabled=not sim_dp)
        sim_clients = st.number_input("EDGE CLIENTS", min_value=2, max_value=3, value=3, step=1)

    clean_name = sim_run_name.strip().replace(" ", "_") or "live_run"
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

    st.code(" ".join(cmd), language="bash")

    if st.button("LAUNCH REAL-TIME SIMULATION", use_container_width=True):
        history_file = RESULTS_DIR / f"{clean_name}_history.json"
        if history_file.exists():
            history_file.unlink()

        status_banner = st.info("Initializing Flower Simulation & Edge Nodes... Stay on this page to watch live updates.")
        progress_bar = st.progress(0)
        live_kpi_slot = st.empty()
        live_chart_slot = st.empty()
        panel_header("LIVE ENGINE STREAM", "pulse", "STDOUT / STDERR", t)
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
            log_slot.code("\n".join(log_lines[-24:]), language="text")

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
                            progress_bar.progress(min(1.0, cur_r / max(1, int(sim_rounds))))

                            df_live = pd.DataFrame(rounds_done)
                            df_live_nz = df_live[df_live["round"] > 0] if len(df_live) > 1 else df_live

                            with live_kpi_slot.container():
                                lk1, lk2, lk3, lk4 = st.columns(4)
                                with lk1:
                                    kpi_spark_card("CURRENT ROUND", f"{cur_r} / {int(sim_rounds)}", "LIVE FEDAVG", t["accent"], t["muted"], "nodes", df_live_nz["round"].tolist())
                                with lk2:
                                    kpi_spark_card("LIVE ACCURACY", f"{latest['accuracy'] * 100:.2f}%", f"LOSS: {latest['loss']:.4f}", t["success"], t["success"], "shield", (df_live_nz["accuracy"] * 100).tolist())
                                with lk3:
                                    kpi_spark_card("LIVE ATTACK TPR", f"{latest['attack_tpr'] * 100:.2f}%", f"TPR@1%: {latest['tpr_at_1pct_fpr'] * 100:.2f}%", t["danger"], t["muted"], "alert", (df_live_nz["attack_tpr"] * 100).tolist())
                                with lk4:
                                    kpi_spark_card("LIVE EPSILON", f"{latest.get('max_epsilon', 0.0):.4f}", "DP-SGD" if sim_dp else "NO DP", t["accent_alt"], t["success"], "lock", df_live_nz["loss"].tolist())

                            fig_live = make_subplots(
                                rows=1, cols=2,
                                subplot_titles=("LIVE GLOBAL ACCURACY (%)", "LIVE CROSS-ENTROPY LOSS"),
                            )
                            fig_live.add_trace(
                                go.Scatter(x=df_live_nz["round"], y=df_live_nz["accuracy"] * 100, mode="lines+markers", line=dict(color=t["accent"], width=3), marker=dict(size=8)),
                                row=1, col=1,
                            )
                            fig_live.add_trace(
                                go.Scatter(x=df_live_nz["round"], y=df_live_nz["loss"], mode="lines+markers", line=dict(color=t["danger"], width=3), marker=dict(size=8)),
                                row=1, col=2,
                            )
                            fig_live.update_layout(
                                template=t["plotly_template"],
                                height=295,
                                margin=dict(l=20, r=20, t=42, b=30),
                                paper_bgcolor=t["panel_bg"],
                                plot_bgcolor=t["panel_bg"],
                                font=dict(family="JetBrains Mono", size=11, color=t["text"]),
                                showlegend=False,
                            )
                            fig_live.update_xaxes(dtick=1, gridcolor=t["grid"], linecolor=t["axis_line"], tickfont=dict(color=t["text"]))
                            fig_live.update_yaxes(gridcolor=t["grid"], linecolor=t["axis_line"], tickfont=dict(color=t["text"]))
                            live_chart_slot.plotly_chart(fig_live, use_container_width=True)
                    except Exception:
                        pass

        ret_code = process.wait()
        if ret_code == 0:
            progress_bar.progress(1.0)
            status_banner.success(
                f"Simulation '{clean_name}' finished! Cache refreshed — switch to '01 // COMMAND OVERVIEW' to compare it in 3D."
            )
            st.cache_data.clear()
            st.cache_resource.clear()
        else:
            status_banner.error(f"Simulation exited with code {ret_code}. Inspect logs below.")


# ===========================================================================
# PAGE 3: LIVE PACKET INSPECTOR + 3D PCA MANIFOLD
# ===========================================================================
elif nav_page == "03 // LIVE INSPECTOR":
    if model is None:
        st.warning("Load a trained checkpoint first or run a simulation in '02 // SIMULATION RUNNER'.")
    else:
        benign_label = int(ckpt_meta.get("benign_label", 0))

        if DEFAULT_TEST_PARQUET.exists():
            df_test, label_col, feature_cols, pca_3d, manifold_pack = load_test_sample(
                str(DEFAULT_TEST_PARQUET)
            )
            if "sample_row" not in st.session_state:
                st.session_state.sample_row = df_test.sample(1, random_state=11).iloc[0]

            b1, b2, b3, b4 = st.columns([1, 1, 1.3, 0.9])
            with b1:
                if st.button("SAMPLE BENIGN FLOW", use_container_width=True):
                    st.session_state.sample_row = df_test[df_test[label_col] == benign_label].sample(1).iloc[0]
            with b2:
                if st.button("SAMPLE ATTACK FLOW", use_container_width=True):
                    st.session_state.sample_row = df_test[df_test[label_col] != benign_label].sample(1).iloc[0]
            with b3:
                cls_list = sorted(df_test[label_col].unique().tolist())
                chosen_cls = st.selectbox("TARGET CLASS ID", cls_list, label_visibility="collapsed")
            with b4:
                if st.button("INJECT CLASS", use_container_width=True):
                    st.session_state.sample_row = df_test[df_test[label_col] == chosen_cls].sample(1).iloc[0]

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
            v_icon = "alert" if is_attack else "check"
            v_title = (
                f"INTRUSION ALERT // PREDICTED CLASS {pred_cls}"
                if is_attack
                else f"VERIFIED BENIGN FLOW // CLASS {pred_cls}"
            )
            match_str = "EXACT MATCH" if pred_cls == true_cls else f"GROUND TRUTH: CLASS {true_cls}"

            st.markdown(
                f"""
                <div class="verdict-box" style="--v-color:{v_color};">
                    <div class="verdict-left">
                        {svg_icon(v_icon, v_color, 30)}
                        <div>
                            <div class="verdict-title">{v_title}</div>
                            <div class="verdict-meta">ATTACK PROBABILITY: {atk_prob * 100:.2f}% // {match_str} // LATENCY: {latency_ms:.2f} MS</div>
                        </div>
                    </div>
                    <div class="status-pill" style="background:{t['panel_header']};color:{t['text']};border-color:{t['border']};">
                        <span class="led" style="background:{v_color};box-shadow:0 0 8px {v_color};"></span>THRESHOLD {attack_threshold:.2f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            left_3d, right_dist = st.columns([1.35, 1.0])
            with left_3d:
                panel_header("3D PCA TRAFFIC FEATURE SPACE", "cube", "LIVE FLOW PROJECTION", t)
                pt_3d = pca_3d.transform(x_single)[0]
                is_benign_mask = manifold_pack[:, 3] == benign_label

                fig_man = go.Figure()
                fig_man.add_trace(
                    go.Scatter3d(
                        x=manifold_pack[is_benign_mask, 0],
                        y=manifold_pack[is_benign_mask, 1],
                        z=manifold_pack[is_benign_mask, 2],
                        mode="markers",
                        name="Benign Cluster",
                        marker=dict(size=2.6, color=t["accent"], opacity=0.4),
                    )
                )
                fig_man.add_trace(
                    go.Scatter3d(
                        x=manifold_pack[~is_benign_mask, 0],
                        y=manifold_pack[~is_benign_mask, 1],
                        z=manifold_pack[~is_benign_mask, 2],
                        mode="markers",
                        name="Attack Cluster",
                        marker=dict(size=3.0, color=t["danger"], opacity=0.58),
                    )
                )
                fig_man.add_trace(
                    go.Scatter3d(
                        x=[pt_3d[0]],
                        y=[pt_3d[1]],
                        z=[pt_3d[2]],
                        mode="markers",
                        name="Active Inspected Flow",
                        marker=dict(size=11, symbol="diamond", color=t["primary"], line=dict(color=t["text"], width=2)),
                    )
                )
                fig_man.update_layout(
                    template=t["plotly_template"],
                    height=385,
                    margin=dict(l=0, r=0, t=8, b=0),
                    paper_bgcolor=t["panel_bg"],
                    font=dict(color=t["text"], family="JetBrains Mono"),
                    legend=dict(orientation="h", y=0.98, x=0.02, bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=t["text"])),
                    scene=dict(
                        bgcolor=t["panel_bg"],
                        xaxis=scene_axis_style("PC-1", t),
                        yaxis=scene_axis_style("PC-2", t),
                        zaxis=scene_axis_style("PC-3", t),
                    ),
                )
                st.plotly_chart(fig_man, use_container_width=True)

            with right_dist:
                panel_header("CLASS CONFIDENCE DISTRIBUTION", "radar", "TOP-6 SOFTMAX", t)
                top_k = min(6, probs.shape[1])
                top_idx = np.argsort(probs[0])[::-1][:top_k]
                labels = [f"CLS {i} (BENIGN)" if i == benign_label else f"CLS {i} (ATK)" for i in top_idx]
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
                        textfont=dict(color=t["text"], size=10),
                    )
                )
                fig_bar.update_yaxes(autorange="reversed")
                fig_bar.update_xaxes(range=[0, 114], title_text="Probability (%)")
                st.plotly_chart(style_plotly_2d(fig_bar, t, 385), use_container_width=True)

            with st.expander("INSPECT 77 STANDARDIZED FLOW FEATURES"):
                st.dataframe(
                    pd.DataFrame({"Feature": feature_cols, "Z-Score Value": np.round(x_single[0], 4)}),
                    use_container_width=True,
                    height=220,
                    hide_index=True,
                )


# ===========================================================================
# PAGE 4: 3D TOPOLOGY & PRIVACY AUDIT
# ===========================================================================
elif nav_page == "04 // 3D TOPOLOGY & AUDIT":
    t_left, t_right = st.columns([1.3, 1.0])

    with t_left:
        panel_header("3D FEDERATED NETWORK TOPOLOGY", "nodes", "GRPC WEIGHT SYNC // ZERO RAW DATA", t)
        nodes_x = [0.0, -1.5, 1.5, 0.0, 0.0]
        nodes_y = [0.0, -1.1, -1.1, 1.5, 0.0]
        nodes_z = [2.0, 0.0, 0.0, 0.0, -1.2]
        node_names = [
            "FLOWER FEDAVG SERVER<br>(Central Aggregator)",
            "EDGE NODE 1<br>617k flows + Opacus DP-SGD",
            "EDGE NODE 2<br>617k flows + Opacus DP-SGD",
            "EDGE NODE 3<br>617k flows + Opacus DP-SGD",
            "GLOBAL TEST EVALUATOR<br>462k Unseen Flows",
        ]
        node_colors = [t["primary"], t["success"], t["success"], t["success"], t["accent_alt"]]
        node_sizes = [18, 13, 13, 13, 14]

        edges = [(0, 1), (0, 2), (0, 3), (0, 4)]
        edge_x, edge_y, edge_z = [], [], []
        for a, b in edges:
            edge_x += [nodes_x[a], nodes_x[b], None]
            edge_y += [nodes_y[a], nodes_y[b], None]
            edge_z += [nodes_z[a], nodes_z[b], None]

        fig_topo = go.Figure()
        fig_topo.add_trace(
            go.Scatter3d(
                x=edge_x, y=edge_y, z=edge_z,
                mode="lines", line=dict(color=t["accent"], width=4), hoverinfo="none",
            )
        )
        fig_topo.add_trace(
            go.Scatter3d(
                x=nodes_x, y=nodes_y, z=nodes_z,
                mode="markers+text",
                text=["FEDAVG SERVER", "EDGE-1 (DP)", "EDGE-2 (DP)", "EDGE-3 (DP)", "GLOBAL EVAL"],
                textposition="top center",
                textfont=dict(size=10, family="JetBrains Mono", color=t["text"]),
                hovertext=node_names,
                hoverinfo="text",
                marker=dict(size=node_sizes, color=node_colors, symbol="diamond", line=dict(color=t["text"], width=1.5)),
            )
        )
        fig_topo.update_layout(
            template=t["plotly_template"],
            height=430,
            margin=dict(l=0, r=0, t=8, b=0),
            paper_bgcolor=t["panel_bg"],
            showlegend=False,
            scene=dict(
                bgcolor=t["panel_bg"],
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                camera=dict(eye=dict(x=1.7, y=1.4, z=0.8)),
            ),
        )
        st.plotly_chart(fig_topo, use_container_width=True)

    with t_right:
        panel_header("SECURITY & PRIVACY SPECIFICATION", "lock", "AUDIT REPORT", t)
        audit_df = pd.DataFrame(
            [
                ("Orchestration", "Flower (FedAvg) over gRPC"),
                ("Neural Architecture", "IDSModel MLP (77 -> 128 -> 64 -> 15)"),
                ("DP-Safe Normalization", "nn.LayerNorm + ReLU(inplace=False)"),
                ("Input Scaling", "StandardScaler (Z-score normalized)"),
                ("Privacy Mechanism", "Meta Opacus DP-SGD (Poisson Sampling)"),
                ("Gradient Clipping (C)", "1.0 per-sample L2 norm bound"),
                ("Gaussian Noise (sigma)", "0.8 noise multiplier"),
                ("Privacy Budget", "eps ~ 0.6155 / round (delta = 1e-5)"),
                ("Training Dataset", "UNB CICIDS2017 (2,313,810 flows)"),
                ("Hardware Target", "NVIDIA RTX 4060 Laptop GPU (CUDA 12.4)"),
            ],
            columns=["Subsystem", "Specification"],
        )
        st.dataframe(audit_df, use_container_width=True, hide_index=True, height=430)
