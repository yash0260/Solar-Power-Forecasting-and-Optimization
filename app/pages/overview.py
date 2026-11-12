"""
Overview / Home page – project summary, KPIs, and high-level insights.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from pathlib import Path

from app.data_utils import (
    load_metadata, load_model_comparison, load_inverter_ranking,
    load_underperformance_events, load_clean_data, get_plant_label,
    PLANT_COLORS, FIGURES_DIR,
)

_AMBER = "#F59E0B"
_BLUE  = "#3B82F6"
_GREEN = "#22C55E"
_RED   = "#EF4444"
_SLATE = "#94A3B8"


def _plotly_dark(fig, height=320):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font_color="#e2e8f0",
        height=height,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.1)"),
    )
    return fig


def render():
    st.markdown('<div class="hero-title">Solar Power Forecasting<br>& Performance Optimization</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">AI-powered analysis of two Indian solar plants · 34 days · 15-min resolution · B.Tech EE Final Year Project</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    meta = load_metadata()
    comp = load_model_comparison()
    events = load_underperformance_events()
    ranking = load_inverter_ranking()
    df = load_clean_data()

    # ── KPI row ───────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
    div[data-testid="stMetricValue"] *, div[data-testid="stMetricValue"] {
        white-space: normal !important;
        text-overflow: unset !important;
        overflow: visible !important;
        word-break: break-word !important;
        font-size: 1.25rem !important;
    }
    div[data-testid="stMetricDelta"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    </style>
    """, unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns([1.35, 0.95, 1.15, 0.95, 1.05])
    best_rmse = meta["best_test_rmse"]
    best_r2   = meta["test_metrics"]["r2"]
    total_rows = len(df)
    total_events = len(events)
    worst_pr = ranking["overall_pr"].min()

    k1.metric("Best Model", meta["selected_best_model"], "Selected by RMSE")
    k2.metric("Test RMSE", f"{best_rmse:.1f} kW", f"R² = {best_r2:.4f}")
    k3.metric("Dataset Size", f"{total_rows:,} rows", "2 plants × 22 inverters")
    k4.metric("Anomaly Events", f"{total_events}", "Flagged (all-data pass)")
    k5.metric("Lowest Fleet PR", f"{worst_pr:.3f}", "Quc1TzYxW2pYoWX")

    st.divider()

    # ── model comparison bar ──────────────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 📊 Model RMSE Comparison")
        models = comp["Model"].tolist()
        rmse_overall = comp["Overall_RMSE"].tolist()
        rmse_p1 = comp["Plant1_RMSE"].tolist()
        rmse_p2 = comp["Plant2_RMSE"].tolist()

        fig = go.Figure()
        fig.add_bar(name="Overall", x=models, y=rmse_overall, marker_color=_AMBER, opacity=0.9)
        fig.add_bar(name="Plant 1", x=models, y=rmse_p1, marker_color=_BLUE, opacity=0.85)
        fig.add_bar(name="Plant 2", x=models, y=rmse_p2, marker_color="#A855F7", opacity=0.85)
        fig.update_layout(barmode="group", title_text="Test RMSE by Model & Plant (kW)")
        fig = _plotly_dark(fig)
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### ⚡ Daily DC Energy by Plant")
        df["DATE"] = pd.to_datetime(df["DATE_TIME"]).dt.date
        daily = (
            df.groupby(["DATE", "PLANT_ID"])["DC_POWER_CORRECTED"]
            .sum()
            .mul(0.25 / 1000)   # kWh → MWh
            .reset_index()
        )
        daily.columns = ["DATE", "PLANT_ID", "MWh"]

        fig2 = go.Figure()
        for pid, grp in daily.groupby("PLANT_ID"):
            fig2.add_scatter(
                x=grp["DATE"], y=grp["MWh"],
                name=get_plant_label(pid),
                mode="lines+markers",
                line=dict(color=PLANT_COLORS[pid], width=2),
                marker=dict(size=4),
            )
        fig2.update_layout(title_text="Fleet Daily Energy Output (MWh)")
        fig2 = _plotly_dark(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── inverter health overview + event table ────────────────────────────────
    col3, col4 = st.columns([1.3, 1])

    with col3:
        st.markdown("#### 🔧 Inverter Performance Ratio (All Inverters)")
        ranking_sorted = ranking.sort_values("overall_pr")
        colors = [
            _RED if pr < 0.85 else (_AMBER if pr < 0.95 else _GREEN)
            for pr in ranking_sorted["overall_pr"]
        ]
        fig3 = go.Figure(go.Bar(
            x=ranking_sorted["overall_pr"],
            y=ranking_sorted["SOURCE_KEY"].str[:12],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in ranking_sorted["overall_pr"]],
            textposition="outside",
            textfont=dict(size=9),
        ))
        fig3.add_vline(x=1.0, line_dash="dot", line_color=_SLATE, annotation_text="Fleet avg", annotation_font_color=_SLATE)
        fig3.update_layout(
            title_text="Overall Performance Ratio (actual / expected DC energy)",
            height=520, showlegend=False,
            xaxis=dict(range=[0.75, 1.1]),
        )
        fig3 = _plotly_dark(fig3, height=520)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("#### ⚠️ Top Underperformance Events")
        ev_display = events[["event_id","SOURCE_KEY","start_time","duration_minutes","estimated_energy_loss_kwh"]].copy()
        ev_display.columns = ["Event", "Inverter", "Start", "Dur (min)", "Loss (kWh)"]
        ev_display["Loss (kWh)"] = ev_display["Loss (kWh)"].round(0).astype(int)
        ev_display["Start"] = ev_display["Start"].dt.strftime("%m-%d %H:%M")
        ev_display["Inverter"] = ev_display["Inverter"].str[:14]
        st.dataframe(ev_display, use_container_width=True, hide_index=True, height=480)

    st.divider()

    # ── project info ──────────────────────────────────────────────────────────
    st.markdown("#### ℹ️ Project Overview")
    c1, c2, c3 = st.columns(3)
    c1.markdown("""
**Dataset**
- 2 plants, India (May–Jun 2020)
- 34 days, 15-min intervals
- 22 inverters per plant
- 68,845 clean merged rows
""")
    c2.markdown("""
**Models Trained**
- Linear Regression ✅ *selected*
- Random Forest
- XGBoost (tuned)
- Chronological 70/15/15 split
""")
    c3.markdown("""
**Pipeline**
- Data audit → preprocessing → EDA
- Feature engineering → training
- Evaluation → optimization
- Anomaly detection → this dashboard
""")
