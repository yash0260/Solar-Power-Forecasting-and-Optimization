"""
Prediction Simulator page – real-time DC power prediction from user-supplied inputs.
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from app.data_utils import (
    predict_from_row, load_clean_data, load_metadata,
    get_plant_label, PLANT_COLORS, PLANT_IDS,
)

_AMBER = "#F59E0B"
_BLUE  = "#3B82F6"
_SLATE = "#94A3B8"
_GREEN = "#22C55E"


def _dark(fig, height=350):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font_color="#e2e8f0",
        height=height,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
    )
    return fig


@st.cache_data(show_spinner=False)
def _get_inverter_list(plant_id: int):
    df = load_clean_data()
    return sorted(df[df["PLANT_ID"] == plant_id]["SOURCE_KEY"].unique().tolist())


def _gauge(value: float, title: str, max_val: float = 1200.0):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        delta={"reference": max_val * 0.5, "suffix": " kW"},
        title={"text": title, "font": {"color": "#e2e8f0", "size": 14}},
        number={"suffix": " kW", "font": {"color": "#F59E0B", "size": 28}},
        gauge={
            "axis": {"range": [0, max_val], "tickcolor": "#475569"},
            "bar": {"color": _AMBER, "thickness": 0.25},
            "bgcolor": "rgba(255,255,255,0.04)",
            "bordercolor": "rgba(255,255,255,0.1)",
            "steps": [
                {"range": [0, max_val * 0.33], "color": "rgba(239,68,68,0.2)"},
                {"range": [max_val * 0.33, max_val * 0.66], "color": "rgba(245,158,11,0.15)"},
                {"range": [max_val * 0.66, max_val], "color": "rgba(34,197,94,0.15)"},
            ],
            "threshold": {
                "line": {"color": _GREEN, "width": 3},
                "thickness": 0.75,
                "value": max_val * 0.7,
            },
        },
    ))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=260, margin=dict(t=40, b=10, l=20, r=20))
    return fig


def render():
    st.markdown("## 🔮 Real-Time Prediction Simulator")
    st.caption("Adjust environmental conditions and time parameters to see the model's DC power forecast.")

    meta = load_metadata()

    # ── input panel ───────────────────────────────────────────────────────────
    with st.form("sim_form"):
        st.markdown("### ⚙️ Input Parameters")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Plant & Inverter**")
            plant_id = st.selectbox(
                "Plant", PLANT_IDS, format_func=get_plant_label, key="sim_plant",
            )
            inv_list = _get_inverter_list(plant_id)
            source_key = st.selectbox("Inverter", inv_list, key="sim_inv")

        with col2:
            st.markdown("**Time**")
            hour = st.slider("Hour of Day", 5, 18, 11, key="sim_hour")
            minute = st.select_slider("Minute", [0, 15, 30, 45], value=0, key="sim_min")
            day_of_year = st.slider("Day of Year", 136, 169, 155,
                                    help="15 May = 136 … 17 Jun = 169", key="sim_doy")

        with col3:
            st.markdown("**Weather Conditions**")
            irradiation = st.slider("Irradiation (kW/m²)", 0.0, 1.2, 0.65, 0.01, key="sim_irr")
            ambient_temp = st.slider("Ambient Temp (°C)", 20.0, 40.0, 28.0, 0.5, key="sim_amb")
            module_temp = st.slider("Module Temp (°C)", 25.0, 65.0, 40.0, 0.5, key="sim_mod")

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    # ── prediction ────────────────────────────────────────────────────────────
    if submitted or True:   # always show (default values)
        with st.spinner("Running inference…"):
            pred_kw = predict_from_row(
                irradiation=irradiation,
                ambient_temp=ambient_temp,
                module_temp=module_temp,
                hour=hour,
                minute=minute,
                day_of_year=day_of_year,
                plant_id=plant_id,
                source_key=source_key,
            )
        energy_kwh = pred_kw * 0.25   # one 15-min interval

        st.divider()
        st.markdown("### 📊 Prediction Results")

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(_gauge(pred_kw, "Predicted DC Power"), use_container_width=True)
        with g2:
            st.markdown("""
            <style>
            div[data-testid="stMetricValue"] *, div[data-testid="stMetricValue"] {
                white-space: normal !important;
                text-overflow: unset !important;
                overflow: visible !important;
                word-break: break-word !important;
                font-size: 1.2rem !important;
            }
            </style>
            """, unsafe_allow_html=True)
            k1, k2, k3 = st.columns([1.0, 1.15, 1.35])
            k1.metric("DC Power",    f"{pred_kw:.1f} kW")
            k2.metric("Energy (15 min)", f"{energy_kwh:.1f} kWh")
            k3.metric("Model",       meta["selected_best_model"])

            st.markdown(f"""
<div style="background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.1); border-radius:12px; padding:16px; margin-top:12px;">
  <div style="color:#94a3b8; font-size:0.82rem; margin-bottom:8px;">INPUTS SUMMARY</div>
  <table style="width:100%; color:#e2e8f0; font-size:0.85rem;">
    <tr><td>Plant</td><td><b>{get_plant_label(plant_id)}</b></td></tr>
    <tr><td>Inverter</td><td><b>{source_key[:18]}</b></td></tr>
    <tr><td>Time</td><td><b>{hour:02d}:{minute:02d}</b> (DoY {day_of_year})</td></tr>
    <tr><td>Irradiation</td><td><b>{irradiation:.2f} kW/m²</b></td></tr>
    <tr><td>Ambient Temp</td><td><b>{ambient_temp:.1f} °C</b></td></tr>
    <tr><td>Module Temp</td><td><b>{module_temp:.1f} °C</b></td></tr>
    <tr><td>ΔT (Module-Amb)</td><td><b>{module_temp - ambient_temp:.1f} °C</b></td></tr>
  </table>
</div>
""", unsafe_allow_html=True)

        # ── irradiation sweep ──────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📈 Irradiation Sensitivity Sweep")
        irr_vals = np.linspace(0.0, 1.2, 50)
        sweep_preds = [
            predict_from_row(irr, ambient_temp, module_temp, hour, minute, day_of_year, plant_id, source_key)
            for irr in irr_vals
        ]
        fig_sweep = go.Figure()
        fig_sweep.add_scatter(
            x=irr_vals, y=sweep_preds,
            mode="lines+markers",
            line=dict(color=PLANT_COLORS.get(plant_id, _AMBER), width=2.5),
            marker=dict(size=5),
            name="Predicted DC Power",
        )
        fig_sweep.add_vline(x=irradiation, line_dash="dot", line_color=_SLATE,
                             annotation_text=f"Selected: {irradiation:.2f}", annotation_font_color=_SLATE)
        fig_sweep.update_layout(
            title_text="Predicted DC Power vs Irradiation (all other inputs fixed)",
            xaxis_title="Irradiation (kW/m²)", yaxis_title="DC Power (kW)",
        )
        fig_sweep = _dark(fig_sweep, height=360)
        st.plotly_chart(fig_sweep, use_container_width=True)

        # ── hour of day sweep ──────────────────────────────────────────────────
        st.markdown("### 🕐 Time-of-Day Sweep")
        hours_vals = list(range(5, 19))
        hour_preds = [
            predict_from_row(irradiation, ambient_temp, module_temp, h, 0, day_of_year, plant_id, source_key)
            for h in hours_vals
        ]
        fig_hour = go.Figure(go.Bar(
            x=hours_vals, y=hour_preds,
            marker_color=[
                _AMBER if h == hour else PLANT_COLORS.get(plant_id, _BLUE)
                for h in hours_vals
            ],
        ))
        fig_hour.update_layout(
            title_text="Predicted DC Power by Hour of Day (all other inputs fixed)",
            xaxis_title="Hour", yaxis_title="DC Power (kW)",
        )
        fig_hour = _dark(fig_hour, height=320)
        st.plotly_chart(fig_hour, use_container_width=True)

    st.divider()
    st.info(
        f"**Model:** {meta['selected_best_model']} | "
        f"Test RMSE ≈ {meta['best_test_rmse']:.1f} kW | "
        f"Predictions are for a single 15-min interval. "
        "Do not extrapolate beyond the training distribution (May–Jun 2020, two Indian plants)."
    )
