"""
Anomaly & Performance Monitoring page – underperformance events, inverter rankings,
daily energy loss, and performance ratio heatmap.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from pathlib import Path

from app.data_utils import (
    load_underperformance_events, load_inverter_ranking, load_clean_data,
    get_plant_label, PLANT_COLORS, FIGURES_DIR,
)

_AMBER = "#F59E0B"
_BLUE  = "#3B82F6"
_RED   = "#EF4444"
_GREEN = "#22C55E"
_SLATE = "#94A3B8"


def _dark(fig, height=380):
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


def render():
    st.markdown("## ⚠️ Anomaly & Performance Monitoring")
    st.caption(
        "Sustained underperformance events detected on the full dataset via model residuals. "
        "All 21 events are in Plant 2. Thresholds are plant-specific and tuned to residual spread."
    )

    events  = load_underperformance_events()
    ranking = load_inverter_ranking()
    df      = load_clean_data()

    # ── KPIs ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
    div[data-testid="stMetricValue"] *, div[data-testid="stMetricValue"] {
        white-space: normal !important;
        text-overflow: unset !important;
        overflow: visible !important;
        word-break: break-word !important;
        font-size: 1.15rem !important;
    }
    </style>
    """, unsafe_allow_html=True)
    total_loss = events["estimated_energy_loss_kwh"].sum()
    avg_dur    = events["duration_minutes"].mean()
    worst_inv  = events.groupby("SOURCE_KEY")["estimated_energy_loss_kwh"].sum().idxmax()

    k1, k2, k3, k4 = st.columns([0.85, 1.15, 1.0, 1.4])
    k1.metric("Total Events", len(events), "All in Plant 2")
    k2.metric("Total Est. Loss", f"{total_loss/1000:.1f} MWh", "DC energy (includes training data)")
    k3.metric("Avg Event Duration", f"{avg_dur:.0f} min")
    k4.metric("Worst Inverter", worst_inv, "by event loss")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Event Log", "📊 Inverter Ranking", "📉 Daily Energy Loss", "🗺️ PR Heatmap",
    ])

    # ──────────────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Underperformance Events (All-Data Pass)")
        st.caption(
            "Events flagged where modelled shortfall exceeds plant-specific threshold AND ≥25% shortfall "
            "persists for ≥3 consecutive 15-min intervals (≥45 min) during high irradiance."
        )

        # filter
        inv_options = ["All"] + sorted(events["SOURCE_KEY"].unique().tolist())
        inv_filter  = st.selectbox("Filter by Inverter", inv_options, key="evt_inv_filter")
        ev_disp = events.copy() if inv_filter == "All" else events[events["SOURCE_KEY"] == inv_filter]

        # display
        ev_disp2 = ev_disp[[
            "event_id", "SOURCE_KEY", "start_time", "end_time",
            "duration_minutes", "avg_shortfall_kw", "max_shortfall_kw", "estimated_energy_loss_kwh"
        ]].copy()
        ev_disp2.columns = [
            "Event ID", "Inverter", "Start Time", "End Time",
            "Duration (min)", "Avg Shortfall (kW)", "Max Shortfall (kW)", "Est. Loss (kWh)"
        ]
        ev_disp2["Est. Loss (kWh)"] = ev_disp2["Est. Loss (kWh)"].round(1)
        ev_disp2["Avg Shortfall (kW)"] = ev_disp2["Avg Shortfall (kW)"].round(1)
        ev_disp2["Max Shortfall (kW)"] = ev_disp2["Max Shortfall (kW)"].round(1)
        st.dataframe(ev_disp2, use_container_width=True, hide_index=True)

        # timeline
        st.markdown("### Event Timeline (Gantt)")
        ev_disp["start_time"] = pd.to_datetime(ev_disp["start_time"])
        ev_disp["end_time"]   = pd.to_datetime(ev_disp["end_time"])
        ev_sorted = ev_disp.sort_values("start_time")

        fig_gantt = go.Figure()
        for _, row in ev_sorted.iterrows():
            fig_gantt.add_shape(
                type="rect",
                x0=row["start_time"], x1=row["end_time"],
                y0=row["SOURCE_KEY"], y1=row["SOURCE_KEY"],
                line=dict(color=_RED, width=6),
            )
        # use scatter to get tooltips
        fig_gantt.add_scatter(
            x=ev_sorted["start_time"] + (ev_sorted["end_time"] - ev_sorted["start_time"]) / 2,
            y=ev_sorted["SOURCE_KEY"],
            mode="markers",
            marker=dict(color=_RED, size=8, symbol="diamond"),
            text=ev_sorted.apply(
                lambda r: f"{r['event_id']}<br>{r['duration_minutes']} min<br>{r['estimated_energy_loss_kwh']:.0f} kWh loss",
                axis=1,
            ),
            hoverinfo="text",
            showlegend=False,
        )
        fig_gantt.update_layout(
            title_text="Underperformance Event Timeline",
            xaxis_title="Date", yaxis_title="Inverter",
            height=max(300, len(ev_sorted["SOURCE_KEY"].unique()) * 40 + 80),
        )
        fig_gantt = _dark(fig_gantt, height=max(300, len(ev_sorted["SOURCE_KEY"].unique()) * 40 + 80))
        st.plotly_chart(fig_gantt, use_container_width=True)

        # energy loss by inverter bar
        st.markdown("### Estimated Energy Loss by Inverter (all events)")
        by_inv = events.groupby("SOURCE_KEY")["estimated_energy_loss_kwh"].sum().sort_values(ascending=True).reset_index()
        fig_bar = go.Figure(go.Bar(
            x=by_inv["estimated_energy_loss_kwh"],
            y=by_inv["SOURCE_KEY"].str[:14],
            orientation="h",
            marker_color=_RED,
            text=[f"{v:.0f} kWh" for v in by_inv["estimated_energy_loss_kwh"]],
            textposition="outside",
        ))
        fig_bar.update_layout(title_text="Total Estimated Energy Loss per Inverter (kWh)", showlegend=False)
        fig_bar = _dark(fig_bar, height=360)
        st.plotly_chart(fig_bar, use_container_width=True)

        st.warning(
            "All 21 events are in Plant 2, where the combined model achieves R² ≈ 0.83, so some flags "
            "may reflect model error rather than genuine hardware faults. Events occur at high irradiance "
            "(mean ≈ 0.66 kW/m²), consistent with midday shortfalls rather than low-light artefacts. "
            "Clipping, curtailment, shading, soiling, meter or sensor faults cannot be ruled out from this data."
        )

    # ──────────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### Fleet Inverter Ranking")
        st.caption("Estimated shortfall vs fleet-typical expected power. Ranked by overall performance ratio (PR = actual / expected DC energy).")

        plant_rank_filter = st.selectbox(
            "Plant", [None, 4135001, 4136001],
            format_func=lambda x: "All Plants" if x is None else get_plant_label(x),
            key="rank_plant_filter",
        )
        rank_disp = ranking.copy()
        if plant_rank_filter:
            rank_disp = rank_disp[rank_disp["PLANT_ID"] == plant_rank_filter]

        rank_disp = rank_disp.sort_values("overall_pr")

        colors = [
            _RED if pr < 0.85 else (_AMBER if pr < 0.95 else _GREEN)
            for pr in rank_disp["overall_pr"]
        ]
        fig_rank = go.Figure(go.Bar(
            x=rank_disp["overall_pr"],
            y=rank_disp["SOURCE_KEY"].str[:14],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f}" for v in rank_disp["overall_pr"]],
            textposition="outside",
            textfont=dict(size=9),
        ))
        fig_rank.add_vline(x=1.0, line_dash="dot", line_color=_SLATE,
                           annotation_text="PR = 1.0", annotation_font_color=_SLATE)
        fig_rank.update_layout(
            title_text="Overall Performance Ratio per Inverter",
            xaxis=dict(range=[0.75, 1.12]),
            showlegend=False,
        )
        fig_rank = _dark(fig_rank, height=max(350, len(rank_disp) * 22 + 80))
        st.plotly_chart(fig_rank, use_container_width=True)

        # total energy loss bar
        rank_loss = rank_disp.sort_values("total_energy_loss_kwh", ascending=False).copy()
        rank_loss["Plant"] = rank_loss["PLANT_ID"].map(get_plant_label)
        fig_loss = px.bar(
            rank_loss, x="SOURCE_KEY", y="total_energy_loss_kwh",
            color="Plant",
            color_discrete_map={get_plant_label(pid): PLANT_COLORS[pid] for pid in PLANT_COLORS},
            labels={"total_energy_loss_kwh": "Total Energy Loss (kWh)", "SOURCE_KEY": "Inverter"},
            title="Total Estimated Energy Loss per Inverter (kWh)",
        )
        fig_loss.update_xaxes(tickangle=-45, tickfont=dict(size=8))
        fig_loss = _dark(fig_loss, height=360)
        st.plotly_chart(fig_loss, use_container_width=True)

        # table
        cols_show = ["PLANT_ID", "SOURCE_KEY", "total_actual_kwh", "total_expected_kwh",
                     "total_energy_loss_kwh", "overall_pr", "rank_pr", "rank_loss"]
        rank_table = rank_disp[cols_show].copy()
        rank_table["PLANT_ID"] = rank_table["PLANT_ID"].map(get_plant_label)
        rank_table.columns = ["Plant","Inverter","Actual (kWh)","Expected (kWh)","Loss (kWh)","PR","Rank PR","Rank Loss"]
        for col in ["Actual (kWh)", "Expected (kWh)", "Loss (kWh)"]:
            rank_table[col] = rank_table[col].round(0).astype(int)
        rank_table["PR"] = rank_table["PR"].round(4)
        st.dataframe(rank_table, use_container_width=True, hide_index=True)

    # ──────────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("### Daily Energy Loss by Plant")
        daily_loss_img = FIGURES_DIR / "daily_energy_loss_by_plant.png"
        if daily_loss_img.exists():
            st.image(str(daily_loss_img), use_container_width=True)
        else:
            # Build dynamically if figure missing
            df_feat = load_clean_data()
            df_feat["DATE"] = pd.to_datetime(df_feat["DATE_TIME"]).dt.date
            daily = df_feat.groupby(["DATE", "PLANT_ID"])["DC_POWER_CORRECTED"].sum().mul(0.25 / 1000).reset_index()
            daily.columns = ["DATE", "PLANT_ID", "MWh"]
            daily["Plant"] = daily["PLANT_ID"].map(get_plant_label)
            fig_daily = px.bar(
                daily, x="DATE", y="MWh", color="Plant",
                barmode="group",
                color_discrete_map={get_plant_label(pid): PLANT_COLORS[pid] for pid in PLANT_COLORS},
                title="Daily DC Energy (MWh)",
            )
            fig_daily = _dark(fig_daily, height=380)
            st.plotly_chart(fig_daily, use_container_width=True)

        # worst inverters figure
        st.markdown("### Worst Inverters – Actual vs Expected (pre-generated)")
        worst_img = FIGURES_DIR / "worst_inverters_actual_vs_expected.png"
        if worst_img.exists():
            st.image(str(worst_img), use_container_width=True)

    # ──────────────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### Performance Ratio Heatmap (pre-generated)")
        st.caption("Heatmap of daily performance ratio per inverter. Blue = above expected; Red = below expected.")
        pr_img = FIGURES_DIR / "performance_ratio_heatmap.png"
        if pr_img.exists():
            st.image(str(pr_img), use_container_width=True)
        else:
            st.info("Pre-generated heatmap not found. Run `python run_all.py --stage optimize` to generate it.")

        st.divider()
        st.markdown("#### Methodology Notes")
        st.markdown("""
- **Thresholds:** Plant-specific absolute shortfall thresholds (Plant 1: 100 kW ≈ 2×val σ; Plant 2: 220 kW ≈ 2×val σ) combined with a 25% percentage shortfall gate.
- **Persistence:** Events require ≥3 consecutive 15-min intervals (≥45 min) of sustained shortfall.
- **Irradiance gate:** Only periods with IRRADIATION ≥ 0.05 kW/m² are evaluated.
- **Energy figures:** DC energy; all-data pass includes training data so figures are not out-of-sample.
- **Caveat:** Plant 2 model R² ≈ 0.83; some flags may reflect model error rather than genuine deficits.
- **Shortfall label:** "Estimated shortfall vs fleet-typical expected power" — not confirmed degradation or loss.
""")
