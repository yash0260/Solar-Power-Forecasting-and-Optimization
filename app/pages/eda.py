"""
EDA & Data Insights page – exploratory visualisations from the data audit.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from pathlib import Path

from app.data_utils import (
    load_clean_data, get_plant_label, PLANT_COLORS, FIGURES_DIR,
)

_AMBER = "#F59E0B"
_BLUE  = "#3B82F6"
_SLATE = "#94A3B8"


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


def render():
    st.markdown("## 📊 EDA & Data Insights")
    st.caption("Exploratory analysis of the raw and cleaned solar generation + weather telemetry.")

    df = load_clean_data()
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    df["hour"] = df["DATE_TIME"].dt.hour
    df["DATE"] = df["DATE_TIME"].dt.date

    # ── filters ───────────────────────────────────────────────────────────────
    with st.expander("🔧 Filters", expanded=False):
        plant_filter = st.multiselect(
            "Select Plants", options=[4135001, 4136001],
            format_func=get_plant_label,
            default=[4135001, 4136001],
            key="eda_plant_filter",
        )
    if plant_filter:
        df = df[df["PLANT_ID"].isin(plant_filter)]

    tab1, tab2, tab3, tab4 = st.tabs(["🌞 Power Profiles", "🌡️ Weather", "🔧 Inverter Health", "📑 Dataset Stats"])

    # ──────────────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Diurnal DC Power Profile (by Plant)")

        hourly = (
            df.groupby(["PLANT_ID", "hour"])["DC_POWER_CORRECTED"]
            .agg(["mean", "std"])
            .reset_index()
        )
        fig = go.Figure()
        for pid, grp in hourly.groupby("PLANT_ID"):
            color = PLANT_COLORS[pid]
            fig.add_scatter(
                x=grp["hour"], y=grp["mean"],
                name=get_plant_label(pid),
                mode="lines",
                line=dict(color=color, width=2.5),
            )
            fig.add_scatter(
                x=pd.concat([grp["hour"], grp["hour"][::-1]]),
                y=pd.concat([grp["mean"] + grp["std"], (grp["mean"] - grp["std"])[::-1]]),
                fill="toself", fillcolor=color.replace(")", ",0.15)").replace("rgb", "rgba"),
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=False, name=f"±1σ {get_plant_label(pid)}",
            )
        fig.update_layout(title_text="Mean ± 1σ DC Power by Hour of Day (kW)", xaxis_title="Hour", yaxis_title="DC Power (kW)")
        fig = _dark(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Daily Total Generation (Fleet)")
        daily = (
            df.groupby(["DATE", "PLANT_ID"])["DC_POWER_CORRECTED"]
            .sum().mul(0.25 / 1000).reset_index()
        )
        daily.columns = ["DATE", "PLANT_ID", "MWh"]
        daily["Plant"] = daily["PLANT_ID"].map(get_plant_label)
        fig2 = px.bar(
            daily, x="DATE", y="MWh", color="Plant",
            barmode="group",
            color_discrete_map={get_plant_label(pid): PLANT_COLORS[pid] for pid in PLANT_COLORS},
            title="Daily DC Energy Output per Plant (MWh)",
        )
        fig2 = _dark(fig2, height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # ──────────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### Irradiation vs DC Power")
        sample = df.sample(min(5000, len(df)), random_state=42).copy()
        sample["Plant"] = sample["PLANT_ID"].map(get_plant_label)
        fig3 = px.scatter(
            sample, x="IRRADIATION", y="DC_POWER_CORRECTED",
            color="Plant",
            color_discrete_map={get_plant_label(pid): PLANT_COLORS[pid] for pid in PLANT_COLORS},
            opacity=0.45,
            labels={"DC_POWER_CORRECTED": "DC Power (kW)", "IRRADIATION": "Irradiation (kW/m²)"},
            title="Irradiation vs Corrected DC Power (sample 5 000)",
        )
        fig3 = _dark(fig3, height=380)
        st.plotly_chart(fig3, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("### Ambient vs Module Temperature")
            fig4 = px.scatter(
                sample, x="AMBIENT_TEMPERATURE", y="MODULE_TEMPERATURE",
                color="Plant",
                color_discrete_map={get_plant_label(pid): PLANT_COLORS[pid] for pid in PLANT_COLORS},
                opacity=0.5,
                title="Ambient vs Module Temp (°C)",
            )
            fig4 = _dark(fig4, height=320)
            st.plotly_chart(fig4, use_container_width=True)

        with col_r:
            st.markdown("### Irradiation Distribution")
            fig5 = go.Figure()
            for pid, grp in df.groupby("PLANT_ID"):
                fig5.add_histogram(
                    x=grp["IRRADIATION"], name=get_plant_label(pid),
                    marker_color=PLANT_COLORS[pid], opacity=0.7, nbinsx=50,
                )
            fig5.update_layout(barmode="overlay", title_text="Irradiation Distribution (kW/m²)")
            fig5 = _dark(fig5, height=320)
            st.plotly_chart(fig5, use_container_width=True)

        # correlation
        st.markdown("### Feature Correlation (Numeric)")
        num_cols = ["DC_POWER_CORRECTED", "AC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
        corr = df[num_cols].corr()
        fig6 = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdYlGn",
            title="Pearson Correlation Matrix",
        )
        fig6 = _dark(fig6, height=360)
        st.plotly_chart(fig6, use_container_width=True)

    # ──────────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("### Inverter DC Output Boxplot")

        plant_sel = st.selectbox(
            "Select Plant", [4135001, 4136001],
            format_func=get_plant_label, key="eda_inv_plant",
        )
        sub = df[df["PLANT_ID"] == plant_sel]
        inv_medians = sub.groupby("SOURCE_KEY")["DC_POWER_CORRECTED"].median().sort_values()
        ordered_keys = inv_medians.index.tolist()

        fig7 = go.Figure()
        for inv in ordered_keys:
            inv_data = sub[sub["SOURCE_KEY"] == inv]["DC_POWER_CORRECTED"]
            fig7.add_box(
                y=inv_data, name=inv[:12],
                marker_color=PLANT_COLORS[plant_sel],
                line_color=PLANT_COLORS[plant_sel],
                fillcolor=PLANT_COLORS[plant_sel].replace(")", ",0.25)").replace("rgb", "rgba") if "rgb" in PLANT_COLORS[plant_sel] else PLANT_COLORS[plant_sel] + "40",
            )
        fig7.update_layout(
            title_text=f"DC Power Distribution by Inverter – {get_plant_label(plant_sel)}",
            xaxis_tickangle=-45,
            showlegend=False,
        )
        fig7 = _dark(fig7, height=420)
        st.plotly_chart(fig7, use_container_width=True)

        st.markdown("### Performance Ratio Heatmap (pre-generated)")
        pr_img = FIGURES_DIR / "performance_ratio_heatmap.png"
        if pr_img.exists():
            st.image(str(pr_img), use_container_width=True)

    # ──────────────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### Dataset Summary")

        total = len(df)
        plants = df["PLANT_ID"].nunique()
        inverters = df["SOURCE_KEY"].nunique()
        date_range = f"{df['DATE'].min()} → {df['DATE'].max()}"
        nulls = df.isnull().sum().sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows (filtered)", f"{total:,}")
        c2.metric("Plants", plants)
        c3.metric("Inverters", inverters)
        c4.metric("Null values", nulls)

        st.markdown(f"**Date range:** {date_range}")

        st.markdown("#### Numeric Summary")
        desc = df[["DC_POWER_CORRECTED", "AC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]].describe().T
        desc.columns = ["Count", "Mean", "Std", "Min", "25%", "Median", "75%", "Max"]
        desc = desc.round(3)
        st.dataframe(desc, use_container_width=True)

        st.markdown("#### DC Scale Correction Note")
        st.info(
            "Plant 1 raw AC/DC ratio was ~0.098, implying the DC sensor records in Watts while AC is in kW "
            "(or a ×10 hardware scale error). All Plant 1 DC values were divided by 10, yielding a corrected "
            "AC/DC median of 0.9785 – consistent with Plant 2 (0.9784) and typical inverter efficiency."
        )
