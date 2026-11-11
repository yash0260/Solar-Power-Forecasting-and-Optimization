"""
Model Performance page – metrics, comparisons, residuals, feature importances,
actual vs predicted time series, and weather ablation.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import warnings
from pathlib import Path

from app.data_utils import (
    load_metadata, load_model_comparison, load_per_plant_sanity,
    load_weather_ablation, load_featured_data, load_model_and_encoder,
    get_plant_label, PLANT_COLORS, FIGURES_DIR, MODELS_DIR,
)
from src.config import TARGET_COL
from src.features import FEATURE_LIST

import joblib

_AMBER = "#F59E0B"
_BLUE  = "#3B82F6"
_SLATE = "#94A3B8"
_GREEN = "#22C55E"
_RED   = "#EF4444"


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


@st.cache_data(show_spinner=False)
def _get_test_predictions():
    """Return test-split actual and predicted values for all 3 models."""
    df = load_featured_data()
    # chronological test split: last 5 days
    df = df.copy()
    df["DATE"] = df["DATE_TIME"].dt.date
    unique_dates = sorted(df["DATE"].unique())
    test_dates = unique_dates[-5:]
    test_df = df[df["DATE"].isin(test_dates)].copy().reset_index(drop=True)

    model_files = {
        "Linear Regression": MODELS_DIR / "linear_regression.joblib",
        "Random Forest":     MODELS_DIR / "random_forest.joblib",
        "XGBoost":           MODELS_DIR / "xgboost.joblib",
    }

    results = {}
    for name, path in model_files.items():
        if path.exists():
            try:
                m = joblib.load(path)
                X = test_df[FEATURE_LIST]
                preds = m.predict(X)
                results[name] = preds
            except Exception as e:
                results[name] = np.zeros(len(test_df))
        else:
            results[name] = np.zeros(len(test_df))

    test_df["actual"] = test_df[TARGET_COL].values
    for name, preds in results.items():
        test_df[name] = preds

    return test_df


def render():
    st.markdown("## 🤖 Model Performance")
    st.caption("Evaluation metrics, predictions, residuals, and ablation study on the held-out test split.")

    meta  = load_metadata()
    comp  = load_model_comparison()
    sanity = load_per_plant_sanity()
    ablation = load_weather_ablation()

    # ── summary metrics ───────────────────────────────────────────────────────
    st.markdown("### Overall Test Metrics")
    cols = st.columns(3)
    model_colors = {"Linear Regression": _AMBER, "Random Forest": _BLUE, "XGBoost": "#A855F7"}
    for i, row in comp.iterrows():
        with cols[i]:
            badge = "✅ Selected" if row["Model"] == meta["selected_best_model"] else ""
            st.markdown(f"""
<div style="background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.1); border-radius:12px; padding:16px;">
  <div style="color:{model_colors.get(row['Model'], _AMBER)}; font-weight:700; font-size:1rem;">{row['Model']} {badge}</div>
  <div style="margin-top:10px; color:#e2e8f0;">
    <div>RMSE: <b>{row['Overall_RMSE']:.2f} kW</b></div>
    <div>MAE:  <b>{row['Overall_MAE']:.2f} kW</b></div>
    <div>R²:   <b>{row['Overall_R2']:.4f}</b></div>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Actual vs Predicted", "📉 Residuals", "🌿 Feature Importance",
        "🏭 Per-Plant", "🌤️ Weather Ablation",
    ])

    # ── actual vs predicted ───────────────────────────────────────────────────
    with tab1:
        st.markdown("### Actual vs Predicted DC Power – Test Period")

        with st.spinner("Loading test-split predictions…"):
            test_df = _get_test_predictions()

        model_sel = st.selectbox(
            "Model", ["Linear Regression", "Random Forest", "XGBoost"],
            key="model_ts_sel",
        )
        plant_sel = st.selectbox(
            "Plant filter", [None, 4135001, 4136001],
            format_func=lambda x: "All Plants" if x is None else get_plant_label(x),
            key="model_ts_plant",
        )

        disp = test_df.copy()
        if plant_sel:
            disp = disp[disp["PLANT_ID"] == plant_sel]

        # aggregate by timestamp
        ts_agg = disp.groupby("DATE_TIME").agg(
            actual=(TARGET_COL, "sum"),
            predicted=(model_sel, "sum"),
        ).reset_index()

        fig = go.Figure()
        fig.add_scatter(x=ts_agg["DATE_TIME"], y=ts_agg["actual"],
                        name="Actual", line=dict(color=_AMBER, width=2))
        fig.add_scatter(x=ts_agg["DATE_TIME"], y=ts_agg["predicted"],
                        name=f"{model_sel} Predicted",
                        line=dict(color=_BLUE, width=1.5, dash="dash"))
        fig.update_layout(title_text="Fleet DC Power – Actual vs Predicted (kW)", height=420)
        fig = _dark(fig, height=420)
        st.plotly_chart(fig, use_container_width=True)

        # scatter
        fig2 = go.Figure(go.Scatter(
            x=disp[TARGET_COL], y=disp[model_sel],
            mode="markers", marker=dict(color=_AMBER, size=3, opacity=0.4),
            name="Inverter-level",
        ))
        max_val = max(disp[TARGET_COL].max(), disp[model_sel].max())
        fig2.add_scatter(x=[0, max_val], y=[0, max_val],
                         mode="lines", line=dict(color=_SLATE, dash="dot"), name="y=x")
        fig2.update_layout(title_text="Predicted vs Actual Scatter (inverter-level)", height=420,
                            xaxis_title="Actual DC Power (kW)", yaxis_title="Predicted DC Power (kW)")
        fig2 = _dark(fig2, height=420)
        st.plotly_chart(fig2, use_container_width=True)

    # ── residuals ─────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### Residual Analysis")

        with st.spinner("Computing residuals…"):
            test_df2 = _get_test_predictions()

        model_r = st.selectbox("Model", ["Linear Regression", "Random Forest", "XGBoost"], key="resid_model")
        test_df2["residual"] = test_df2[model_r] - test_df2[TARGET_COL]

        cl, cr = st.columns(2)
        with cl:
            fig3 = go.Figure(go.Scatter(
                x=test_df2[TARGET_COL], y=test_df2["residual"],
                mode="markers", marker=dict(color=_AMBER, size=3, opacity=0.4),
            ))
            fig3.add_hline(y=0, line_dash="dot", line_color=_SLATE)
            fig3.update_layout(title_text="Residuals vs Actual", xaxis_title="Actual (kW)", yaxis_title="Residual (kW)")
            fig3 = _dark(fig3, height=350)
            st.plotly_chart(fig3, use_container_width=True)

        with cr:
            fig4 = go.Figure(go.Histogram(x=test_df2["residual"], nbinsx=60, marker_color=_BLUE, opacity=0.85))
            fig4.update_layout(title_text="Residual Distribution", xaxis_title="Residual (kW)")
            fig4 = _dark(fig4, height=350)
            st.plotly_chart(fig4, use_container_width=True)

        st.markdown("### Error by Hour of Day")
        test_df2["abs_err"] = test_df2["residual"].abs()
        hourly_err = test_df2.groupby("hour")["abs_err"].mean().reset_index()
        fig5 = px.bar(hourly_err, x="hour", y="abs_err",
                       labels={"abs_err": "Mean Abs Error (kW)", "hour": "Hour of Day"},
                       title="Mean Absolute Error by Hour",
                       color_discrete_sequence=[_AMBER])
        fig5 = _dark(fig5, height=320)
        st.plotly_chart(fig5, use_container_width=True)

    # ── feature importance ────────────────────────────────────────────────────
    with tab3:
        st.markdown("### Feature Importances")

        model_fi = st.selectbox("Model", ["XGBoost", "Random Forest"], key="fi_model")
        slug = model_fi.lower().replace(" ", "_")
        m_path = MODELS_DIR / f"{slug}.joblib"

        m_obj = None
        if m_path.exists():
            try:
                m_obj = joblib.load(m_path)
            except Exception:
                m_obj = None

        if m_obj is not None and hasattr(m_obj, "feature_importances_"):
            imps = m_obj.feature_importances_
            fi_df = pd.DataFrame({"Feature": FEATURE_LIST, "Importance": imps})
            fi_df = fi_df.sort_values("Importance", ascending=True)
            fig6 = go.Figure(go.Bar(
                x=fi_df["Importance"], y=fi_df["Feature"],
                orientation="h",
                marker=dict(
                    color=fi_df["Importance"],
                    colorscale=[[0,"#1e3a5f"],[0.5,"#3B82F6"],[1,"#F59E0B"]],
                ),
                text=[f"{v:.4f}" for v in fi_df["Importance"]],
                textposition="outside",
            ))
            fig6.update_layout(title_text=f"{model_fi} Feature Importances", height=420, showlegend=False)
            fig6 = _dark(fig6, height=420)
            st.plotly_chart(fig6, use_container_width=True)
        else:
            fi_img = FIGURES_DIR / "feature_importance.png"
            if fi_img.exists():
                st.image(str(fi_img), use_container_width=True)

    # ── per-plant breakdown ───────────────────────────────────────────────────
    with tab4:
        st.markdown("### Per-Plant RMSE & R²")

        rows = []
        for row in comp.itertuples():
            rows.append({"Model": row.Model, "Plant": "Plant 1", "RMSE": row.Plant1_RMSE, "R2": row.Plant1_R2})
            rows.append({"Model": row.Model, "Plant": "Plant 2", "RMSE": row.Plant2_RMSE, "R2": row.Plant2_R2})
        pp_df = pd.DataFrame(rows)

        fig7 = px.bar(pp_df, x="Model", y="RMSE", color="Plant", barmode="group",
                       color_discrete_map={"Plant 1": _AMBER, "Plant 2": _BLUE},
                       title="Per-Plant RMSE (kW)")
        fig7 = _dark(fig7, height=340)
        st.plotly_chart(fig7, use_container_width=True)

        # standalone per-plant sanity models
        st.markdown("### Standalone Per-Plant Sanity Models")
        c1, c2 = st.columns(2)
        for key, pid, col in [("plant1", 4135001, c1), ("plant2", 4136001, c2)]:
            d = sanity.get(key, {})
            with col:
                st.markdown(f"**{get_plant_label(pid)}**")
                st.metric("RMSE", f"{d.get('test_rmse', 'N/A'):.2f} kW" if d else "N/A")
                st.metric("R²",   f"{d.get('test_r2',   0):.4f}"       if d else "N/A")

        st.info(
            "Standalone per-plant models fit each plant's own scale so they do not by themselves validate "
            "the Plant 1 DC/10 correction; that assumption rests on the DC/AC ratio check from Part 1. "
            "Plant 2 is harder to predict across every model."
        )

    # ── weather ablation ──────────────────────────────────────────────────────
    with tab5:
        st.markdown("### XGBoost Weather Ablation Study")
        st.caption("Ablation run for XGBoost only – weather features withheld from the model.")

        with_w = ablation.get("with_weather", {})
        without_w = ablation.get("without_weather", {})

        c1, c2 = st.columns(2)
        c1.metric(
            label="RMSE with Weather",
            value=f"{with_w.get('test_rmse', 0):.2f} kW",
            help=f"R²: {with_w.get('test_r2', 0):.4f}"
        )
        delta_val = without_w.get('test_rmse', 0) - with_w.get('test_rmse', 0)
        c2.metric(
            label="RMSE without Weather",
            value=f"{without_w.get('test_rmse', 0):.2f} kW",
            delta=f"+{delta_val:.1f} kW",
            delta_color="inverse",
            help=f"R²: {without_w.get('test_r2', 0):.4f}"
        )

        metrics = ["RMSE", "MAE", "R²"]
        with_vals   = [with_w.get("test_rmse",0), with_w.get("test_mae",0), with_w.get("test_r2",0)]
        without_vals = [without_w.get("test_rmse",0), without_w.get("test_mae",0), without_w.get("test_r2",0)]

        fig8 = go.Figure()
        fig8.add_bar(name="With Weather", x=metrics[:2], y=with_vals[:2], marker_color=_GREEN)
        fig8.add_bar(name="Without Weather", x=metrics[:2], y=without_vals[:2], marker_color=_RED)
        fig8.update_layout(barmode="group", title_text="RMSE / MAE Comparison (kW)")
        fig8 = _dark(fig8, height=320)
        st.plotly_chart(fig8, use_container_width=True)

        st.warning(
            "Removing weather features (irradiation, temperature) causes a large increase in prediction error "
            f"(RMSE rises from {with_w.get('test_rmse',0):.0f} → {without_w.get('test_rmse',0):.0f} kW, "
            f"R² drops from {with_w.get('test_r2',0):.3f} → {without_w.get('test_r2',0):.3f}). "
            "This ablation was run for XGBoost only."
        )
