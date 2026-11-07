"""
Optimization Pipeline Execution and Diagnostics Generation.
Executes Part 3 performance monitoring on:
1. Held-out test period (2020-06-13 to 2020-06-17)
2. Complete dataset (all 34 days)

Produces:
- reports/underperformance_events.csv
- reports/underperformance_events_test_period.csv
- reports/inverter_ranking.csv
- reports/inverter_ranking_test_period.csv
- reports/figures/worst_inverters_actual_vs_expected.png
- reports/figures/daily_energy_loss_by_plant.png
- reports/figures/performance_ratio_heatmap.png
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure src can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import get_output_paths, ensure_directories, TARGET_COL
from src.features import prepare_features_and_splits
from src.optimization import (
    load_best_model_and_encoder,
    expected_power,
    detect_underperformance,
    compute_daily_energy_summary,
    inverter_ranking,
)


def plot_worst_inverters_actual_vs_expected(df, p_expected, worst_inverters, fig_path):
    """
    Plots actual vs expected timeseries for the lowest PR / highest loss inverters.
    """
    df_plot = df.copy()
    df_plot["P_expected"] = p_expected
    if not pd.api.types.is_datetime64_any_dtype(df_plot["DATE_TIME"]):
        df_plot["DATE_TIME"] = pd.to_datetime(df_plot["DATE_TIME"])

    n_inv = len(worst_inverters)
    fig, axes = plt.subplots(n_inv, 1, figsize=(14, 4 * n_inv), sharex=True)
    if n_inv == 1:
        axes = [axes]

    for ax, inv in zip(axes, worst_inverters):
        sub = df_plot[df_plot["SOURCE_KEY"] == inv].sort_values("DATE_TIME")
        # Subsample a clear window (e.g., middle 5 days) for visual clarity
        dates = sub["DATE_TIME"].dt.date.unique()
        if len(dates) > 5:
            mid_dates = dates[len(dates)//2 - 2 : len(dates)//2 + 3]
            sub = sub[sub["DATE_TIME"].dt.date.isin(mid_dates)]

        plant_id = sub["PLANT_ID"].iloc[0]
        ax.plot(sub["DATE_TIME"], sub[TARGET_COL], label="Actual DC Power", color="#1f77b4", linewidth=1.8)
        ax.plot(sub["DATE_TIME"], sub["P_expected"], label="Model Expected DC Power", color="#d62728", linestyle="--", linewidth=1.6)
        ax.fill_between(
            sub["DATE_TIME"],
            sub[TARGET_COL],
            sub["P_expected"],
            where=(sub["P_expected"] > sub[TARGET_COL]),
            color="#ff9896",
            alpha=0.4,
            label="Underperformance Gap"
        )
        ax.set_title(f"Inverter {inv} (Plant {plant_id}) - Actual vs Expected Telemetry", fontsize=12, fontweight="bold")
        ax.set_ylabel("Power (kW)", fontsize=10)
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[-1].set_xlabel("Date and Time", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved worst inverters plot to: {fig_path}")


def plot_daily_energy_loss_by_plant(daily_summary, fig_path):
    """
    Plots daily aggregate energy loss (kWh) bar chart comparing Plant 1 and Plant 2.
    """
    plant_daily = daily_summary.groupby(["PLANT_ID", "DATE"])["energy_loss_kwh"].sum().reset_index()
    plant_daily["Plant"] = plant_daily["PLANT_ID"].map({4135001: "Plant 1", 4136001: "Plant 2"})

    pivot_loss = plant_daily.pivot(index="DATE", columns="Plant", values="energy_loss_kwh").fillna(0)

    fig, ax = plt.subplots(figsize=(14, 6))
    pivot_loss.plot(kind="bar", ax=ax, width=0.8, color=["#1f77b4", "#ff7f0e"], edgecolor="black", alpha=0.85)

    ax.set_title("Estimated Daily Underperformance Energy Loss by Plant (kWh)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Total Energy Loss (kWh)", fontsize=11)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Facility", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved daily energy loss bar chart to: {fig_path}")


def plot_performance_ratio_heatmap(daily_summary, fig_path):
    """
    Plots a heatmap of performance ratio (PR) by inverter and day.
    """
    piv = daily_summary.pivot(index="SOURCE_KEY", columns="DATE", values="performance_ratio")

    fig, ax = plt.subplots(figsize=(16, 12))
    # Cap PR visually between 0.4 and 1.2 to highlight degradation and suppress extreme outliers
    sns.heatmap(
        piv,
        cmap="RdYlGn",
        vmin=0.5,
        vmax=1.1,
        ax=ax,
        cbar_kws={"label": "Performance Ratio (Actual / Expected Energy)"},
        linewidths=0.5,
        linecolor="#f0f0f0"
    )

    ax.set_title("Inverter Performance Ratio (PR) Heatmap Across Monitored Operational Days", fontsize=14, fontweight="bold")
    ax.set_xlabel("Monitoring Date", fontsize=11)
    ax.set_ylabel("Inverter Identifier (SOURCE_KEY)", fontsize=11)
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Saved PR heatmap to: {fig_path}")


def run_optimization_pipeline(quick=False):
    """
    Runs underperformance detection and ranking on test data and full data,
    producing required CSV reports and figures.
    """
    paths = ensure_directories(quick=quick)
    fig_dir = paths["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("\n=======================================================")
    print("      STAGE 3: PERFORMANCE OPTIMIZATION PIPELINE       ")
    print("=======================================================\n")

    # 1. Load model and full clean dataset
    model, encoder = load_best_model_and_encoder(quick=quick)
    clean_csv = paths["processed_data"] / "clean_merged.csv"
    if not clean_csv.exists():
        clean_csv = Path("data/processed/clean_merged.csv")

    full_df = pd.read_csv(clean_csv)
    full_df["DATE_TIME"] = pd.to_datetime(full_df["DATE_TIME"])

    # 2. Prepare test partition for separate evaluation
    train_df, val_df, test_df, split_info = prepare_features_and_splits(quick=quick)

    # -------------------------------------------------------------
    # 3. Analyze Full Dataset
    # -------------------------------------------------------------
    print("Computing expected power and underperformance on full dataset...")
    p_exp_full = expected_power(full_df, model=model, encoder=encoder, quick=quick)
    ann_full, events_full = detect_underperformance(full_df, p_expected=p_exp_full)
    rankings_full = inverter_ranking(full_df, p_expected=p_exp_full)
    daily_summary_full = compute_daily_energy_summary(full_df, p_expected=p_exp_full)

    # Save full CSVs
    events_full_path = paths["reports"] / "underperformance_events.csv"
    events_full.to_csv(events_full_path, index=False)
    print(f"Saved underperformance events to: {events_full_path} ({len(events_full)} events)")

    rankings_full_path = paths["reports"] / "inverter_ranking.csv"
    rankings_full.to_csv(rankings_full_path, index=False)
    print(f"Saved inverter rankings to: {rankings_full_path} ({len(rankings_full)} inverters)")

    # -------------------------------------------------------------
    # 4. Analyze Held-Out Test Period Separately
    # -------------------------------------------------------------
    print("\nComputing expected power and underperformance on test period...")
    p_exp_test = expected_power(test_df, model=model, encoder=encoder, quick=quick)
    ann_test, events_test = detect_underperformance(test_df, p_expected=p_exp_test)
    rankings_test = inverter_ranking(test_df, p_expected=p_exp_test)

    events_test_path = paths["reports"] / "underperformance_events_test_period.csv"
    events_test.to_csv(events_test_path, index=False)
    print(f"Saved test period underperformance events to: {events_test_path} ({len(events_test)} events)")

    rankings_test_path = paths["reports"] / "inverter_ranking_test_period.csv"
    rankings_test.to_csv(rankings_test_path, index=False)
    print(f"Saved test period inverter rankings to: {rankings_test_path} ({len(rankings_test)} inverters)")

    # -------------------------------------------------------------
    # 5. Generate Optimization Diagnostic Figures
    # -------------------------------------------------------------
    print("\nGenerating diagnostic figures...")
    # Worst inverters (lowest overall PR)
    worst_invs = rankings_full.sort_values("overall_pr")["SOURCE_KEY"].head(3).tolist()

    plot_worst_inverters_actual_vs_expected(
        full_df,
        p_exp_full,
        worst_invs,
        fig_dir / "worst_inverters_actual_vs_expected.png"
    )

    plot_daily_energy_loss_by_plant(
        daily_summary_full,
        fig_dir / "daily_energy_loss_by_plant.png"
    )

    plot_performance_ratio_heatmap(
        daily_summary_full,
        fig_dir / "performance_ratio_heatmap.png"
    )

    print("\nStage 3 optimization outputs generated successfully.")
    return events_full, rankings_full, events_test, rankings_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", default=False)
    args = parser.parse_args()
    run_optimization_pipeline(quick=args.quick)
