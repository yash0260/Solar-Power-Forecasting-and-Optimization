"""
EDA Script: Generates all EDA figures for notebooks and reports.
Outputs:
- dc_vs_irradiation.png: DC_POWER_CORRECTED vs IRRADIATION (colored by plant)
- dc_vs_temperature.png: DC power vs MODULE_TEMPERATURE and AMBIENT_TEMPERATURE
- diurnal_daily_profile.png: Average DC power by hour of day and daily total generation per plant
- inverter_performance_comparison.png: Per-inverter comparison (box plot) to spot underperformers
- correlation_heatmap.png: Feature correlation matrix heatmap
- missing_data_gap_analysis.png: Missing timestamps & intraday gap distribution
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Ensure src can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import get_output_paths, ensure_directories

def generate_eda_figures(quick=False):
    paths = ensure_directories(quick=quick)
    fig_dir = paths["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    clean_csv = paths["processed_data"] / "clean_merged.csv"
    if not clean_csv.exists():
        # Fallback to root if running in quick mode
        clean_csv = Path("data/processed/clean_merged.csv")
        
    df = pd.read_csv(clean_csv)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
    df["DATE"] = df["DATE_TIME"].dt.date
    df["HOUR"] = df["DATE_TIME"].dt.hour
    
    plant_names = {4135001: "Plant 1", 4136001: "Plant 2"}
    df["PLANT_NAME"] = df["PLANT_ID"].map(plant_names)
    
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # -------------------------------------------------------------
    # 1. DC_POWER_CORRECTED vs IRRADIATION
    # -------------------------------------------------------------
    print("Generating 1: dc_vs_irradiation.png ...")
    fig, ax = plt.subplots(figsize=(10, 6))
    for plant_id, color, label in [(4135001, "#1f77b4", "Plant 1"), (4136001, "#ff7f0e", "Plant 2")]:
        sub = df[df["PLANT_ID"] == plant_id]
        ax.scatter(sub["IRRADIATION"], sub["DC_POWER_CORRECTED"], alpha=0.15, s=10, color=color, label=label)
    ax.set_title("Instantaneous DC Power vs Solar Irradiation by Plant", fontsize=13, fontweight="bold")
    ax.set_xlabel("Irradiation (kW/m²)", fontsize=11)
    ax.set_ylabel("DC Power Corrected (kW)", fontsize=11)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "dc_vs_irradiation.png", dpi=200)
    plt.close(fig)
    
    # -------------------------------------------------------------
    # 2. DC Power vs Module Temperature and Ambient Temperature
    # -------------------------------------------------------------
    print("Generating 2: dc_vs_temperature.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1.scatter(df["MODULE_TEMPERATURE"], df["DC_POWER_CORRECTED"], c=df["IRRADIATION"], cmap="viridis", alpha=0.2, s=8)
    ax1.set_title("DC Power vs Module Temperature\n(Colored by Irradiation)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Module Temperature (°C)", fontsize=11)
    ax1.set_ylabel("DC Power Corrected (kW)", fontsize=11)
    
    im2 = ax2.scatter(df["AMBIENT_TEMPERATURE"], df["DC_POWER_CORRECTED"], c=df["IRRADIATION"], cmap="plasma", alpha=0.2, s=8)
    ax2.set_title("DC Power vs Ambient Temperature\n(Colored by Irradiation)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Ambient Temperature (°C)", fontsize=11)
    ax2.set_ylabel("DC Power Corrected (kW)", fontsize=11)
    
    cbar = fig.colorbar(im2, ax=[ax1, ax2], orientation="horizontal", fraction=0.05, pad=0.15)
    cbar.set_label("Solar Irradiation (kW/m²)")
    fig.savefig(fig_dir / "dc_vs_temperature.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    
    # -------------------------------------------------------------
    # 3. Average DC power by hour of day & daily total generation
    # -------------------------------------------------------------
    print("Generating 3: diurnal_daily_profile.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Hourly profile
    hourly_avg = df.groupby(["HOUR", "PLANT_NAME"])["DC_POWER_CORRECTED"].mean().unstack()
    hourly_avg.plot(ax=ax1, marker="o", linewidth=2.5, color=["#1f77b4", "#ff7f0e"])
    ax1.set_title("Diurnal Generation Curve (Average Hourly DC Power)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Hour of Day (24h format)", fontsize=11)
    ax1.set_ylabel("Average DC Power Corrected (kW)", fontsize=11)
    ax1.set_xticks(range(5, 20))
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    # Daily total yield (MWh approximation = sum(DC_POWER * 0.25h) / 1000)
    daily_energy = df.groupby(["DATE", "PLANT_NAME"])["DC_POWER_CORRECTED"].apply(lambda s: (s * 0.25).sum() / 1000.0).unstack()
    daily_energy.plot(kind="bar", ax=ax2, color=["#1f77b4", "#ff7f0e"], width=0.8)
    ax2.set_title("Daily Total Generation (MWh) per Plant", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Date", fontsize=11)
    ax2.set_ylabel("Daily Total Generation (MWh)", fontsize=11)
    ax2.set_xticklabels([d.strftime('%m-%d') for d in daily_energy.index], rotation=45, ha="right", fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    fig.tight_layout()
    fig.savefig(fig_dir / "diurnal_daily_profile.png", dpi=200)
    plt.close(fig)
    
    # -------------------------------------------------------------
    # 4. Inverter Performance Comparison (Box plots)
    # -------------------------------------------------------------
    print("Generating 4: inverter_performance_comparison.png ...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
    
    p1_df = df[df["PLANT_ID"] == 4135001]
    p2_df = df[df["PLANT_ID"] == 4136001]
    
    # Order inverters by median DC power
    p1_order = p1_df.groupby("SOURCE_KEY")["DC_POWER_CORRECTED"].median().sort_values(ascending=False).index
    p2_order = p2_df.groupby("SOURCE_KEY")["DC_POWER_CORRECTED"].median().sort_values(ascending=False).index
    
    p1_data = [p1_df[p1_df["SOURCE_KEY"] == inv]["DC_POWER_CORRECTED"].values for inv in p1_order]
    p2_data = [p2_df[p2_df["SOURCE_KEY"] == inv]["DC_POWER_CORRECTED"].values for inv in p2_order]
    
    ax1.boxplot(p1_data, labels=p1_order, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#aec7e8", color="#1f77b4"))
    ax1.set_title("Plant 1: DC Power Distribution across 22 Inverters (Ordered by Median)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("DC Power Corrected (kW)", fontsize=10)
    ax1.tick_params(axis="x", rotation=45, labelsize=9)
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    ax2.boxplot(p2_data, labels=p2_order, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#ffbb78", color="#ff7f0e"))
    ax2.set_title("Plant 2: DC Power Distribution across 22 Inverters (Ordered by Median)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("DC Power Corrected (kW)", fontsize=10)
    ax2.tick_params(axis="x", rotation=45, labelsize=9)
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    fig.tight_layout()
    fig.savefig(fig_dir / "inverter_performance_comparison.png", dpi=200)
    plt.close(fig)
    
    # -------------------------------------------------------------
    # 5. Correlation Heatmap
    # -------------------------------------------------------------
    print("Generating 5: correlation_heatmap.png ...")
    fig, ax = plt.subplots(figsize=(9, 8))
    numeric_cols = [
        "DC_POWER_CORRECTED", "AC_POWER", "IRRADIATION", 
        "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "DAILY_YIELD"
    ]
    corr = df[numeric_cols].corr()
    
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=35, ha="right", fontsize=10)
    ax.set_yticklabels(numeric_cols, fontsize=10)
    
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="white" if abs(corr.iloc[i, j]) > 0.5 else "black", fontweight="bold")
            
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Pearson Correlation Heatmap (Merged Daytime Telemetry)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "correlation_heatmap.png", dpi=200)
    plt.close(fig)
    
    # -------------------------------------------------------------
    # 6. Missing Data and Gap Visualization
    # -------------------------------------------------------------
    print("Generating 6: missing_data_gap_analysis.png ...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Reading counts per inverter
    inv_counts_p1 = p1_df["SOURCE_KEY"].value_counts().sort_values()
    inv_counts_p2 = p2_df["SOURCE_KEY"].value_counts().sort_values()
    
    ax1.barh(inv_counts_p1.index, inv_counts_p1.values, color="#1f77b4", height=0.6)
    ax1.set_title("Plant 1: Total Recorded Timestamps per Inverter", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Record Count (Expected: ~1,688)", fontsize=10)
    ax1.tick_params(axis="y", labelsize=8)
    ax1.set_xlim(1600, 1700)
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    ax2.barh(inv_counts_p2.index, inv_counts_p2.values, color="#ff7f0e", height=0.6)
    ax2.set_title("Plant 2: Total Recorded Timestamps per Inverter", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Record Count (Expected: ~1,722)", fontsize=10)
    ax2.tick_params(axis="y", labelsize=8)
    ax2.set_xlim(1150, 1750)
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    fig.tight_layout()
    fig.savefig(fig_dir / "missing_data_gap_analysis.png", dpi=200)
    plt.close(fig)
    
    print("All 6 EDA figures successfully generated.")

if __name__ == "__main__":
    generate_eda_figures()
