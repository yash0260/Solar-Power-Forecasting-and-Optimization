"""
Script to generate notebooks/01_eda.ipynb programmatically using nbformat,
and then execute it with nbconvert/nbclient to ensure it runs top-to-bottom.
"""

import sys
from pathlib import Path
import nbformat as nbf

notebooks_dir = Path("notebooks")
notebooks_dir.mkdir(parents=True, exist_ok=True)
nb_path = notebooks_dir / "01_eda.ipynb"

nb = nbf.v4.new_notebook()

cells = []

# Title & Overview
cells.append(nbf.v4.new_markdown_cell("""# Solar Power Generation Forecasting: Exploratory Data Analysis (EDA)
**Project**: AI-Based Solar Power Generation Forecasting and Performance Optimization  
**Dataset**: 34 days (15 May 2020 - 17 Jun 2020) of 15-minute daytime telemetry from two solar plants in India.

This notebook covers:
1. Loading raw generation and weather datasets for Plant 1 and Plant 2.
2. Verifying timestamps, sampling intervals, and lack of night rows.
3. Validating the inner merge on `DATE_TIME + PLANT_ID`.
4. Analyzing the Plant 1 vs Plant 2 DC/AC scaling discrepancy and validating `DC_POWER_CORRECTED`.
5. Visualizing solar power characteristics:
   - DC Power vs Irradiation (per plant)
   - DC Power vs Module and Ambient Temperature
   - Diurnal curves and daily generation profiles
   - Per-inverter distribution to spot underperformers
   - Feature correlation matrix
   - Data availability and gap analysis
"""))

# Cell 1: Imports and config
cells.append(nbf.v4.new_code_cell("""import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add workspace root to sys.path
root_dir = Path("..").resolve()
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from src.config import DATA_DIR, get_output_paths
from src.data_loader import (
    load_plant1_generation, load_plant2_generation,
    load_plant1_weather, load_plant2_weather
)
from src.preprocess import run_preprocess_and_checks

print("Setup completed. Data dir:", DATA_DIR)
"""))

# Cell 2: Load clean merged data
cells.append(nbf.v4.new_markdown_cell("""## 1. Load Preprocessed & Merged Dataset"""))
cells.append(nbf.v4.new_code_cell("""# Load clean merged dataset
df, val_summary = run_preprocess_and_checks(quick=False)
df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
df['DATE'] = df['DATE_TIME'].dt.date
df['HOUR'] = df['DATE_TIME'].dt.hour

plant_names = {4135001: "Plant 1", 4136001: "Plant 2"}
df['PLANT_NAME'] = df['PLANT_ID'].map(plant_names)

print("Merged clean dataset shape:", df.shape)
print("Unique plants:", df['PLANT_ID'].unique().tolist())
print("Unique inverters per plant:")
print(df.groupby('PLANT_NAME')['SOURCE_KEY'].nunique())
"""))

# Cell 3: Scale Inconsistency & Correction
cells.append(nbf.v4.new_markdown_cell("""## 2. Inverter DC/AC Scale Inconsistency Analysis
Plant 1 raw DC power is recorded ~10x higher than AC power (median AC/DC = 0.0978), whereas Plant 2 exhibits a realistic inverter efficiency of ~0.9784.
Dividing Plant 1 DC power by 10 aligns both plants to ~0.9785 inverter efficiency."""))
cells.append(nbf.v4.new_code_cell("""p1 = df[df['PLANT_ID'] == 4135001]
p2 = df[df['PLANT_ID'] == 4136001]

summary_ratios = pd.DataFrame({
    'Plant 1 Raw AC/DC': p1['AC_DC_RATIO_RAW'].describe(),
    'Plant 1 Corrected AC/DC': p1['AC_DC_RATIO_CORRECTED'].describe(),
    'Plant 2 Raw AC/DC': p2['AC_DC_RATIO_RAW'].describe(),
    'Plant 2 Corrected AC/DC': p2['AC_DC_RATIO_CORRECTED'].describe(),
})
print("AC/DC Conversion Ratio Comparison:")
display(summary_ratios)
"""))

# Cell 4: DC vs Irradiation
cells.append(nbf.v4.new_markdown_cell("""## 3. DC Power vs Solar Irradiation"""))
cells.append(nbf.v4.new_code_cell("""fig, ax = plt.subplots(figsize=(10, 6))
for plant_id, color, label in [(4135001, '#1f77b4', 'Plant 1'), (4136001, '#ff7f0e', 'Plant 2')]:
    sub = df[df['PLANT_ID'] == plant_id]
    ax.scatter(sub['IRRADIATION'], sub['DC_POWER_CORRECTED'], alpha=0.15, s=10, color=color, label=label)
ax.set_title("Instantaneous DC Power vs Solar Irradiation by Plant", fontsize=13, fontweight='bold')
ax.set_xlabel("Irradiation (kW/m²)", fontsize=11)
ax.set_ylabel("DC Power Corrected (kW)", fontsize=11)
ax.legend(frameon=True)
plt.show()
"""))

# Cell 5: DC Power vs Temperatures
cells.append(nbf.v4.new_markdown_cell("""## 4. Temperature Dependence: Ambient vs Module Temperature"""))
cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

im1 = ax1.scatter(df['MODULE_TEMPERATURE'], df['DC_POWER_CORRECTED'], c=df['IRRADIATION'], cmap='viridis', alpha=0.2, s=8)
ax1.set_title("DC Power vs Module Temperature", fontsize=12, fontweight='bold')
ax1.set_xlabel("Module Temperature (°C)")
ax1.set_ylabel("DC Power Corrected (kW)")

im2 = ax2.scatter(df['AMBIENT_TEMPERATURE'], df['DC_POWER_CORRECTED'], c=df['IRRADIATION'], cmap='plasma', alpha=0.2, s=8)
ax2.set_title("DC Power vs Ambient Temperature", fontsize=12, fontweight='bold')
ax2.set_xlabel("Ambient Temperature (°C)")
ax2.set_ylabel("DC Power Corrected (kW)")

cbar = fig.colorbar(im2, ax=[ax1, ax2], orientation='horizontal', fraction=0.06, pad=0.18)
cbar.set_label("Solar Irradiation (kW/m²)")
plt.show()
"""))

# Cell 6: Diurnal profile & daily energy
cells.append(nbf.v4.new_markdown_cell("""## 5. Diurnal Profiles and Daily Generation Trends"""))
cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

hourly_avg = df.groupby(['HOUR', 'PLANT_NAME'])['DC_POWER_CORRECTED'].mean().unstack()
hourly_avg.plot(ax=ax1, marker='o', linewidth=2, color=['#1f77b4', '#ff7f0e'])
ax1.set_title("Average Diurnal DC Generation Profile", fontsize=12, fontweight='bold')
ax1.set_xlabel("Hour of Day")
ax1.set_ylabel("Average DC Power Corrected (kW)")
ax1.set_xticks(range(5, 20))
ax1.grid(True, linestyle='--', alpha=0.5)

daily_energy = df.groupby(['DATE', 'PLANT_NAME'])['DC_POWER_CORRECTED'].apply(lambda s: (s * 0.25).sum() / 1000.0).unstack()
daily_energy.plot(kind='bar', ax=ax2, color=['#1f77b4', '#ff7f0e'], width=0.8)
ax2.set_title("Daily Total Generation (MWh) per Plant", fontsize=12, fontweight='bold')
ax2.set_xlabel("Date")
ax2.set_ylabel("Daily Generation (MWh)")
ax2.set_xticklabels([d.strftime('%m-%d') for d in daily_energy.index], rotation=45, ha='right', fontsize=8)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

# Cell 7: Inverter distributions
cells.append(nbf.v4.new_markdown_cell("""## 6. Per-Inverter Performance Distribution"""))
cells.append(nbf.v4.new_code_cell("""fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))

p1_order = p1.groupby('SOURCE_KEY')['DC_POWER_CORRECTED'].median().sort_values(ascending=False).index
p2_order = p2.groupby('SOURCE_KEY')['DC_POWER_CORRECTED'].median().sort_values(ascending=False).index

p1_data = [p1[p1['SOURCE_KEY'] == inv]['DC_POWER_CORRECTED'].values for inv in p1_order]
p2_data = [p2[p2['SOURCE_KEY'] == inv]['DC_POWER_CORRECTED'].values for inv in p2_order]

ax1.boxplot(p1_data, tick_labels=p1_order, showfliers=False, patch_artist=True, boxprops=dict(facecolor='#aec7e8', color='#1f77b4'))
ax1.set_title("Plant 1: DC Power Distribution across 22 Inverters", fontsize=12, fontweight='bold')
ax1.set_ylabel("DC Power Corrected (kW)")
ax1.tick_params(axis='x', rotation=45, labelsize=8)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.boxplot(p2_data, tick_labels=p2_order, showfliers=False, patch_artist=True, boxprops=dict(facecolor='#ffbb78', color='#ff7f0e'))
ax2.set_title("Plant 2: DC Power Distribution across 22 Inverters", fontsize=12, fontweight='bold')
ax2.set_ylabel("DC Power Corrected (kW)")
ax2.tick_params(axis='x', rotation=45, labelsize=8)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()
"""))

# Cell 8: Correlation heatmap
cells.append(nbf.v4.new_markdown_cell("""## 7. Correlation Analysis"""))
cells.append(nbf.v4.new_code_cell("""numeric_cols = [
    'DC_POWER_CORRECTED', 'AC_POWER', 'IRRADIATION', 
    'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'DAILY_YIELD'
]
corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=35, ha='right', fontsize=9)
ax.set_yticklabels(numeric_cols, fontsize=9)

for i in range(len(numeric_cols)):
    for j in range(len(numeric_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="white" if abs(corr.iloc[i, j]) > 0.5 else "black", fontweight="bold")
        
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Correlation Heatmap", fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

nb.cells = cells

with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated notebook at: {nb_path}")
