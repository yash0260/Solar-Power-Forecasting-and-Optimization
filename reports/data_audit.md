# Data Audit and Exploratory Data Analysis Report

**Project**: AI-Based Solar Power Generation Forecasting and Performance Optimization  
**Author**: Automated ML Pipeline (Antigravity Assistant)  
**Date**: October 17, 2026  
**Scope**: Sub-parts 1A through 1D (Data audit, cleaning, merging, DC scale correction, and EDA)

---

## 1. Executive Summary

This report documents the rigorous data audit, physical validation, merging methodology, and exploratory findings for two grid-connected photovoltaic solar plants in India. Telemetry spans a contiguous 34-day observation window from **15 May 2020 06:00 to 17 June 2020 18:45** at approximately 15-minute sampling resolution.

The audit verified that the dataset is strictly daytime-only (no nocturnal rows, no zero generation rows), confirmed a high merge match rate of **99.974%**, resolved an empirical 10x DC power scaling inconsistency in Plant 1, and benchmarked inverter operational distributions across both plants.

---

## 2. Dataset Structure and Loading Audit

Four raw source files in `data/raw/` were ingested using plant-specific timestamp schemas:
- **Plant 1 Generation (`Plant1_filtered.csv`)**: 36,827 rows, 7 columns. Datetime format: `%d-%m-%Y %H:%M`.
- **Plant 2 Generation (`Plant2_filtered.csv`)**: 32,036 rows, 7 columns. Datetime format: `%Y-%m-%d %H:%M:%S`.
- **Plant 1 Weather (`Plant1_Weather_filtered.xlsx`)**: 1,757 rows, 6 columns. Sheet: `Sheet1`.
- **Plant 2 Weather (`Plant2_Weather_filtered.xlsx`)**: 1,862 rows, 6 columns. Sheet: `Sheet1`.

| Metric / Attribute | Plant 1 Generation | Plant 2 Generation | Plant 1 Weather | Plant 2 Weather |
| :--- | :--- | :--- | :--- | :--- |
| **Plant ID** | `4135001` | `4136001` | `4135001` | `4136001` |
| **Raw Row Count** | 36,827 | 32,036 | 1,757 | 1,862 |
| **Unique Inverters** | 22 inverters | 22 inverters | 1 plant sensor | 1 plant sensor |
| **Unique Timestamps** | 1,688 | 1,722 | 1,757 | 1,862 |
| **Missing Values (Nulls)** | 0 | 0 | 0 | 0 |
| **Exact Row Duplicates** | 0 | 0 | 0 | 0 |
| **Duplicate (DATE_TIME, SOURCE_KEY)** | 0 | 0 | 0 | 0 |
| **15-Min Step Regularity** | 97.80% | 95.98% | 100% | 100% |

---

## 3. Merging Protocol and Loss Accounting

Weather telemetry represents global plant-level conditions captured by a central pyranometer and thermocouple station. Consequently, `SOURCE_KEY` in the weather data was excluded, and an exact inner merge was performed on `DATE_TIME + PLANT_ID`.

- **Plant 1 Match Count**: 36,823 rows matched (**99.9891%**). Exactly 4 rows were lost on `2020-06-03 14:00:00` because the weather station experienced a momentary logging dropout.
- **Plant 2 Match Count**: 32,022 rows matched (**99.9563%**). Exactly 14 rows were lost on `2020-05-16 18:00:00` for identical reasons.
- **Total Merged Dataset**: **68,845 clean observations** saved to `data/processed/clean_merged.csv`.
- **Handling of Unmatched Rows**: Dropped via inner join. Weather variables (specifically `IRRADIATION` and `MODULE_TEMPERATURE`) are vital primary predictors; imputing weather for lost timestamps without ground truth would introduce artificial bias.

---

## 4. Physical Validity and Anomaly Checks

A suite of electrical and physical domain checks was conducted (recorded in `reports/validity_summary.csv`):

1. **Daytime Confinement**:
   - Plant 1: Hours span strictly `06:00` to `18:30`.
   - Plant 2: Hours span strictly `05:45` to `18:45`.
   - Confirmed: There are **zero nighttime rows**. All records represent daylight operational hours.
2. **Zero DC Power**:
   - DC power is strictly positive in every row (`min = 8.75 kW` in Plant 1; `min = 0.2857 kW` in Plant 2). There are **no zero-generation records**.
   - *Implication*: Goodness-of-fit metrics (such as $R^2$) computed on this daytime-only subset will evaluate model performance strictly during active generation and will not be artificially inflated by trivial nocturnal zeros.
3. **Negative Power / Weather**:
   - Exactly 0 negative values across `DC_POWER`, `AC_POWER`, `IRRADIATION`, `AMBIENT_TEMPERATURE`, and `MODULE_TEMPERATURE`.
4. **Zero Solar Radiation vs High Generation**:
   - Zero occurrences of `IRRADIATION == 0` while `DC_POWER > 100 kW`.
5. **AC Power > DC Power Discrepancy**:
   - In Plant 1: 0 occurrences.
   - In Plant 2: Exactly 18 rows on `2020-06-14 08:30:00` recorded AC power marginally greater than DC power (mean difference $+2.60\text{ kW}$, $<0.4\%$ discrepancy). These were retained as acceptable physical sensor calibration tolerances.
6. **Flat-lined Telemetry**:
   - Only 1 isolated repeat reading observed per plant, confirming telemetry does not suffer from frozen sensors.

---

## 5. DC Scale Correction Analysis and Justification

### Empirical Scale Discrepancy
An analysis of the AC-to-DC power ratio ($P_{AC} / P_{DC}$) revealed a marked scale divergence between plants:
- **Plant 1 Raw AC/DC Ratio**: Mean = $0.0977$, Median = **$0.0978$**, with negligible standard deviation ($<0.0005$) across hours and all 22 inverters.
- **Plant 2 Raw AC/DC Ratio**: Mean = $0.9768$, Median = **$0.9784$**.

In modern central solar inverters, typical full-load conversion efficiency ranges between **$97\%$ and $98.5\%$**. Plant 2's median ratio of $97.84\%$ conforms directly to physical inverter operating parameters. Plant 1's median ratio of $0.0978$ reflects an exact $10\times$ decimal multiplier difference (e.g. DC power logged in Watts instead of tenths of kilowatts, or an uncalibrated current transducer multiplying factor).

```
Plant 1 Raw:        DC ≈ 10 × AC   ==>  AC / DC ≈ 0.098
Plant 2 Raw:        DC ≈ 1.02 × AC ==>  AC / DC ≈ 0.978
Plant 1 Corrected:  DC_corr = DC / 10 ==> AC / DC_corr ≈ 0.9785
```

### Engineering Action & Explicit Assumption
1. Original `DC_POWER` is retained unaltered in the dataset.
2. A new standardized target column `DC_POWER_CORRECTED` is engineered:
   - For Plant 1 (`PLANT_ID == 4135001`): $\text{DC\_POWER\_CORRECTED} = \text{DC\_POWER} / 10.0$
   - For Plant 2 (`PLANT_ID == 4136001`): $\text{DC\_POWER\_CORRECTED} = \text{DC\_POWER}$
3. After correction, Plant 1's median AC/DC ratio is **$0.9785$**, aligning with Plant 2's **$0.9784$**.
4. **Mandatory Reporting Statement**: *This correction is an engineering assumption based on observed inverter electrical relationships ($P_{AC}/P_{DC}$), not an externally verified factory configuration. To ensure this assumption does not mask plant-specific anomalies, separate per-plant models will be trained alongside joint models in Phase 2.*

The visual verification of this transformation is illustrated below:

![DC vs AC Power Before and After Correction](figures/dc_ac_correction.png)

---

## 6. Exploratory Data Analysis (EDA) Insights

All analytical plots were generated and saved to `reports/figures/`:

### A. DC Power vs Solar Irradiation
- Strong linear-to-saturating dependency with `IRRADIATION` ($r = 0.964$).
- Peak generation occurs at irradiance values between $0.8\text{ kW/m}^2$ and $1.2\text{ kW/m}^2$.

![DC Power vs Irradiation](figures/dc_vs_irradiation.png)

### B. Temperature Dynamics
- `MODULE_TEMPERATURE` exhibits a high positive correlation ($r = 0.891$) with DC power because panel heating is driven by absorbed irradiance.
- `AMBIENT_TEMPERATURE` displays moderate correlation ($r = 0.469$), peaking in mid-afternoon (~14:00 to 15:00) with a lag relative to solar noon.

![DC Power vs Temperatures](figures/dc_vs_temperature.png)

### C. Diurnal Generation and Daily Energy Totals
- The diurnal curve follows a smooth bell shape peaking at hour 12:00–13:00.
- Daily energy yield reveals substantial day-to-day weather variability (e.g., cloudy overcast days around late May / early June show pronounced drops in MWh generation).

![Diurnal and Daily Profile](figures/diurnal_daily_profile.png)

### D. Inverter Underperformance Analysis
Boxplot distributions over the 34-day period reveal notable performance spreads:
- **Plant 1**: Relatively tight clustering across inverters. Lowest median inverters: `bvBOhCH3iADSZry` (544.7 kW) and `1BY6WEcLGh8j5v7` (550.8 kW), compared to top producer `adLQvlD726eNBSB` (618.9 kW) — a ~12% operational spread.
- **Plant 2**: Significantly wider inverter variance. Inverters `Quc1TzYxW2pYoWX` (358.9 kW) and `Et9kgGMDl729KT4` (388.4 kW) show severe curtailment/underperformance relative to top inverters like `Mx2yZCDsyf6DPfv` (532.4 kW) — a ~32% deficit. This indicates string-level shading, soiling, or subsystem inverter degradation to be targeted in Phase 3.

![Inverter Performance Comparison](figures/inverter_performance_comparison.png)

### E. Feature Correlations
The Pearson correlation matrix confirms:
- `IRRADIATION` is the dominant driver of `DC_POWER_CORRECTED` ($r = 0.964$).
- `MODULE_TEMPERATURE` ($r = 0.891$) serves as an excellent proxy for absorbed solar energy.
- Predictive models in Phase 2 should leverage both solar irradiance and thermal telemetry alongside temporal calendar features.

![Correlation Heatmap](figures/correlation_heatmap.png)

### F. Telemetry Gap Analysis
- Plant 1 maintains consistent recording cadence across all 22 inverters (~1,674 records/inverter).
- Plant 2 displays some inverter sampling dropouts (ranging from 1,208 to 1,588 records/inverter), reflecting intermittent datalogger disconnects that our chronological validation pipeline will handle gracefully.

![Missing Data and Gap Analysis](figures/missing_data_gap_analysis.png)

---

## 7. Conclusions & Readiness for Phase 2

1. **Data Integrity Confirmed**: No missing values, zero duplicates, daytime-only telemetry, clean 99.97% merge.
2. **Target Variable Established**: `DC_POWER_CORRECTED` successfully unifies Plant 1 and Plant 2 generation onto an identical physical scale (~97.8% conversion ratio).
3. **Reproducibility**: All preprocessing routines are encapsulated in `src/preprocess.py`, configuration is managed via `src/config.py`, the EDA notebook `notebooks/01_eda.ipynb` runs cleanly end-to-end, and all figures reside in `reports/figures/`.
4. **Phase 2 Gate Passed**: The cleaned dataset `data/processed/clean_merged.csv` is fully prepared for feature engineering and chronological train/validation/test splitting in Sub-part 2A.
