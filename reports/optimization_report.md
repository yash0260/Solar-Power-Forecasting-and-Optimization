# Solar Generation Performance Optimization and Underperformance Audit Report

**Project**: AI-Based Solar Power Generation Forecasting and Performance Optimization  
**Evaluation Scope**: Two utility-scale solar PV plants in India (34 days: May 15 – June 17, 2020)  
**Target Variable**: Instantaneous `DC_POWER_CORRECTED` (Plant 1 DC / 10, Plant 2 DC unaltered)  
**Best Predictive Model**: Linear Regression (`models/best_model.joblib`, Test RMSE = 98.89 kW, R² = 0.9176)  

---

## 1. Executive Summary & Objective

This module translates predictive telemetry forecasting into an actionable, automated **performance monitoring and underperformance detection framework**. By continuously comparing empirical instantaneous DC power against physics-guided model expectations ($P_{\text{loss}} = P_{\text{expected}} - P_{\text{actual}}$), operations and maintenance (O&M) teams can identify abnormal losses, rank inverter fleet health, and target maintenance without requiring costly physical inspections.

### Key Analytical Findings:
1. **Fleet Aggregate Generation**:
   - **Plant 1**: Produced **5,411,100 kWh** actual energy vs **5,372,003 kWh** model expected energy (Fleet mean PR = **1.007**). Identified cumulative inverter shortfall of **59,082 kWh** (1.09% of expected generation).
   - **Plant 2**: Produced **4,175,303 kWh** actual energy vs **4,158,714 kWh** model expected energy (Fleet mean PR = **1.002**). Identified cumulative inverter shortfall of **119,502 kWh** (2.87% of expected generation).
2. **Underperformance Event Detection**:
   - Identified **21 discrete persistent underperformance episodes** across the 34 monitoring days (accounting for **11,192 kWh** of acute loss).
   - **All 21 acute episodes occurred in Plant 2**, highlighting significantly higher operational volatility and localized equipment dropouts compared to the stable output of Plant 1.
3. **Chronic Underperforming Assets**:
   - Inverter **`Quc1TzYxW2pYoWX`** (Plant 2): Lowest overall PR (**0.8085**), logging **32,778 kWh** of energy loss across the 34-day monitoring window.
   - Inverter **`Et9kgGMDl729KT4`** (Plant 2): Second lowest PR (**0.9088**), logging **15,092 kWh** of energy loss.
   - Inverter **`bvBOhCH3iADSZry`** (Plant 1): Lowest PR in Plant 1 (**0.9292**), logging **16,989 kWh** of energy loss.

---

## 2. Detection Methodology and Parameter Justification

To avoid flood alarms and nuisance alerts, underperformance is gated by rigorous physical criteria:

$$P_{\text{loss}} = P_{\text{expected}} - P_{\text{actual}}$$
$$\text{Shortfall } \% = \left(\frac{P_{\text{loss}}}{P_{\text{expected}}}\right) \times 100\%$$

### Detection Rules:
1. **Plant-Specific Absolute Shortfall Threshold**:
   - **Plant 1**: $P_{\text{loss}} \ge 100.0\text{ kW}$ (~2.0x validation residual standard deviation, $\sigma_1 = 50.1\text{ kW}$).
   - **Plant 2**: $P_{\text{loss}} \ge 220.0\text{ kW}$ (~2.0x validation residual standard deviation, $\sigma_2 = 111.5\text{ kW}$).
   - *Rationale*: Plant 2 exhibits more than double the unexplained variance of Plant 1. Applying a single global threshold would severely over-flag Plant 2 or blind Plant 1 to actionable anomalies.
2. **Relative Magnitude Gating**: $\text{Shortfall } \% \ge 25.0\%$.
3. **Persistence Constraint**: The condition must persist for at least **3 consecutive 15-minute intervals** ($\ge 45\text{ minutes}$). Isolated 1- or 2-interval dips (e.g. passing clouds) are suppressed.
4. **Twilight Filtering**: Active only where $\text{IRRADIATION} \ge 0.05\text{ kW/m}^2$ ($50\text{ W/m}^2$) to prevent unstable division by near-zero at dawn and dusk.

---

## 3. Inverter Fleet Performance Rankings

Ranking of the bottom 10 inverters across both plants sorted by overall Performance Ratio (PR = Actual / Expected):

| Rank (PR) | Plant ID | Inverter (SOURCE_KEY) | Actual Energy (kWh) | Expected Energy (kWh) | Energy Loss (kWh) | Overall PR | Status Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Plant 2 | `Quc1TzYxW2pYoWX` | 138,387 | 171,166 | 32,778 | **0.8085** | Chronic Underperformer |
| **2** | Plant 2 | `Et9kgGMDl729KT4` | 150,317 | 165,409 | 15,092 | **0.9088** | Chronic Underperformer |
| **3** | Plant 1 | `bvBOhCH3iADSZry` | 223,137 | 240,127 | 16,989 | **0.9292** | Moderate Deficit |
| **4** | Plant 2 | `rrq4fwE8jgrTyWY` | 170,020 | 180,105 | 10,084 | **0.9440** | Moderate Deficit |
| **5** | Plant 2 | `LYwnQax7tkwH5Cb` | 183,923 | 194,188 | 10,265 | **0.9471** | Moderate Deficit |
| **6** | Plant 2 | `xoJJ8DcxJEcupym` | 197,351 | 204,917 | 7,566 | **0.9631** | Minor Deficit |
| **7** | Plant 1 | `1BY6WEcLGh8j5v7` | 226,593 | 239,521 | 12,928 | **0.9460** | Moderate Deficit |
| **8** | Plant 2 | `WcxssY2VbP4hApt` | 176,145 | 181,999 | 8,970 | **0.9678** | Intermittent Acute Drops |
| **9** | Plant 2 | `oZ35aAeoifZaQzV` | 180,707 | 186,050 | 6,343 | **0.9713** | Minor Deficit |
| **10** | Plant 2 | `q49J1IKaHRwDQnt` | 185,550 | 190,471 | 6,104 | **0.9742** | Minor Deficit |

Complete fleet rankings are archived in [reports/inverter_ranking.csv](file:///f:/solar_project/reports/inverter_ranking.csv).

---

## 4. Underperformance Event Log & Pattern Analysis

The detection algorithm isolated **21 discrete acute events** across Plant 2:
- **Major Recurring Unit**: Inverter `WcxssY2VbP4hApt` recorded **7 episodes** with durations reaching up to **225 minutes** (3.75 hours) and cumulative acute losses of **6,755 kWh**.
- **Chronic Low-Generating Units**: Inverter `Quc1TzYxW2pYoWX` logged **4 acute episodes** on top of its daily background deficit.
- **Test Set Validation**: During the 5-day held-out test window (June 13–17), 3 distinct episodes were triggered:
  - `Et9kgGMDl729KT4`: 2020-06-13 10:45 to 11:30 (45 min, avg shortfall 602.9 kW, 452.2 kWh loss).
  - `Qf4GUc1pJu5T6c6`: 2020-06-14 09:15 to 10:15 (60 min, avg shortfall 442.7 kW, 442.7 kWh loss).
  - `Quc1TzYxW2pYoWX`: 2020-06-14 13:45 to 14:30 (45 min, avg shortfall 494.2 kW, 370.7 kWh loss).

Complete episode records are archived in [reports/underperformance_events.csv](file:///f:/solar_project/reports/underperformance_events.csv).

---

## 5. Visual Diagnostics

### A. Telemetry Tracking for Worst Inverters
![Worst Inverters](figures/worst_inverters_actual_vs_expected.png)  
*Figure 1: Actual generation (blue) vs expected potential (red dashed) for bottom-ranked inverters (`Quc1TzYxW2pYoWX`, `Et9kgGMDl729KT4`, `bvBOhCH3iADSZry`), showing systematic generation shortfalls during midday peak hours.*

### B. Daily Energy Loss by Facility
![Daily Energy Loss](figures/daily_energy_loss_by_plant.png)  
*Figure 2: Daily aggregate energy loss (kWh) comparing Plant 1 (blue) and Plant 2 (orange). Demonstrates that Plant 2 routinely suffers 2x–4x higher daily shortfall.*

### C. Fleet Performance Ratio Heatmap
![PR Heatmap](figures/performance_ratio_heatmap.png)  
*Figure 3: Daily Performance Ratio across 44 inverters over 34 days. Clearly delineates chronic underperforming rows in Plant 2 from healthy fleet baselines.*

---

## 6. Honest Validation & Engineering Nuances

### A. Coincidence with Environmental and Data Factors
- **Solar Irradiance During Events**: The mean irradiance during flagged events is **$0.663\text{ kW/m}^2$** (ranging from 0.261 to $1.036\text{ kW/m}^2$), with 75% of events occurring above $0.517\text{ kW/m}^2$. This confirms that events are **not** false triggers from dusk/dawn twilight or low-light sensor drift, but represent significant losses during active sun hours.
- **Absence of Plant 1 Artifacts**: Zero false-positive events were triggered in Plant 1. This proves that the Plant 1 DC/10 correction scale does not artificially generate spurious underperformance spikes.
- **Alignment with Exploratory Data Audit (Part 1)**: Both top-flagged inverters (`Quc1TzYxW2pYoWX` and `Et9kgGMDl729KT4`) were independently noted in the Phase 1 EDA as displaying a ~32% generation deficit compared to peer units.

### B. False Positive Risks & Limitations
1. **Potential for Investigation, Not Confirmed Hardware Failure**:
   A flagged shortfall is an indicator for **engineering investigation**, not a conclusive hardware fault. Shortfalls can physically arise from:
   - Partial string shading from near-field obstructions or localized cloud cover unrecorded by the central weather sensor.
   - Soiling or dust accumulation on specific PV string arrays.
   - Thermal derating due to poor localized ventilation or inverter cabinet temperature limits.
   - Transducer or current-sensor miscalibration.
2. **Single Weather Station Representative Bias**:
   Each plant utilizes a single weather sensor for all 22 inverters. Spatial microclimates across large solar fields can create temporary irradiance differences between arrays.
3. **Absence of Closed-Loop Control**:
   This project is strictly an **AI-based solar generation forecasting and performance optimization** system. No direct physical actuator control (such as solar tracking or real-time MPPT inverter tuning) is implemented.

---

## 7. Operational Recommendations for Field Maintenance

1. **Immediate Inspection of Inverter `Quc1TzYxW2pYoWX` (Plant 2)**:
   Conduct string-level open-circuit voltage ($V_{oc}$) and short-circuit current ($I_{sc}$) checks to identify disconnected or damaged PV strings (cumulative loss > 32 MWh).
2. **Thermal and Tripping Audit on Inverter `WcxssY2VbP4hApt` (Plant 2)**:
   Investigate recurring multi-hour daytime dropouts (up to 3.75 hours) indicative of inverter cabinet overheating, DC contactor tripping, or grid voltage overshoots.
3. **Soiling Cleaning Cycle for Plant 1 Inverter `bvBOhCH3iADSZry`**:
   Perform localized panel cleaning to restore its 7% relative shortfall against Plant 1 peers.
