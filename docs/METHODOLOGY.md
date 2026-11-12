# Technical Methodology & Engineering Design Decisions

## 1. Project Scope & Architecture
This project investigates **AI-Based Solar Power Generation Forecasting, Anomaly Detection, and Performance Optimization** across two grid-connected utility-scale photovoltaic (PV) power plants located in India. The plant telemetry comprises continuous 15-minute intervals spanning 34 days (15 May 2020 – 17 June 2020), monitoring 44 central inverters (22 per plant) along with collocated solar radiation and ambient/module thermal sensors.

The engineering architecture is divided into four major subsystems:
1. **Data Ingestion & Physical Validation Pipeline**: Merging plant generation streams with weather station telemetry, verifying physical laws, sensor calibration, and scale reconciliation.
2. **Feature Engineering & Diurnal Encodings**: Cyclical mathematical transformations of temporal features and physical interaction indicators.
3. **Machine Learning Predictive Engine**: Multi-model benchmarking (Linear Baseline, Random Forest Regressor, and Tuned XGBoost) trained with chronological time-series cross-validation.
4. **Underperformance Anomaly Detection & Inverter Health Monitoring**: Persistence-gated shortfall detection, energy loss quantification, and fleet-wide Performance Ratio (PR) ranking.

---

## 2. Inverter Physical Calibration & DC Scale Correction
During exploratory data analysis and sensor telemetry validation:
- **Observed Discrepancy**: In Plant 1, the median ratio between alternating current output ($AC\_POWER$) and direct current input ($DC\_POWER$) was measured at approximately $0.0978$ across all 22 inverters. In Plant 2, the median $AC/DC$ ratio was measured at $0.9784$.
- **Physical Rationale**: Modern central grid-tied solar inverters operate at conversion efficiencies of $97.0\% - 98.5\%$. An $AC/DC$ ratio of $\approx 9.8\%$ is physically unviable for operational utility systems and points to a $10\times$ instrumentation scaling discrepancy in Plant 1's DC current sensor telemetry.
- **Correction Applied**:
  $$\text{DC\_POWER\_CORRECTED} = \begin{cases} \frac{\text{DC\_POWER}}{10}, & \text{for Plant 1} \\ \text{DC\_POWER}, & \text{for Plant 2} \end{cases}$$
- **Verification**: Following this adjustment, Plant 1's median $AC/DC$ conversion ratio shifted to $0.9785$, perfectly aligning with Plant 2 ($0.9784$), confirming consistent physical properties across both facilities.

---

## 3. Strict Absence of Data Leakage & Chronological Partitioning
To guarantee genuine forecasting generalization and prevent predictive leakage:
- **Excluded Features**: Variables that cannot be observed prior to power generation or directly encode the target—such as $AC\_POWER$, $DAILY\_YIELD$, and $TOTAL\_YIELD$—are strictly excluded from the feature matrix.
- **Chronological Splitting**: A random split across time-series data leaks future diurnal weather trends into past training instances. The dataset is therefore chronologically partitioned:
  - **Training Partition (70%)**: 24 consecutive days (2020-05-15 to 2020-06-07, 47,463 records)
  - **Validation Partition (15%)**: 5 consecutive days (2020-06-08 to 2020-06-12, 10,674 records)
  - **Testing Partition (15%)**: 5 consecutive days (2020-06-13 to 2020-06-17, 10,708 records)
- **Categorical Feature Encoding**: `OrdinalEncoder` is fitted strictly on the training partition with unseen categories mapped to default indices to prevent data snooping.

---

## 4. Feature Engineering
The model employs 12 physically-grounded predictive features:
1. **$IRRADIATION$**: Solar irradiance incident on panel surface ($\text{kW/m}^2$).
2. **$AMBIENT\_TEMPERATURE$**: Surrounding dry-bulb air temperature ($^\circ\text{C}$).
3. **$MODULE\_TEMPERATURE$**: Photovoltaic cell surface temperature ($^\circ\text{C}$).
4. **$TEMP\_DIFF$**: Differential thermal expansion ($\text{Module Temperature} - \text{Ambient Temperature}$).
5. **$IRR\_X\_MOD\_TEMP$**: Solar flux and cell temperature interaction product.
6. **$hour$** & **$minute$**: Instantaneous diurnal clock metrics.
7. **$day\_of\_year$**: Annual seasonal progression index.
8. **$hour\_sin$** & **$hour\_cos$**: Continuous sinusoidal diurnal cyclical embeddings:
   $$\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$
9. **$PLANT\_ID\_CODE$** & **$SOURCE\_KEY\_CODE$**: Encoded inverter and facility identifiers.

---

## 5. Machine Learning Benchmarks & Model Evaluation
Three architectures were evaluated on the held-out test split:

| Model Architecture | Test RMSE (kW) | Test MAE (kW) | Test $R^2$ Score | Selection Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Linear Regression (Baseline)** | **98.89** | 49.16 | **0.9176** | Selected Best Model: Superior out-of-sample generalization |
| **Random Forest Regressor** | 103.56 | **46.26** | 0.9097 | Lowest absolute deviation; slight overfitting on high irradiance |
| **XGBoost Regressor (Tuned)** | 106.87 | 49.33 | 0.9038 | Best performance on Plant 2 localized variance |

### Weather Telemetry Ablation Study
To verify that models rely on true meteorological factors rather than memorizing daily curves:
- Removing weather telemetry ($IRRADIATION$, $AMBIENT\_TEMPERATURE$, $MODULE\_TEMPERATURE$) caused test RMSE to surge from **97.72 kW to 242.61 kW**, while $R^2$ collapsed from **0.9226 to 0.5044**.
- This ablation confirms that weather sensors explain $>37\%$ of unexplained variance over temporal proxy models.

---

## 6. Underperformance Detection & Anomaly Gating
The health monitoring pipeline detects inverter degradation while avoiding false alarms triggered by transient cloud passage or dawn/dusk twilight noise.

### A. Twilight Filtering
Data points with $IRRADIATION < 0.05\text{ kW/m}^2$ are excluded from underperformance evaluation to eliminate division-by-zero artifacts during sunrise and sunset.

### B. Expected Power & Shortfall Gap
Using the trained estimator $f(\mathbf{x})$, expected generation $P_{\text{expected}}$ is estimated under current environmental conditions.
$$\Delta P = \max(0, P_{\text{expected}} - P_{\text{actual}})$$
$$\text{Shortfall \%} = \frac{\Delta P}{P_{\text{expected}}} \times 100$$

### C. Plant-Specific Gating Thresholds
Because Plant 2 displays higher variance, thresholds are scaled based on validation residual distributions:
- **Plant 1 Shortfall Threshold**: $100.0\text{ kW}$
- **Plant 2 Shortfall Threshold**: $220.0\text{ kW}$
- **Shortfall Ratio Gate**: $\ge 25\%$
- **Persistence Gating**: $\ge 3$ consecutive intervals ($45\text{ minutes}$)

### D. Inverter Ranking & Deficit Accounting
The cumulative energy loss is computed via discrete time integration:
$$E_{\text{loss}} = \sum_{t \in \text{underperformance}} \Delta P_t \times \Delta t, \quad (\Delta t = 0.25\text{ hours})$$
$$\text{Performance Ratio (PR)} = \frac{\sum P_{\text{actual}}}{\sum P_{\text{expected}}}$$
Over the full dataset, **21 discrete underperformance episodes** were detected (generating $11.2\text{ MWh}$ of acute loss). Inverter ranking identified chronic underperformers in Plant 2:
1. `Quc1TzYxW2pYoWX`: Mean $\text{PR} = 0.8085$ ($32.8\text{ MWh}$ total deficit)
2. `Et9kgGMDl729KT4`: Mean $\text{PR} = 0.9088$ ($15.1\text{ MWh}$ total deficit)
