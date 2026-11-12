# ☀️ AI-Based Solar Power Generation Forecasting & Inverter Optimization

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-EB4034?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Download Complete Project PDF](https://img.shields.io/badge/Download-Complete%20Project%20PDF%20(12%20Pages)-red?logo=adobeacrobatreader&logoColor=white)](Solar_Power_Project_Complete_Guide.pdf)

> **Final Year B.Tech Capstone Project**  
> **Topic**: Machine Learning-Driven Solar Photovoltaic Generation Forecasting, Inverter Degradation Tracking, and Anomaly Detection with Interactive Web Analytics.

---

## 📌 Executive Summary

Solar photovoltaic (PV) generation is intrinsically volatile and subject to unobserved hardware degradation, sensor fouling, and localized equipment failures. This project delivers an end-to-end engineering solution combining:
1. **Physical Sensor Calibration**: Identifying and reconciling instrumentation scaling differences between generation plants to align with empirical central inverter efficiency (~97.8%).
2. **Machine Learning Predictive Engine**: Multi-model benchmarking (Linear Regression baseline, Random Forest Regressor, and hyperparameter-tuned XGBoost) using cyclical diurnal encodings and thermal-irradiance interactions.
3. **Underperformance Anomaly Detection**: A persistence-gated anomaly engine that separates transient cloud passages from acute hardware shortfalls ($>45$ min duration, $>25\%$ shortfall).
4. **Fleet-Wide Inverter Health Ranking**: Quantifying cumulative energy losses ($\text{kWh}$) and Performance Ratio ($\text{PR}$) across 44 central inverters.
5. **Interactive Streamlit Web Dashboard**: A modern, dark-themed operational dashboard featuring live solar generation simulation, interactive Plotly visualizations, KPI monitoring, and underperformance event tracking.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Raw Solar Telemetry\nPlant 1 & 2 Generation + Weather] --> B[Physical Cleaning & DC Calibration\nReconcile 10x Plant 1 Sensor Scale to 97.8% AC/DC]
    B --> C[Feature Engineering\nCyclic Sin/Cos Diurnal + Thermal Differences + Interactions]
    C --> D[Strict Chronological Split\n70% Train / 15% Val / 15% Test]
    D --> E[Multi-Model Training Engine\nLinear Regression | Random Forest | Tuned XGBoost]
    E --> F[Rigorous Validation & Weather Ablation\nVerify Physics, Exclude Leakage, Assess Loss]
    F --> G[Underperformance Detection Engine\nExpected Power Delta + 45-min Persistence Gate]
    G --> H[Fleet Inverter Ranking & Deficit Accounting\nPR Matrix + Cumulative Energy Loss]
    H --> I[Streamlit Multi-Page Web Dashboard\nKPI Overview | Simulator | Anomaly Monitor | EDA | Diagnostics]
```

---

## 📊 Key Results & Empirical Findings

### 1. Model Evaluation on Held-Out Test Set (5 Days, 10,708 Samples)

All models were evaluated on future chronological data strictly withheld during training:

| Model Architecture | Test RMSE (kW) | Test MAE (kW) | Test $R^2$ Score | Selection Status |
| :--- | :---: | :---: | :---: | :--- |
| **Linear Regression (Baseline)** | **98.89** | 49.16 | **0.9176** | **Selected Best Model** (Superior generalizability) |
| **Random Forest Regressor** | 103.56 | **46.26** | 0.9097 | Lowest MAE; slight high-sun variance |
| **XGBoost Regressor (Tuned)** | 106.87 | 49.33 | 0.9038 | Best local fitting on Plant 2 |

### 2. Weather Ablation Significance
To confirm the model learns physical irradiance dynamics rather than merely memorizing daily time curves:
- **Baseline XGBoost (with weather)**: $\text{RMSE} = 97.72\text{ kW}, \; R^2 = 0.9226$
- **Ablated XGBoost (without weather)**: $\text{RMSE} = 242.61\text{ kW}, \; R^2 = 0.5044$
- **Takeaway**: Solar irradiance and panel thermals account for $>37\%$ of unexplained variance over simple temporal proxies.

### 3. Detected Chronic Underperformance
The anomaly engine flagged **21 discrete underperformance episodes** across 34 days, accounting for **11,192 kWh** of acute energy shortfall. Inverter ranking pinpointed chronic degradation in Plant 2:
- **Inverter `Quc1TzYxW2pYoWX`**: Mean $\text{PR} = 0.8085$ (**32,841 kWh** cumulative loss)
- **Inverter `Et9kgGMDl729KT4`**: Mean $\text{PR} = 0.9088$ (**15,142 kWh** cumulative loss)

---

## 🖥️ Streamlit Interactive Web Application

The interactive web dashboard includes 5 comprehensive pages:
1. **Executive Overview**: High-level KPI metrics, model comparison benchmarks, fleet-wide daily energy generation profiles, and active underperformance events.
2. **Solar Simulator**: Live generation simulator with real-time sliders for solar irradiance, ambient temperature, panel temperature, hour, day of year, and inverter selection. Includes gauge charts, hour-of-day profile curves, and irradiance sensitivity sweeps.
3. **Anomaly Monitor**: Gantt timeline of underperformance events, inverter ranking tables by Performance Ratio and energy shortfall, daily loss breakdowns, and fleet PR heatmaps.
4. **Exploratory Data Analysis (EDA)**: Diurnal irradiance vs generation curves, temperature dependencies, correlation heatmaps, and inverter performance distributions.
5. **Model Diagnostics**: Actual vs predicted timeseries, residual scatter plots, error distributions across hours and irradiance bins, feature importances, and weather ablation comparisons.

---

## 📁 Repository Structure

```
├── .streamlit/
│   └── config.toml                  # Streamlit dark theme and server settings
├── app/
│   ├── pages/
│   │   ├── overview.py              # Executive KPI dashboard
│   │   ├── simulator.py             # Interactive solar generation simulator
│   │   ├── anomaly.py               # Anomaly & inverter ranking monitor
│   │   ├── eda.py                   # Exploratory analysis visualizations
│   │   └── model_performance.py     # Model diagnostics & residual analysis
│   ├── data_utils.py                # Cached data loaders and inference helpers
│   └── __init__.py
├── data/
│   ├── processed/
│   │   └── clean_merged.csv         # 68,845 calibrated daytime telemetry records
│   └── raw/                         # Raw telemetry (excluded from git)
├── docs/
│   └── METHODOLOGY.md               # In-depth technical decisions and formulas
├── models/
│   ├── best_model.joblib            # Production forecasting estimator (Linear Regression)
│   ├── encoder.joblib               # Fitted OrdinalEncoder for plant & inverters
│   ├── features.json                # Feature names schema
│   ├── metadata.json                # Model training metadata & parameters
│   ├── split_info.json              # Chronological train/val/test boundary dates
│   ├── linear_regression.joblib     # Linear Regression serialized weights
│   ├── random_forest.joblib         # Random Forest regressor
│   └── xgboost.joblib               # Tuned XGBoost regressor
├── notebooks/
│   ├── 01_eda.ipynb                 # Interactive exploratory analysis
│   └── kaggle_run.ipynb             # Full cloud batch training pipeline
├── reports/
│   ├── figures/                     # 13 diagnostic visual charts
│   ├── data_audit.md                # Telemetry validation & data audit report
│   ├── model_comparison.md          # Multi-model benchmarking report
│   ├── model_report.md              # Production model selection report
│   ├── optimization_report.md       # Inverter anomaly & energy shortfall report
│   ├── inverter_ranking.csv         # All 44 inverters ranked by PR & energy loss
│   └── underperformance_events.csv  # 21 detected discrete underperformance events
├── src/
│   ├── config.py                    # Global paths and hyperparameter configurations
│   ├── data_loader.py               # Raw telemetry loader and schema validator
│   ├── preprocess.py                # Merging, cleaning, and DC scale calibration
│   ├── features.py                  # Diurnal encodings and interaction feature engine
│   ├── train.py                     # Model training and hyperparameter search
│   ├── evaluate.py                  # Evaluation, ablation, and sanity checks
│   ├── report.py                    # Diagnostic figure generation
│   ├── optimization.py              # Performance gap, energy loss, and anomaly gating
│   ├── run_optimization.py          # Stage 3 optimization execution driver
│   └── eda_plots.py                 # EDA chart generation utilities
├── tests/
│   └── test_optimization.py         # Pytest suite for calculations & persistence logic
├── requirements.txt                 # Project and web app dependencies
├── requirements-app.txt             # Web app specific dependencies
├── run_all.py                       # Master CLI pipeline orchestrator
└── streamlit_app.py                 # Main Streamlit dashboard entry point
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yash0260/Solar-Power-Forecasting-and-Optimization.git
cd Solar-Power-Forecasting-and-Optimization
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
```bash
streamlit run streamlit_app.py
```
Open your browser at `http://localhost:8501`.

### 5. Run the End-to-End Pipeline via CLI
You can execute the entire pipeline or individual stages using `run_all.py`:
```bash
# Run data preprocessing:
python run_all.py --stage preprocess

# Run model training and evaluation:
python run_all.py --stage train

# Run anomaly detection and inverter ranking:
python run_all.py --stage optimize

# Run all stages end-to-end:
python run_all.py --stage all
```

### 6. Run Automated Unit Tests
```bash
pytest tests/test_optimization.py -v
```

---

## 🌐 Live Cloud Hosting

The dashboard can be deployed instantly:
- **Streamlit Community Cloud**: Connect this GitHub repository (`yash0260/Solar-Power-Forecasting-and-Optimization`) with entry file `streamlit_app.py`.
- **Render Cloud**: 1-click deployment supported via `render.yaml`:
  [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/yash0260/Solar-Power-Forecasting-and-Optimization)
- **Docker / Cloud Run / Hugging Face Spaces**: Standard Python runtime with `streamlit run streamlit_app.py --server.port=8501 --server.address=0.0.0.0`.

---

## 📜 Academic Integrity & License

This project was developed as a Final Year B.Tech project in Electrical Engineering. All source code, analysis scripts, and trained models are distributed under the [MIT License](LICENSE).
