# Comprehensive Solar Power Generation Forecasting Model Report

**Project**: AI-Based Solar Power Generation Forecasting and Performance Optimization  
**Generated**: 2026-10-17T11:38:37.169223  
**Run Mode**: `full`  

## 1. Methodology and Training Architecture

- **Primary Target**: Instantaneous `DC_POWER_CORRECTED` (Plant 1 DC / 10, Plant 2 unchanged).
- **Input Features**: `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `TEMP_DIFF`, `IRR_X_MOD_TEMP`, `hour`, `minute`, `day_of_year`, `hour_sin`, `hour_cos`, `PLANT_ID_CODE`, `SOURCE_KEY_CODE`.
- **Data Leakage Guarantee**: Strictly excludes `AC_POWER`, `DAILY_YIELD`, and `TOTAL_YIELD` from predictive features.
- **Chronological Temporal Split**: 70% Train (2020-05-15 to 2020-06-07), 15% Validation (2020-06-08 to 2020-06-12), 15% Test (2020-06-13 to 2020-06-17).
- **Encoders**: `OrdinalEncoder` fit on training split only (`unknown_value=-1` for unencountered IDs).

## 2. Model Performance Benchmarks

Evaluated on the non-overlapping chronological test set:

| Model             | Run_Mode   |   Overall_MAE |   Overall_RMSE |   Overall_R2 |   Plant1_MAE |   Plant1_RMSE |   Plant1_R2 |   Plant2_MAE |   Plant2_RMSE |   Plant2_R2 |
|:------------------|:-----------|--------------:|---------------:|-------------:|-------------:|--------------:|------------:|-------------:|--------------:|------------:|
| Linear Regression | full       |       49.1572 |        98.8945 |     0.917649 |      36.8183 |       56.625  |    0.976052 |      62.2074 |       129.355 |    0.821593 |
| Random Forest     | full       |       46.2558 |       103.562  |     0.909693 |      38.2308 |       74.3334 |    0.958732 |      54.7433 |       127.375 |    0.827015 |
| XGBoost           | full       |       48.083  |       106.872  |     0.903827 |      40.2995 |       85.5298 |    0.945364 |      56.3153 |       125.557 |    0.831917 |

### Best Model Selection: **Linear Regression**
Selected based on minimum test Root Mean Squared Error (RMSE = 98.89 kW, MAE = 49.16 kW, R² = 0.9176). However, Random Forest achieved the lowest overall test MAE (46.26 kW), and XGBoost achieved the lowest test RMSE on Plant 2 (125.56 kW). Because performance differences across all three models are relatively narrow over the 5-day test evaluation window, this ranking should be considered indicative rather than definitive.

*Units Note*: The original dataset files do not explicitly specify measurement units. Telemetry power values are assumed to represent kilowatts (kW) in accordance with the dataset description and typical PV plant operational scales, but this should be formally confirmed.

## 3. Diagnostic Visualizations

### A. Actual vs Predicted Generation
![Actual vs Predicted](figures/actual_vs_predicted_timeseries.png)

### B. Predicted vs Actual Scatter
![Predicted vs Actual](figures/predicted_vs_actual_scatter.png)

### C. Residual Analysis
![Residuals](figures/residual_plots.png)

### D. Error Profiling by Hour and Irradiance Level
![Error Profiles](figures/error_by_hour_and_irradiance.png)

### E. Feature Importances
![Feature Importance](figures/feature_importance.png)

## 4. Empirical Sanity Check: Per-Plant Standalone Models

To inspect model behavior when trained separately on each plant:
- **Plant 1 Standalone Model Test**: RMSE = 50.69 kW, R² = 0.9808, MAE = 30.84 kW
- **Plant 2 Standalone Model Test**: RMSE = 119.24 kW, R² = 0.8484, MAE = 59.73 kW

*Takeaway*: Because per-plant models fit each plant's own scale directly, they do not by themselves validate the Plant 1 DC/10 correction; that assumption rests fundamentally on the DC/AC inverter efficiency ratio analysis established in Part 1. Noticeably, the standalone Plant 1 model (RMSE 50.69 kW) achieves a substantially lower error than the combined XGBoost model on Plant 1 (RMSE 85.53 kW), while Plant 2 exhibits higher variance and proves consistently harder to predict for every model evaluated.

## 5. Feature Ablation Study: Value of Weather Telemetry

Evaluating the impact of removing weather features for the XGBoost model (dropping irradiance and ambient/module temperatures):
- **With Weather Features**: Test RMSE = 106.87 kW, R² = 0.9038
- **Without Weather Features**: Test RMSE = 242.61 kW, R² = 0.5044

*Finding*: The weather ablation was conducted for XGBoost only and demonstrates a large error increase when weather features are removed (test RMSE jumps from 106.87 kW to 242.61 kW, while R² falls to 0.5044), illustrating the significant predictive contribution of solar irradiance and panel thermal metrics compared to time-only proxies.

## 6. Project Limitations & Engineering Considerations

1. **Observation Window (34 Days)**: Dataset spans May 15 to June 17, 2020. Seasonal changes (e.g., monsoon, winter solar elevation angles) are not captured.
2. **Daytime-Only Filtering**: Data captures active generation hours (~05:00 to 18:45) without zero-generation nocturnal rows. Consequently, R² values reflect goodness-of-fit strictly during sunlight and cannot be directly compared to 24-hour datasets padded with trivial zeros.
3. **Plant 1 DC Scale Correction**: The division by 10 is an empirical engineering hypothesis based on AC/DC inverter conversion ratios (~0.978), not a manufacturer-verified transducer calibration.
4. **Generalization to Unseen Inverters**: Inverter encoding utilizes an unknown category token (`-1`), allowing new inverters to fallback gracefully on global plant and meteorological weights.
5. **Physical Telemetry Units**: Raw data columns omit physical units; power is assumed to be in kilowatts (kW) and irradiance in kW/m², subject to plant operator confirmation.
