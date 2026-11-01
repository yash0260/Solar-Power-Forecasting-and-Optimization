# Model Comparison and Evaluation Report

**Run Mode**: `full`  
**Evaluation Split**: Held-out chronological test set (latest 15% of dates: 2020-06-13 to 2020-06-17)  
**Target Variable**: `DC_POWER_CORRECTED` (Plant 1 DC / 10, Plant 2 DC unchanged)  

## 1. Overall and Per-Plant Test Performance

| Model             | Run_Mode   |   Overall_MAE |   Overall_RMSE |   Overall_R2 |   Plant1_MAE |   Plant1_RMSE |   Plant1_R2 |   Plant2_MAE |   Plant2_RMSE |   Plant2_R2 |
|:------------------|:-----------|--------------:|---------------:|-------------:|-------------:|--------------:|------------:|-------------:|--------------:|------------:|
| Linear Regression | full       |       49.1572 |        98.8945 |     0.917649 |      36.8183 |       56.625  |    0.976052 |      62.2074 |       129.355 |    0.821593 |
| Random Forest     | full       |       46.2558 |       103.562  |     0.909693 |      38.2308 |       74.3334 |    0.958732 |      54.7433 |       127.375 |    0.827015 |
| XGBoost           | full       |       48.083  |       106.872  |     0.903827 |      40.2995 |       85.5298 |    0.945364 |      56.3153 |       125.557 |    0.831917 |

*Model Selection & Comparative Ranking*: Linear Regression was selected based on the lowest overall test RMSE (98.89 kW). However, Random Forest achieved the lowest overall MAE (46.26 kW), and XGBoost achieved the best RMSE on Plant 2 (125.56 kW). Differences between the three models are small over the 5-day test window, so this ranking should not be treated as definitive.

*Units Note*: The source dataset files do not explicitly specify units. A power unit of kilowatts (kW) is assumed based on the dataset documentation and standard PV plant telemetry scales, and should be confirmed.

## 2. Per-Plant Standalone Sanity Check

Comparison of separate per-plant XGBoost models against the combined model:

- **Plant 1 Standalone Model Test**: RMSE = 50.69 kW, R² = 0.9808, MAE = 30.84 kW
- **Plant 2 Standalone Model Test**: RMSE = 119.24 kW, R² = 0.8484, MAE = 59.73 kW

*Takeaway*: Per-plant models fit each plant's own scale, so they do not by themselves validate the Plant 1 DC/10 correction; that assumption rests on the DC/AC ratio check from Part 1. Note that the standalone Plant 1 model (RMSE 50.69 kW) fits better than the combined XGBoost model on Plant 1 (RMSE 85.53 kW), and that Plant 2 is harder to predict for every model.

## 3. Weather Feature Ablation Study

Evaluating the importance of meteorological features (irradiance and ambient/module temperatures) for the XGBoost model:

- **With Weather Features**: Test RMSE = 106.87 kW, R² = 0.9038, MAE = 48.08 kW
- **Without Weather Features (Time & ID only)**: Test RMSE = 242.61 kW, R² = 0.5044, MAE = 170.15 kW

*Ablation Impact*: The weather ablation was run for XGBoost only and shows a large error increase without weather features (RMSE increases from 106.87 kW to 242.61 kW, with R² falling to 0.5044), confirming the substantial quantitative contribution of irradiance and module thermal telemetry to predictive accuracy.
