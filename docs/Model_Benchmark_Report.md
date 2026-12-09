# Phase 3: Model Evaluation & Benchmarking Report

- **Validation Split:** last 42 days held out (cutoff `2015-06-20`)
- **Model Selection:** optuna trials (Ridge=8, Decision=8, Random=4, LightGBM=8) scored with TimeSeriesSplit(3) RMSE on a 200,000-row subsample of the training window; refit clamps: none
- **Reported Score:** the held-out window below is the test score; CV scores live in the MLflow runs
- **Best Model:** `LightGBM` (test RMSE = `961.23`)
- **Target Transform:** log1p(sales); predictions returned with expm1

## Models vs. naive baselines

| Model | MAE | RMSE | R2 | RMSPE | Train_Time_s |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 662.27 | 961.23 | 0.901 | 0.1356 | 156.8 |
| Random_Forest | 729.17 | 1045.18 | 0.8829 | 0.1575 | 356.29 |
| Decision_Tree | 907.17 | 1278.15 | 0.8249 | 0.205 | 25.72 |
| Ridge_Regression | 1103.44 | 1953.02 | 0.5912 | 0.2551 | 8.92 |
| Naive (last known value) | 1625.69 | 2065.94 | 0.5426 | 0.3942 | 0.0 |
| Seasonal naive (same weekday last week) | 2191.87 | 2830.13 | 0.1416 | 0.4102 | 0.0 |

Baselines are scored on the same held-out rows as the models (open store-days with sales > 0).

## Improvement over baselines (NFR-1 asks for at least 10%)

- vs. naive (last known value): RMSE 53.5% lower, MAE 59.3% lower
- vs. seasonal naive (same weekday last week): RMSE 66.0% lower, MAE 69.8% lower
