# Phase 3: Model Evaluation & Benchmarking Report

- **Validation Split:** Last 6 weeks (Cutoff: `2015-06-20`)
- **Best Model:** `LightGBM` (RMSE = `940.66`)

| Model | MAE | RMSE | R2 | RMSPE | Train_Time_s |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 648.29 | 940.66 | 0.9052 | 0.1343 | 8.35 |
| Random_Forest | 761.75 | 1097.71 | 0.8709 | 0.1611 | 20.08 |
| Decision_Tree | 884.52 | 1259.34 | 0.83 | 0.1965 | 4.6 |
| Ridge_Regression | 1103.57 | 1951.85 | 0.5917 | 0.255 | 0.96 |
