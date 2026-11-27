"""
Phase 3: Regression Evaluation Metrics
Computes MAE, RMSE, R2, and Kaggle's RMSPE on original sales scale.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_pred = np.clip(np.expm1(y_pred_log), 0, None)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    rmspe = float(np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)))
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "RMSPE": round(rmspe, 4),
    }
