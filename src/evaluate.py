"""
Phase 3: Regression Evaluation Metrics
Computes MAE, RMSE, R2, and Kaggle's RMSPE on original sales scale.

Usage (re-scores the saved best model on the held-out window):
    python -m src.evaluate [--db PATH] [--model PATH] [--val-days 42]
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def compute_metrics(y_true: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_pred = np.clip(np.expm1(y_pred_log), 0, None)
    return compute_metrics_from_predictions(y_true, y_pred)


def compute_metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    with np.errstate(divide="ignore", invalid="ignore"):
        rmspe = float(np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)))
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "RMSPE": round(rmspe, 4),
    }


def main(argv=None):
    from src.data_preprocessing import prepare_train_val_split

    parser = argparse.ArgumentParser(description="Re-score the saved model on the validation window.")
    parser.add_argument("--db", type=Path, default=BASE_DIR / "data" / "processed" / "retail_sales.db")
    parser.add_argument("--model", type=Path, default=BASE_DIR / "models" / "best_model.pkl")
    parser.add_argument("--val-days", type=int, default=42)
    args = parser.parse_args(argv)

    if not args.db.exists():
        raise SystemExit(f"Database not found: {args.db}")
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")

    bundle = joblib.load(args.model)
    _, _, X_val, y_val_actual, artifacts = prepare_train_val_split(args.db, val_days=args.val_days)
    preds_log = bundle["model"].predict(X_val)
    metrics = compute_metrics(y_val_actual, preds_log)

    print(f"Model: {bundle.get('model_name', 'unknown')} | Cutoff: {artifacts['cutoff_date']} | Rows: {len(X_val):,}")
    for key, value in metrics.items():
        print(f"  {key:6s} {value}")


if __name__ == "__main__":
    main()
