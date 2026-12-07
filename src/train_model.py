"""
Phase 3: Model Training, Benchmarking & MLflow Tracking
Trains Ridge Regression, Decision Tree, Random Forest, and LightGBM,
logs all runs to MLflow, and saves the best model to models/best_model.pkl.

The saved bundle carries everything needed to reproduce the model's features:
feature_cols, the log-target flag, and the training-split artifacts
(competition-distance median, store-level sales statistics, global fallbacks).
Nothing downstream has to guess how the model was built.

Usage:
    python -m src.train_model [--db PATH] [--model-dir PATH] [--docs-dir PATH] [--val-days 42]
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_preprocessing import CAT_FEATURES, FEATURE_COLS, NUM_FEATURES, prepare_train_val_split
from src.evaluate import compute_metrics

DEFAULT_DB = BASE_DIR / "data" / "processed" / "retail_sales.db"
DEFAULT_MODEL_DIR = BASE_DIR / "models"
DEFAULT_DOCS_DIR = BASE_DIR / "docs"

LOG_TARGET = True  # models are trained on log1p(sales); predictions are expm1'd back


def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join([header, sep] + rows)


def build_models() -> dict[str, Pipeline]:
    linear_prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])

    tree_prep = ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ])

    return {
        "Ridge_Regression": Pipeline([
            ("prep", linear_prep),
            ("model", Ridge(alpha=10.0, random_state=42)),
        ]),
        "Decision_Tree": Pipeline([
            ("prep", tree_prep),
            ("model", DecisionTreeRegressor(max_depth=14, min_samples_leaf=30, random_state=42)),
        ]),
        "Random_Forest": Pipeline([
            ("prep", tree_prep),
            ("model", RandomForestRegressor(
                n_estimators=50, max_depth=16, min_samples_leaf=15,
                max_samples=0.4, n_jobs=-1, random_state=42
            )),
        ]),
        "LightGBM": Pipeline([
            ("prep", tree_prep),
            ("model", LGBMRegressor(
                n_estimators=800, learning_rate=0.08, num_leaves=63,
                subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
            )),
        ]),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train and benchmark the retail sales models.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database built by sql/02_ingest_data.py")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Where best_model.pkl is written")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR, help="Where the benchmark report is written")
    parser.add_argument("--val-days", type=int, default=42, help="Length of the held-out validation window in days")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.db.exists():
        raise SystemExit(f"Database not found: {args.db}\nRun `python sql/02_ingest_data.py` first.")

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Preparing train/validation split from SQLite DB...")
    X_train, y_train_log, X_val, y_val_actual, artifacts = prepare_train_val_split(args.db, val_days=args.val_days)
    print(f"      Train rows: {len(X_train):,} | Val rows: {len(X_val):,} (Cutoff: {artifacts['cutoff_date']})")

    mlflow.set_experiment("Retail_Sales_Forecasting")
    models = build_models()

    results = []
    best_rmse = float("inf")
    best_model_name = None
    best_pipeline = None

    print("[2/3] Training & logging models to MLflow...")
    for name, pipe in models.items():
        with mlflow.start_run(run_name=name):
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train_log)
            preds_log = pipe.predict(X_val)
            elapsed = round(time.perf_counter() - t0, 2)

            metrics = compute_metrics(y_val_actual, preds_log)
            mlflow.log_param("model_type", name)
            mlflow.log_param("val_cutoff_date", artifacts["cutoff_date"])
            mlflow.log_param("log_target", LOG_TARGET)
            mlflow.log_metrics({**metrics, "train_time_sec": elapsed})
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

            row = {"Model": name, **metrics, "Train_Time_s": elapsed}
            results.append(row)
            print(f"      {name:18s} | MAE={metrics['MAE']:7.2f} | RMSE={metrics['RMSE']:7.2f} | R2={metrics['R2']:.4f} | RMSPE={metrics['RMSPE']:.4f} | {elapsed}s")

            if metrics["RMSE"] < best_rmse:
                best_rmse = metrics["RMSE"]
                best_model_name = name
                best_pipeline = pipe

    res_df = pd.DataFrame(results).sort_values("RMSE")
    print("\n=== Model Benchmark Summary ===")
    print(res_df.to_string(index=False))

    model_path = args.model_dir / "best_model.pkl"
    print(f"\n[3/3] Saving best model ({best_model_name}) to {model_path}...")
    bundle = {
        "model": best_pipeline,
        "model_name": best_model_name,
        "feature_cols": list(FEATURE_COLS),
        "log_target": LOG_TARGET,
        "artifacts": artifacts,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, model_path)

    report_path = args.docs_dir / "Model_Benchmark_Report.md"
    report_path.write_text(
        "# Phase 3: Model Evaluation & Benchmarking Report\n\n"
        f"- **Validation Split:** Last {args.val_days} days (Cutoff: `{artifacts['cutoff_date']}`)\n"
        f"- **Best Model:** `{best_model_name}` (RMSE = `{best_rmse:.2f}`)\n"
        f"- **Target Transform:** log1p(sales), predictions returned with expm1\n\n"
        + df_to_markdown_table(res_df)
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved benchmark report to {report_path}")
    print("Bundle keys: model, model_name, feature_cols, log_target, artifacts")


if __name__ == "__main__":
    main()
