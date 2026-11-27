"""
Phase 3: Model Training, Benchmarking & MLflow Tracking
Trains Ridge Regression, Decision Tree, Random Forest, and LightGBM,
logs all runs to MLflow, and saves the best model to models/best_model.pkl.
"""

import time
import joblib
from pathlib import Path
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor

from data_preprocessing import NUM_FEATURES, CAT_FEATURES, prepare_train_val_split
from evaluate import compute_metrics

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "retail_sales.db"
MODEL_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"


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


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Preparing train/validation split from SQLite DB...")
    X_train, y_train_log, X_val, y_val_actual, artifacts = prepare_train_val_split(DB_PATH, val_days=42)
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

    # Save best model & preprocessing artifacts
    print(f"\n[3/3] Saving best model ({best_model_name}) to models/best_model.pkl...")
    joblib.dump(
        {"model": best_pipeline, "artifacts": artifacts, "model_name": best_model_name},
        MODEL_DIR / "best_model.pkl"
    )

    # Save markdown benchmark report for docs/
    report_path = DOCS_DIR / "Model_Benchmark_Report.md"
    report_path.write_text(
        "# Phase 3: Model Evaluation & Benchmarking Report\n\n"
        f"- **Validation Split:** Last 6 weeks (Cutoff: `{artifacts['cutoff_date']}`)\n"
        f"- **Best Model:** `{best_model_name}` (RMSE = `{best_rmse:.2f}`)\n\n"
        + df_to_markdown_table(res_df)
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved benchmark report to {report_path}")


if __name__ == "__main__":
    main()
