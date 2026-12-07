"""
Phase 4: Dashboard cache builder

Precomputes every aggregate and forecast the Dash and Streamlit dashboards need, and
writes them to a single pickle. The dashboards then load in well under a second.

Model predictions are produced with the exact preprocessing saved in the training
bundle (feature_cols, log-target flag, training-split artifacts), so the numbers here
match the validation results reported by src/train_model.py.

Usage:
    python dashboard/build_cache.py \
        --db data/processed/retail_sales.db \
        --model models/best_model.pkl \
        --report docs/Model_Benchmark_Report.md \
        --out dashboard/dashboard_cache.pkl
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_preprocessing import build_features

DEFAULT_DB = BASE_DIR / "data" / "processed" / "retail_sales.db"
DEFAULT_MODEL = BASE_DIR / "models" / "best_model.pkl"
DEFAULT_REPORT = BASE_DIR / "docs" / "Model_Benchmark_Report.md"
DEFAULT_OUT = Path(__file__).resolve().parent / "dashboard_cache.pkl"

REQUIRED_BUNDLE_KEYS = ("model", "feature_cols", "log_target", "artifacts")

TEST_QUERY = """
SELECT
    t.id, t.store_id, t.day_of_week, t.sale_date,
    t.open, t.promo, t.state_holiday, t.school_holiday,
    s.store_type, s.assortment, s.competition_distance,
    s.competition_open_since_month, s.competition_open_since_year,
    s.promo2, s.promo2_since_week, s.promo2_since_year, s.promo_interval
FROM test_sales t
LEFT JOIN stores s ON t.store_id = s.store_id
"""

SALES_QUERY = """
SELECT
    t.store_id,
    t.day_of_week,
    t.sale_date,
    t.sales,
    t.customers,
    t.open,
    t.promo,
    t.state_holiday,
    t.school_holiday,
    s.store_type,
    s.assortment,
    s.competition_distance,
    s.competition_open_since_month,
    s.competition_open_since_year,
    s.promo2,
    s.promo2_since_week,
    s.promo2_since_year,
    s.promo_interval
FROM sales t
LEFT JOIN stores s ON t.store_id = s.store_id
"""


def load_bundle(model_path: Path) -> dict:
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}\nRun `python -m src.train_model` first.")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict):
        raise SystemExit(f"{model_path} is not a training bundle. Re-run `python -m src.train_model`.")
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise SystemExit(
            f"{model_path} is missing {missing}. Re-run `python -m src.train_model` so the bundle "
            "carries feature_cols, log_target and the training artifacts."
        )
    return bundle


def rmspe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2)))


def map_schema_to_rossmann(df: pd.DataFrame) -> pd.DataFrame:
    """Map SQLite snake_case columns to the PascalCase names the dashboards use."""
    col_map = {
        "id": "Id",
        "sale_id": "SaleId",
        "store_id": "Store",
        "day_of_week": "DayOfWeek",
        "sale_date": "Date",
        "sales": "Sales",
        "customers": "Customers",
        "open": "Open",
        "promo": "Promo",
        "state_holiday": "StateHoliday",
        "school_holiday": "SchoolHoliday",
        "store_type": "StoreType",
        "assortment": "Assortment",
        "competition_distance": "CompetitionDistance",
        "promo2": "Promo2",
    }
    return df.rename(columns={c: col_map.get(c.lower(), c) for c in df.columns})


def predict_frame(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Score a raw (snake_case) frame with the bundle's own preprocessing."""
    artifacts = bundle["artifacts"]
    features = build_features(
        df,
        comp_dist_median=artifacts["comp_median"],
        store_stats=artifacts["store_stats"],
        global_mean=artifacts["global_mean"],
        global_med=artifacts["global_med"],
    )
    preds = bundle["model"].predict(features[bundle["feature_cols"]])
    if bundle["log_target"]:
        preds = np.expm1(preds)
    preds = np.clip(preds, 0, None)
    if "open" in df.columns:
        preds = np.where(df["open"].to_numpy() == 0, 0.0, preds)
    return preds


def parse_benchmark_report(report_path: Path) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2", "RMSPE", "Train_Time_s"])
    if not report_path.exists():
        print(f"[WARNING] Benchmark report not found at {report_path}; the Model Performance tab will be empty.")
        return empty

    table_lines = [line.strip() for line in report_path.read_text(encoding="utf-8").splitlines()
                   if line.strip().startswith("|")]
    if len(table_lines) < 3:
        print(f"[WARNING] No markdown table found in {report_path}.")
        return empty

    headers = [h.strip() for h in table_lines[0].strip("|").split("|")]
    rows = []
    for row_line in table_lines[2:]:
        cols = [c.strip() for c in row_line.strip("|").split("|")]
        if len(cols) == len(headers):
            rows.append(cols)
    return pd.DataFrame(rows, columns=headers)


def load_aggregates(conn: sqlite3.Connection) -> dict:
    raw_df = pd.read_sql_query(SALES_QUERY, conn)
    raw_df["sale_date"] = pd.to_datetime(raw_df["sale_date"])

    df = map_schema_to_rossmann(raw_df.copy())
    df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)

    daily_sales = (
        df.groupby(["Date", "StoreType", "Assortment", "Promo"], as_index=False)
        .agg(TotalSales=("Sales", "sum"), TotalCustomers=("Customers", "sum"), OpenStores=("Open", "sum"))
    )

    monthly_sales = (
        df.groupby(["YearMonth", "StoreType"], as_index=False)
        .agg(TotalSales=("Sales", "sum"), TotalCustomers=("Customers", "sum"))
    )

    open_df = df[df["Open"] == 1].copy()
    store_summary = (
        open_df.groupby(["Store", "StoreType", "Assortment", "CompetitionDistance", "Promo2"],
                        as_index=False, dropna=False)
        .agg(
            TotalSales=("Sales", "sum"),
            AvgDailySales=("Sales", "mean"),
            TotalCustomers=("Customers", "sum"),
            AvgDailyCustomers=("Customers", "mean"),
            OpenDays=("Open", "count"),
        )
    )
    store_summary["AvgBasket"] = np.where(
        store_summary["TotalCustomers"] > 0,
        store_summary["TotalSales"] / store_summary["TotalCustomers"],
        0.0,
    )

    promo_stats = (
        open_df.groupby(["StoreType", "Promo"], as_index=False)
        .agg(AvgSales=("Sales", "mean"), AvgCustomers=("Customers", "mean"))
    )

    dow_stats = (
        open_df.groupby(["DayOfWeek", "Promo"], as_index=False)
        .agg(AvgSales=("Sales", "mean"), AvgCustomers=("Customers", "mean"))
    )

    heatmap_stats = (
        open_df.assign(Month=open_df["Date"].dt.month)
        .groupby(["Month", "DayOfWeek"], as_index=False)
        .agg(AvgSales=("Sales", "mean"))
    )

    holiday_stats = (
        open_df.assign(
            StateHolidayClean=open_df["StateHoliday"]
            .astype(str)
            .replace({"0": "None", "a": "Public", "b": "Easter", "c": "Christmas"})
        )
        .groupby("StateHolidayClean", as_index=False)
        .agg(AvgSales=("Sales", "mean"), Count=("Sales", "count"))
    )

    return {
        "raw_snake": raw_df,
        "daily_sales": daily_sales,
        "monthly_sales": monthly_sales,
        "store_summary": store_summary,
        "promo_stats": promo_stats,
        "dow_stats": dow_stats,
        "heatmap_stats": heatmap_stats,
        "holiday_stats": holiday_stats,
    }


def generate_forecasts(raw_df: pd.DataFrame, conn: sqlite3.Connection, bundle: dict, val_days: int) -> dict:
    max_date = raw_df["sale_date"].max()
    cutoff = max_date - pd.Timedelta(days=val_days - 1)
    val_df = raw_df[raw_df["sale_date"] >= cutoff].copy()
    val_df["PredictedSales"] = predict_frame(val_df, bundle)
    val_df["Residual"] = val_df["sales"] - val_df["PredictedSales"]

    fi_df = pd.DataFrame(columns=["Feature", "Importance"])
    pipeline = bundle["model"]
    estimator = pipeline.steps[-1][1] if hasattr(pipeline, "steps") else pipeline
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_)
        if len(importances) == len(bundle["feature_cols"]):
            fi_df = (
                pd.DataFrame({"Feature": bundle["feature_cols"], "Importance": importances})
                .sort_values("Importance", ascending=False)
                .head(15)
            )

    test_df = pd.DataFrame()
    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)["name"].tolist()
    if "test_sales" in tables:
        raw_test = pd.read_sql_query(TEST_QUERY, conn)
        raw_test["sale_date"] = pd.to_datetime(raw_test["sale_date"])
        raw_test["open"] = raw_test["open"].fillna(1).astype(int)
        raw_test["PredictedSales"] = predict_frame(raw_test, bundle)
        test_df = map_schema_to_rossmann(raw_test)[["Id", "Store", "Date", "Open", "Promo", "PredictedSales"]]
    else:
        print("[WARNING] No test_sales table found; the future forecast panel will be empty.")

    val_mapped = map_schema_to_rossmann(val_df)
    return {
        "val_predictions": val_mapped[["Date", "Store", "StoreType", "Open", "Promo", "Sales", "PredictedSales", "Residual"]],
        "test_predictions": test_df,
        "feature_importance": fi_df,
        "val_rmspe": rmspe(val_df["sales"].to_numpy(), val_df["PredictedSales"].to_numpy()),
        "val_cutoff": str(cutoff.date()),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the dashboard cache from the DB and the trained model.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database built by sql/02_ingest_data.py")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Model bundle written by src/train_model.py")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Benchmark report written by src/train_model.py")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Where dashboard_cache.pkl is written")
    parser.add_argument("--val-days", type=int, default=None, help="Validation window length (defaults to the bundle's)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not args.db.exists():
        raise SystemExit(f"Database not found: {args.db}\nRun `python sql/02_ingest_data.py` first.")

    bundle = load_bundle(args.model)
    val_days = args.val_days or int(bundle["artifacts"].get("val_days", 42))

    print(f"Database : {args.db}")
    print(f"Model    : {args.model} ({bundle.get('model_name', 'unknown')})")
    print(f"Report   : {args.report}")

    with sqlite3.connect(args.db) as conn:
        aggregates = load_aggregates(conn)
        print("Generating model forecasts and feature importance...")
        forecasts = generate_forecasts(aggregates["raw_snake"], conn, bundle, val_days)

    cache_payload = {
        **{k: v for k, v in aggregates.items() if k != "raw_snake"},
        **forecasts,
        "benchmark_df": parse_benchmark_report(args.report),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(cache_payload, args.out, compress=3)

    print(f"Validation window: last {val_days} days (cutoff {forecasts['val_cutoff']})")
    print(f"Dashboard RMSPE  : {forecasts['val_rmspe']:.4f}")
    print(f"Cache written to : {args.out}")


if __name__ == "__main__":
    main()
