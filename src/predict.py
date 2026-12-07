"""
Phase 3: Batch prediction / Kaggle submission
Loads the saved model bundle, scores test.csv (or the test_sales table), and writes
submission.csv with the columns the competition expects: Id, Sales.

Features are built with the same artifacts saved at training time, so predictions here
match the model's validation behaviour.

Usage (database, the normal path):
    python -m src.predict --db data/processed/retail_sales.db --model models/best_model.pkl \
        --out data/processed/submission.csv

Usage (raw CSVs only, no database):
    python -m src.predict --test-csv data/raw/test.csv --store-csv data/raw/store.csv \
        --model models/best_model.pkl --out data/processed/submission.csv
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
DEFAULT_OUT = BASE_DIR / "data" / "processed" / "submission.csv"

REQUIRED_BUNDLE_KEYS = ("model", "feature_cols", "log_target", "artifacts")

TEST_RENAME = {
    "Id": "id", "Store": "store_id", "DayOfWeek": "day_of_week", "Date": "sale_date",
    "Open": "open", "Promo": "promo", "StateHoliday": "state_holiday",
    "SchoolHoliday": "school_holiday",
}

STORE_RENAME = {
    "Store": "store_id", "StoreType": "store_type", "Assortment": "assortment",
    "CompetitionDistance": "competition_distance",
    "CompetitionOpenSinceMonth": "competition_open_since_month",
    "CompetitionOpenSinceYear": "competition_open_since_year",
    "Promo2": "promo2", "Promo2SinceWeek": "promo2_since_week",
    "Promo2SinceYear": "promo2_since_year", "PromoInterval": "promo_interval",
}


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


def load_test_from_db(db_path: Path) -> pd.DataFrame:
    query = """
    SELECT
        t.id, t.store_id, t.day_of_week, t.sale_date, t.open,
        t.promo, t.state_holiday, t.school_holiday,
        st.store_type, st.assortment, st.competition_distance,
        st.competition_open_since_month, st.competition_open_since_year,
        st.promo2, st.promo2_since_week, st.promo2_since_year, st.promo_interval
    FROM test_sales t
    JOIN stores st ON t.store_id = st.store_id
    """
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    return df


def load_test_from_csv(test_csv: Path, store_csv: Path) -> pd.DataFrame:
    test_df = pd.read_csv(test_csv, low_memory=False).rename(columns=TEST_RENAME)
    store_df = pd.read_csv(store_csv, low_memory=False).rename(columns=STORE_RENAME)
    test_df["state_holiday"] = test_df["state_holiday"].astype(str).str.strip()
    return test_df.merge(store_df, on="store_id", how="left")


def prepare_test_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df["state_holiday"] = df["state_holiday"].astype(str).str.strip()
    # 11 rows in test.csv have no 'Open' value (store 622); EDA decision: treat as open.
    df["open"] = df["open"].fillna(1).astype(int)
    return df


def predict(bundle: dict, df: pd.DataFrame) -> np.ndarray:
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
    return np.where(df["open"].to_numpy() == 0, 0.0, preds)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score the test set and write submission.csv.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite DB with test_sales + stores")
    parser.add_argument("--test-csv", type=Path, default=None, help="Raw test.csv (used instead of --db)")
    parser.add_argument("--store-csv", type=Path, default=None, help="Raw store.csv (required with --test-csv)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    bundle = load_bundle(args.model)

    if args.test_csv is not None:
        if args.store_csv is None:
            raise SystemExit("--store-csv is required when scoring from --test-csv.")
        df = load_test_from_csv(args.test_csv, args.store_csv)
        source = str(args.test_csv)
    else:
        if not args.db.exists():
            raise SystemExit(f"Database not found: {args.db}. Pass --test-csv/--store-csv instead.")
        df = load_test_from_db(args.db)
        source = f"{args.db} (test_sales)"

    df = prepare_test_frame(df)
    preds = predict(bundle, df)

    submission = pd.DataFrame({"Id": df["id"].to_numpy(), "Sales": np.round(preds, 2)})
    submission = submission.sort_values("Id").reset_index(drop=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out, index=False)

    closed = int((df["open"] == 0).sum())
    print(f"Source: {source}")
    print(f"Model: {bundle.get('model_name', 'unknown')} | log_target={bundle['log_target']}")
    print(f"Rows scored: {len(submission):,} | closed days forced to 0: {closed:,}")
    print(f"Predicted sales: mean={submission['Sales'].mean():.2f} | min={submission['Sales'].min():.2f} | max={submission['Sales'].max():.2f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
