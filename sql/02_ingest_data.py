"""
Phase 1: Data Ingestion Script
Loads store.csv, train.csv, and test.csv into the SQLite relational database
with schema validation (NFR-2) and foreign key enforcement.
"""

import argparse
from pathlib import Path
import sqlite3
import time
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
SCHEMA_PATH = BASE_DIR / "sql" / "01_create_schema.sql"
DB_PATH = BASE_DIR / "data" / "processed" / "retail_sales.db"


def resolve_input(raw_dir: Path, stem: str) -> Path:
    """Accept either the Kaggle file names or the bundled *_sample.csv files."""
    for name in (f"{stem}.csv", f"{stem}_sample.csv"):
        candidate = raw_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {stem}.csv (or {stem}_sample.csv) in {raw_dir}. "
        "Run `python scripts/get_data.py` for the Kaggle data, or use --raw-dir data/sample."
    )


def validate_and_prepare_stores(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.rename(columns={
        "Store": "store_id",
        "StoreType": "store_type",
        "Assortment": "assortment",
        "CompetitionDistance": "competition_distance",
        "CompetitionOpenSinceMonth": "competition_open_since_month",
        "CompetitionOpenSinceYear": "competition_open_since_year",
        "Promo2": "promo2",
        "Promo2SinceWeek": "promo2_since_week",
        "Promo2SinceYear": "promo2_since_year",
        "PromoInterval": "promo_interval",
    })
    return df


def validate_and_prepare_sales(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df["StateHoliday"] = df["StateHoliday"].astype(str).str.strip()

    # NFR-2 Data Integrity Validation
    if (df["Sales"] < 0).any() or (df["Customers"] < 0).any():
        raise ValueError("Invalid data detected: negative Sales or Customers values found.")
    pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="raise")

    df = df.rename(columns={
        "Store": "store_id",
        "DayOfWeek": "day_of_week",
        "Date": "sale_date",
        "Sales": "sales",
        "Customers": "customers",
        "Open": "open",
        "Promo": "promo",
        "StateHoliday": "state_holiday",
        "SchoolHoliday": "school_holiday",
    })
    return df


def validate_and_prepare_test(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df["StateHoliday"] = df["StateHoliday"].astype(str).str.strip()
    pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="raise")

    df = df.rename(columns={
        "Id": "id",
        "Store": "store_id",
        "DayOfWeek": "day_of_week",
        "Date": "sale_date",
        "Open": "open",
        "Promo": "promo",
        "StateHoliday": "state_holiday",
        "SchoolHoliday": "school_holiday",
    })
    return df


def ingest_all(raw_dir: Path = RAW_DATA_DIR, db_path: Path = DB_PATH) -> None:
    start_time = time.perf_counter()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Initializing database at: {db_path}")
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema_sql)

        print("[2/4] Loading stores (store.csv)...")
        stores_df = validate_and_prepare_stores(resolve_input(raw_dir, "store"))
        stores_df.to_sql("stores", conn, if_exists="append", index=False)
        print(f"      Inserted {len(stores_df):,} stores.")

        print("[3/4] Loading historical sales (train.csv)...")
        sales_df = validate_and_prepare_sales(resolve_input(raw_dir, "train"))
        sales_df.to_sql("sales", conn, if_exists="append", index=False, chunksize=50_000)
        print(f"      Inserted {len(sales_df):,} sales records.")

        print("[4/4] Loading test sales (test.csv)...")
        test_df = validate_and_prepare_test(resolve_input(raw_dir, "test"))
        test_df.to_sql("test_sales", conn, if_exists="append", index=False, chunksize=10_000)
        print(f"      Inserted {len(test_df):,} test records.")

        conn.commit()

    elapsed = time.perf_counter() - start_time
    print(f"Done! Database populated successfully in {elapsed:.2f}s.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Load the retail CSVs into the SQLite database.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR,
                        help="Folder with store.csv / train.csv / test.csv (or the *_sample.csv files)")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite database to create")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    ingest_all(raw_dir=args.raw_dir, db_path=args.db)
