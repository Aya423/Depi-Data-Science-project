"""
Generate the small synthetic sample dataset bundled in data/sample/.

It is shaped like the Rossmann files (same columns, same dtypes, closed days, missing
values) so the whole pipeline - ingest, training, dashboard cache, submission - can be
demoed in seconds without the 119 MB Kaggle download. It is synthetic: the numbers are
not real retail data, and every report generated from it says so.

Usage:
    python scripts/make_sample.py [--stores 40] [--days 120] [--seed 7]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "data" / "sample"


def make_stores(n_stores: int, rng) -> pd.DataFrame:
    return pd.DataFrame({
        "Store": np.arange(1, n_stores + 1),
        "StoreType": rng.choice(list("abcd"), n_stores),
        "Assortment": rng.choice(list("abc"), n_stores),
        "CompetitionDistance": rng.choice([np.nan, 500.0, 1200.0, 3000.0, 8000.0], n_stores),
        "CompetitionOpenSinceMonth": rng.integers(1, 13, n_stores),
        "CompetitionOpenSinceYear": rng.integers(2000, 2014, n_stores),
        "Promo2": rng.integers(0, 2, n_stores),
        "Promo2SinceWeek": rng.integers(1, 53, n_stores),
        "Promo2SinceYear": rng.integers(2009, 2015, n_stores),
        "PromoInterval": rng.choice(["", "Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov"], n_stores),
    })


def make_rows(dates, store_ids, base_sales, rng, with_target: bool, start_id=None) -> pd.DataFrame:
    rows, next_id = [], start_id
    for store in store_ids:
        for date in dates:
            dow = date.dayofweek + 1
            promo = int(rng.random() < 0.4)
            is_open = int(not (dow == 7 and store % 5 == 0))
            sales = base_sales[store] * (1.25 if promo else 1.0) * (0.7 if dow == 7 else 1.0) + rng.normal(0, 200)
            row = {
                "Store": store,
                "DayOfWeek": dow,
                "Date": date.strftime("%Y-%m-%d"),
                "Open": is_open,
                "Promo": promo,
                "StateHoliday": "0",
                "SchoolHoliday": int(rng.random() < 0.1),
            }
            if with_target:
                row.update({"Sales": int(max(sales, 0)) if is_open else 0,
                            "Customers": int(max(sales / 12, 0)) if is_open else 0})
            if next_id is not None:
                row["Id"] = next_id
                next_id += 1
            rows.append(row)
    df = pd.DataFrame(rows)
    if with_target:
        df = df[["Store", "DayOfWeek", "Date", "Sales", "Customers", "Open", "Promo", "StateHoliday", "SchoolHoliday"]]
    else:
        df = df[["Id", "Store", "DayOfWeek", "Date", "Open", "Promo", "StateHoliday", "SchoolHoliday"]]
    return df


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate the bundled synthetic sample dataset.")
    parser.add_argument("--stores", type=int, default=40)
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--test-days", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    stores = make_stores(args.stores, rng)
    base_sales = dict(zip(stores["Store"], rng.integers(4000, 9000, args.stores)))
    store_ids = list(stores["Store"])

    train_dates = pd.date_range("2015-01-01", periods=args.days)
    test_dates = pd.date_range(train_dates[-1] + pd.Timedelta(days=1), periods=args.test_days)

    train = make_rows(train_dates, store_ids, base_sales, rng, with_target=True)
    test = make_rows(test_dates, store_ids, base_sales, rng, with_target=False, start_id=1)
    test.loc[test.index[:5], "Open"] = np.nan  # mirror the 11 missing Open values in the real test.csv

    stores.to_csv(SAMPLE_DIR / "store_sample.csv", index=False)
    train.to_csv(SAMPLE_DIR / "train_sample.csv", index=False)
    test.to_csv(SAMPLE_DIR / "test_sample.csv", index=False)
    pd.DataFrame({"Id": test["Id"], "Sales": 0}).to_csv(SAMPLE_DIR / "sample_submission.csv", index=False)

    print(f"Sample written to {SAMPLE_DIR}")
    print(f"  train_sample.csv {train.shape} | test_sample.csv {test.shape} | store_sample.csv {stores.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
