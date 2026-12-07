"""
Phase 3: Data Preprocessing & Feature Engineering
Loads data from Phase 1 SQLite DB, applies EDA-driven cleaning,
and creates leakage-free features with a time-based validation split.

`build_features` is the single place where model features are assembled. Training,
dashboard cache building and batch prediction all call it, so the features the model
was trained on are exactly the features it is scored and served with.
"""

import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

MONTH_MAP = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

NUM_FEATURES = [
    "store_id", "day_of_week", "promo", "school_holiday",
    "competition_distance", "competition_distance_is_missing", "competition_open_months",
    "promo2", "promo2_open_weeks", "is_promo2_active_month",
    "year", "month", "day", "week_of_year", "is_weekend", "is_month_start", "is_month_end",
    "store_avg_sales", "store_med_sales",
]

CAT_FEATURES = ["state_holiday", "store_type", "assortment"]

FEATURE_COLS = NUM_FEATURES + CAT_FEATURES


def load_from_db(db_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_query = """
    SELECT
        s.store_id, s.day_of_week, s.sale_date, s.sales, s.open,
        s.promo, s.state_holiday, s.school_holiday,
        st.store_type, st.assortment, st.competition_distance,
        st.competition_open_since_month, st.competition_open_since_year,
        st.promo2, st.promo2_since_week, st.promo2_since_year, st.promo_interval
    FROM sales s
    JOIN stores st ON s.store_id = st.store_id
    WHERE s.open = 1 AND s.sales > 0
    """
    test_query = """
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
        train_df = pd.read_sql_query(train_query, conn)
        test_df = pd.read_sql_query(test_query, conn)

    train_df["sale_date"] = pd.to_datetime(train_df["sale_date"])
    test_df["sale_date"] = pd.to_datetime(test_df["sale_date"])

    # Impute Store 622's 11 missing 'open' values in test as 1 (EDA finding)
    test_df["open"] = test_df["open"].fillna(1).astype(int)
    return train_df, test_df


def engineer_features(df: pd.DataFrame, comp_dist_median: float) -> pd.DataFrame:
    d = df.copy()

    # 1. Calendar features
    d["year"] = d["sale_date"].dt.year
    d["month"] = d["sale_date"].dt.month
    d["day"] = d["sale_date"].dt.day
    d["week_of_year"] = d["sale_date"].dt.isocalendar().week.astype(int)
    d["is_weekend"] = (d["day_of_week"] >= 6).astype(int)
    d["is_month_start"] = d["sale_date"].dt.is_month_start.astype(int)
    d["is_month_end"] = d["sale_date"].dt.is_month_end.astype(int)

    # 2. Competition features
    d["competition_distance_is_missing"] = d["competition_distance"].isna().astype(int)
    d["competition_distance"] = d["competition_distance"].fillna(comp_dist_median)

    comp_months = (
        12 * (d["year"] - d["competition_open_since_year"])
        + (d["month"] - d["competition_open_since_month"])
    )
    d["competition_open_months"] = comp_months.fillna(0).clip(lower=0)

    # 3. Promo2 duration & active month flag
    promo2_weeks = (
        52 * (d["year"] - d["promo2_since_year"])
        + (d["week_of_year"] - d["promo2_since_week"])
    )
    d["promo2_open_weeks"] = np.where(d["promo2"] == 1, promo2_weeks.fillna(0).clip(lower=0), 0)

    month_str = d["month"].map(MONTH_MAP)
    d["is_promo2_active_month"] = [
        1 if (p2 == 1 and isinstance(pi, str) and m in pi) else 0
        for p2, pi, m in zip(d["promo2"], d["promo_interval"], month_str)
    ]
    return d


def compute_store_stats(train_features: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Store-level target statistics, fitted on the training split only."""
    store_stats = train_features.groupby("store_id")["sales"].agg(
        store_avg_sales="mean", store_med_sales="median"
    ).reset_index()
    return store_stats, float(train_features["sales"].mean()), float(train_features["sales"].median())


def build_features(
    df: pd.DataFrame,
    comp_dist_median: float,
    store_stats: pd.DataFrame | None = None,
    global_mean: float | None = None,
    global_med: float | None = None,
) -> pd.DataFrame:
    """Assemble the full model feature frame.

    Every caller (training, dashboard cache, batch prediction) passes the artifacts
    saved with the model, so no feature is ever silently filled with a placeholder.
    """
    d = engineer_features(df, comp_dist_median)

    if store_stats is None:
        raise ValueError("store_stats is required: store_avg_sales/store_med_sales are model features.")
    d = d.merge(store_stats, on="store_id", how="left")
    d["store_avg_sales"] = d["store_avg_sales"].fillna(global_mean)
    d["store_med_sales"] = d["store_med_sales"].fillna(global_med)

    missing = [c for c in FEATURE_COLS if c not in d.columns]
    if missing:
        raise ValueError(f"Feature frame is missing required columns: {missing}")
    return d


def prepare_train_val_split(db_path: Path, val_days: int = 42):
    train_df, _ = load_from_db(db_path)

    # Time-based split (last 6 weeks = 42 days) to prevent temporal leakage
    cutoff_date = train_df["sale_date"].max() - pd.Timedelta(days=val_days - 1)
    tr_raw = train_df[train_df["sale_date"] < cutoff_date].copy()
    va_raw = train_df[train_df["sale_date"] >= cutoff_date].copy()

    # Chronological order matters: the CV folds in src/train_model.py are time-ordered.
    tr_raw = tr_raw.sort_values(["sale_date", "store_id"]).reset_index(drop=True)
    va_raw = va_raw.sort_values(["sale_date", "store_id"]).reset_index(drop=True)

    # Fit imputation & store-level target stats strictly on the training split
    comp_median = float(tr_raw["competition_distance"].median())
    tr_eng = engineer_features(tr_raw, comp_median)
    store_stats, global_mean, global_med = compute_store_stats(tr_eng)

    tr_fe = build_features(tr_raw, comp_median, store_stats, global_mean, global_med)
    va_fe = build_features(va_raw, comp_median, store_stats, global_mean, global_med)

    X_train = tr_fe[FEATURE_COLS]
    y_train_log = np.log1p(tr_fe["sales"].values)

    X_val = va_fe[FEATURE_COLS]
    y_val_actual = va_fe["sales"].values

    artifacts = {
        "comp_median": comp_median,
        "store_stats": store_stats,
        "global_mean": global_mean,
        "global_med": global_med,
        "cutoff_date": str(cutoff_date.date()),
        "val_days": int(val_days),
    }
    return X_train, y_train_log, X_val, y_val_actual, artifacts
