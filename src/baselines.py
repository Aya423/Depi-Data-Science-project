"""
Phase 3: Naive forecasting baselines

Two reference forecasts scored on exactly the same held-out window as the ML models:

- Naive: the last sales value observed for each store before the window.
- Seasonal naive: the same store's sales on the same weekday one week earlier (t-7),
  falling back to the naive value where a week of history is not available.

These are the baselines the project documentation requires the models to beat
(NFR-1: at least 10% better on RMSE/MAE). They need no training.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def load_history(db_path: Path) -> pd.DataFrame:
    query = "SELECT store_id, sale_date, sales, open FROM sales ORDER BY store_id, sale_date"
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    return df


def baseline_predictions(db_path: Path, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Return the validation rows with naive / seasonal-naive predictions attached."""
    history = load_history(db_path)

    # Last known sales per store strictly before the validation window.
    before = history[history["sale_date"] < cutoff]
    last_value = (
        before.sort_values("sale_date")
        .groupby("store_id")["sales"]
        .last()
        .rename("naive")
    )

    # Lookup for the same weekday one week earlier (uses actuals from inside the window too,
    # which is exactly what a seasonal-naive forecast has available at that point).
    lookup = history.set_index(["store_id", "sale_date"])["sales"]

    window = history[history["sale_date"] >= cutoff].copy()
    window["naive"] = window["store_id"].map(last_value)

    week_before = window["sale_date"] - pd.Timedelta(days=7)
    keys = pd.MultiIndex.from_arrays([window["store_id"], week_before])
    window["seasonal_naive"] = lookup.reindex(keys).to_numpy()

    window["naive"] = window["naive"].fillna(0.0)
    window["seasonal_naive"] = window["seasonal_naive"].fillna(window["naive"])

    # Closed days carry no sales, for the baselines as well as for the models.
    closed = window["open"].to_numpy() == 0
    window.loc[closed, ["naive", "seasonal_naive"]] = 0.0
    return window


def score_baselines(db_path: Path, cutoff: pd.Timestamp, compute_metrics) -> list[dict]:
    """Score both baselines on the same rows the models are validated on (open days with sales)."""
    window = baseline_predictions(db_path, cutoff)
    window = window[(window["open"] == 1) & (window["sales"] > 0)]

    y_true = window["sales"].to_numpy()
    rows = []
    for label, column in (
        ("Naive (last known value)", "naive"),
        ("Seasonal naive (same weekday last week)", "seasonal_naive"),
    ):
        metrics = compute_metrics(y_true, window[column].to_numpy())
        rows.append({"Model": label, **metrics, "Train_Time_s": 0.0})
    return rows


def improvement_pct(baseline_value: float, model_value: float) -> float:
    """How much lower the model's error is than the baseline's, in percent."""
    if not baseline_value:
        return float("nan")
    return float((baseline_value - model_value) / baseline_value * 100.0)
