# Rossmann Retail Sales Intelligence

**Initiative:** Digital Egypt Pioneers Initiative (DEPI) – Phase 5  
**Track:** IBM Data Science & AI

## Project Overview

An end-to-end retail sales intelligence platform: relational SQL analytics, exploratory
data analysis, tuned regression forecasting tracked and registered with MLflow, a batch
prediction step that produces a Kaggle submission, and dual executive dashboards built
with **Plotly/Dash** and **Streamlit**.

## Repository Structure

```text
retail-sales-intelligence/
├── .streamlit/         # Streamlit light-theme configuration
├── data/
│   ├── raw/            # Kaggle files go here (train.csv, test.csv, store.csv, sample_submission.csv)
│   ├── sample/         # Small synthetic sample so the pipeline runs without the Kaggle download
│   └── processed/      # SQLite database + submission.csv
├── sql/                # Phase 1: schema, ingestion script (CLI), KPI queries
├── notebooks/          # Phase 2 & 3: EDA and model benchmark (executed)
├── scripts/            # get_data.py (Kaggle download) and make_sample.py
├── src/
│   ├── data_preprocessing.py  # build_features() — the single source of model features
│   ├── baselines.py           # naive and seasonal-naive baselines
│   ├── train_model.py         # tuning + training + registry
│   ├── evaluate.py            # MAE / RMSE / R2 / RMSPE + re-scoring CLI
│   ├── model_loader.py        # registry @champion first, local bundle fallback
│   └── predict.py             # writes submission.csv (Id, Sales)
├── models/             # best_model.pkl (model + feature list + training artifacts)
├── dashboard/          # Phase 4: Dash + Streamlit dashboards and the cache builder
├── docs/               # documentation + generated benchmark report
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Environment (Python 3.10, versions pinned)

```bash
conda create -n retail_env python=3.10 -y
conda activate retail_env
pip install -r requirements.txt
```

### 2. Data

Full run (needs a Kaggle account, ~119 MB):

```bash
python scripts/get_data.py          # downloads with the Kaggle CLI, or prints exact manual steps
```

Fast demo without Kaggle (bundled synthetic sample, 40 stores × 120 days):

```bash
python sql/02_ingest_data.py --raw-dir data/sample --db data/processed/retail_sales.db
```

`data/sample/README.md` explains what the sample is and is not.

### 3. Phase 1 — database

```bash
python sql/02_ingest_data.py                       # data/raw -> data/processed/retail_sales.db
python sql/02_ingest_data.py --raw-dir X --db Y    # explicit paths
```

### 4. Phase 3 — tune, train, benchmark, register

```bash
python -m src.train_model                 # Optuna search, 8 trials per family, registers @champion
python -m src.train_model --fast          # quick check: 2 trials, 20k tuning rows, refit capped at 150k
python -m src.train_model --no-tune       # skip the search, train the default configurations
python -m src.train_model --trials 20     # deeper search
python -m src.train_model --rf-trials 4   # cheaper Random Forest search, full-size refit
python -m src.train_model --max-train-rows 300000   # cap the refit size
python -m src.train_model --clamp none    # no refit clamps (alias: --no-clamp)
python -m src.evaluate                    # re-score the saved model on the held-out window
python -m src.predict                     # writes data/processed/submission.csv (Id, Sales)
```

`train_model` writes `models/best_model.pkl`, `docs/Model_Benchmark_Report.md`, an MLflow
parent run with one child run per model family, and the `retail_sales_best@champion`
registry entry. It prints a line per search trial, the clamps applied before the refit, and
how long each refit took.

**Runtime.** The search runs on `--tune-sample-rows` rows (default 200k), the refit runs on
the whole training window. Search-derived parameters are clamped before the refit
(Random Forest <=150 trees, depth <=22, max_samples <=0.6; LightGBM <=800 trees, <=63 leaves;
Decision Tree depth <=22) so one unlucky trial cannot turn the refit into an hour-long job.
Pass `--clamp none` (or `--no-clamp`) to refit with the search parameters as-is, and
`--rf-trials N` to give Random Forest its own, smaller trial budget so only the refit is
full-size. Unclamped Random Forest can take several minutes to refit; the run prints a note
when it starts.
On the full ~800k-row training set expect roughly 10-15 minutes; `--fast` finishes in about
a minute. MLflow autologging runs with `log_datasets=False`, because its default dataset
digesting alone took over 90 seconds per fit at 150k rows.

### 5. Phase 4 — dashboards

```bash
python dashboard/build_cache.py \
    --db data/processed/retail_sales.db \
    --model models/best_model.pkl \
    --report docs/Model_Benchmark_Report.md \
    --out dashboard/dashboard_cache.pkl

python dashboard/app.py                     # http://127.0.0.1:8050
streamlit run dashboard/streamlit_app.py    # http://localhost:8501
```

## How the model is chosen

- **Split:** the last 42 days of history are held out; nothing from that window is used in
  training or in the search.
- **Search:** Optuna (TPE) over each family's space, scored by chronological
  `TimeSeriesSplit(3)` RMSE. Without Optuna installed it falls back to
  `RandomizedSearchCV`. The search can run on a subsample of training rows
  (`--tune-sample-rows`, default 200k) so it stays practical on the full 1M-row dataset.
- **Reported score:** each tuned pipeline is refit on the whole training window and scored
  once on the held-out window. That is the test score in the report.
- **Baselines:** naive (last known value per store) and seasonal naive (same weekday last
  week) are scored on the same held-out rows, and the report states the percentage
  improvement over each. This is the evidence for the "10% better than baseline"
  requirement (NFR-1).
- **Tracking:** one MLflow parent run per tuning session with a nested child run per model
  family; MLflow autologging records the final refit of each family.

## Model registry and the `@champion` alias

`train_model` registers the best run as `retail_sales_best` and moves the `champion` alias
onto that version. `src/predict.py` and `dashboard/build_cache.py` load
`models:/retail_sales_best@champion` when a tracking URI with a registry is reachable, and
otherwise fall back silently to `models/best_model.pkl`.

Tracking URI resolution order: `MLFLOW_TRACKING_URI`, then the project's `mlflow.db`, then
`mlruns/`. Pass `--model-source registry|local|auto` (default `auto`) to force one path.
The dashboard shows which one was used in the Model Performance tab.

## Dashboards

1. **Overview:** network revenue, customers, average basket, daily trend, store-type share, monthly breakdown.
2. **Stores Analysis:** top/bottom 10 stores, competition-distance scatter, searchable store directory.
3. **Promo & Seasonality:** promo lift by store type, day-of-week patterns, month × weekday heatmap, holiday performance.
4. **Demand Forecast:** actual vs. predicted on the validation window, the test-period forecast, residuals.
5. **Model Performance:** validation RMSPE, benchmark table (models + baselines), top 15 features, model source.

Tabs 2, 3 and 5 read full-period aggregates from the cache, so the global date and promo
filters only change the Overview tab.

## Reproducibility notes

- `data/processed/submission.csv` in this repository was generated from the **sample**
  dataset. Re-run `python -m src.predict` after training on the real Kaggle data before
  submitting anything to Kaggle.
- `notebooks/03_modeling_benchmark.ipynb` is executed; its outputs come from the sample run
  (stated in its first cell).
- `mlflow.db`, `mlruns/`, model pickles and the dashboard cache stay out of Git; the
  registry and the cache are rebuilt by the commands above.

## Git Branching Strategy

- `main`: stable, submission-ready
- `dev`: integration branch for completed features
- `feature/<name>`: individual phase branches, reviewed before merging
