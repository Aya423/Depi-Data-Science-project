# Rossmann Retail Sales Intelligence

**Initiative:** Digital Egypt Pioneers Initiative (DEPI) – Phase 5  
**Track:** IBM Data Science & AI

## Project Overview

An end-to-end retail sales intelligence platform: relational SQL analytics, exploratory
data analysis, supervised regression forecasting tracked with MLflow, a batch prediction
step that produces a Kaggle submission, and dual executive dashboards built with
**Plotly/Dash** and **Streamlit**.

## Repository Structure

```text
retail-sales-intelligence/
├── data/
│   ├── raw/            # Place train.csv, test.csv, store.csv, sample_submission.csv here
│   └── processed/      # SQLite database (retail_sales.db) & submission.csv
├── sql/                # Phase 1: schema, ingestion script, and KPI queries
├── notebooks/          # Phase 2 & 3: EDA and modelling notebooks
├── src/                # Phase 3: preprocessing, training, evaluation, batch prediction
│   ├── data_preprocessing.py  # build_features() — the single source of model features
│   ├── train_model.py         # trains 4 models, logs to MLflow, saves best_model.pkl
│   ├── evaluate.py            # MAE / RMSE / R2 / RMSPE metrics + re-scoring CLI
│   └── predict.py             # writes submission.csv (Id, Sales) from test data
├── models/             # best_model.pkl (model + feature list + training artifacts)
├── dashboard/          # Phase 4: Dash + Streamlit dashboards and the cache builder
│   ├── .streamlit/         # Streamlit light-theme configuration (config.toml)
│   ├── assets/style.css
│   ├── app.py                 # Plotly/Dash executive dashboard
│   ├── streamlit_app.py       # Streamlit executive dashboard
│   └── build_cache.py         # precomputes aggregates and forecasts into dashboard_cache.pkl
├── docs/               # Project documentation and the generated benchmark report
├── .gitignore
├── requirements.txt
└── README.md
```

## End-to-End Quick Start

### 1. Environment setup

Python 3.10 is assumed. Versions are pinned in `requirements.txt`.

```bash
# conda (what this project was developed on)
conda create -n retail_env python=3.10 -y
conda activate retail_env
pip install -r requirements.txt

# or plain venv
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Place raw data

Copy `train.csv`, `test.csv`, `store.csv`, and `sample_submission.csv` into `data/raw/`.

### 3. Phase 1 — Build and populate the database

```bash
python sql/02_ingest_data.py
```

Optional: run the KPI queries in `sql/03_kpi_and_analytics.sql` against
`data/processed/retail_sales.db`.

### 4. Phase 3 — Train, benchmark, and score

```bash
# trains Ridge / Decision Tree / Random Forest / LightGBM, logs runs to MLflow,
# writes models/best_model.pkl and docs/Model_Benchmark_Report.md
python -m src.train_model

# re-scores the saved model on the held-out window (metrics only)
python -m src.evaluate

# writes data/processed/submission.csv with columns Id,Sales
python -m src.predict
```

`best_model.pkl` is a bundle: `model`, `model_name`, `feature_cols`, `log_target`, and
`artifacts` (competition-distance median, store-level sales statistics, global fallbacks).
Every later step reads those artifacts instead of rebuilding features on its own.

Optional MLflow UI:

```bash
mlflow ui    # http://127.0.0.1:5000
```

### 5. Phase 4 — Build the dashboard cache and launch a dashboard

```bash
# explicit paths; nothing is discovered by globbing
python dashboard/build_cache.py \
    --db data/processed/retail_sales.db \
    --model models/best_model.pkl \
    --report docs/Model_Benchmark_Report.md \
    --out dashboard/dashboard_cache.pkl
```

Plotly/Dash app:

```bash
python dashboard/app.py          # http://127.0.0.1:8050
```

Streamlit app (run from inside the dashboard folder; the theme config lives in `dashboard/.streamlit/config.toml`):

```bash
cd dashboard
streamlit run streamlit_app.py    # http://localhost:8501
```


## Dashboard Modules

1. **Overview:** network revenue, customers, average basket, daily trend, store-type share, monthly breakdown.
2. **Stores Analysis:** top/bottom 10 stores, competition-distance scatter, searchable store directory.
3. **Promo & Seasonality:** promo lift by store type, day-of-week patterns, month × weekday heatmap, holiday performance.
4. **Demand Forecast:** actual vs. predicted on the validation window, the future test-period forecast, and residuals.
5. **Model Performance:** validation RMSPE, the multi-model benchmark table, and top 15 feature importances.

Note: tabs 2, 3 and 5 read full-period aggregates from the cache, so the global date and
promo filters only change the Overview tab.

## Git Branching Strategy

- `main`: stable, submission-ready
- `dev`: integration branch for completed features
- `feature/<name>`: individual phase branches, reviewed before merging
