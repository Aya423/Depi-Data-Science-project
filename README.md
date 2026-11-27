# Retail Demand & Sales Intelligence Platform

**Initiative:** Digital Egypt Pioneers Initiative (DEPI) – Phase 5  
**Track:** IBM Data Science & AI

## Project Overview
An end-to-end retail sales intelligence platform combining relational SQL analytics, exploratory data analysis (EDA), supervised regression forecasting (tracked with MLflow), an interactive Plotly/Dash dashboard, and an optional FastAPI prediction service.

## Repository Structure
```text
retail-sales-intelligence/
├── data/
│   ├── raw/            # Place train.csv, test.csv, store.csv, sample_submission.csv here
│   └── processed/      # SQLite database (retail_sales.db) & cleaned datasets
├── sql/                # Phase 1: Schema, ingestion script, and KPI queries
├── notebooks/          # Phase 2 & 3: EDA, preprocessing, and modeling notebooks
├── src/                # Modular Python scripts & optional FastAPI service
├── models/             # Serialized trained models
├── dashboard/          # Phase 4: Plotly/Dash interactive dashboard
├── docs/               # Project documentation and reports
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start — Phase 1 (Database & SQL)

### 1. Environment Setup (using `uv` or `pip`)
```bash
# Option A: Using uv (recommended)
uv venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# Option B: Using standard pip
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Place Raw Data
Copy `train.csv`, `test.csv`, `store.csv`, and `sample_submission.csv` into `data/raw/`.

### 3. Build & Populate the Relational Database
```bash
python sql/02_ingest_data.py
```

### 4. Run Analytical SQL Queries
Execute the queries in `sql/03_kpi_and_analytics.sql` against `data/processed/retail_sales.db`.

## Git Branching Strategy
- `main`: Stable production-ready releases
- `dev`: Integration branch for completed features
- `feature/<name>`: Individual phase/feature branches with peer review before merging
