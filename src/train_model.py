"""
Phase 3: Hyperparameter tuning, training, benchmarking & MLflow tracking

Flow
----
1. Time-based split: the last `--val-days` days of history are held out.
2. For each model family (Ridge, Decision Tree, Random Forest, LightGBM) a hyperparameter
   search runs under an MLflow **child run** of one **parent tuning run**. The search is
   Optuna (TPE) when available, otherwise RandomizedSearchCV, scored with a chronological
   TimeSeriesSplit cross-validation on the training window.
3. The tuned pipeline is refit on the whole training window and scored once on the held-out
   window; that number is the model's test score.
4. Two naive baselines are scored on the same held-out rows, so the "10% better than
   baseline" requirement (NFR-1) is measured rather than claimed.
5. The best model is saved as models/best_model.pkl (unchanged bundle format), logged as an
   artifact, registered in the MLflow Model Registry and moved to the @champion alias.

Usage:
    python -m src.train_model [--db PATH] [--trials 8] [--no-tune] [--no-register]
"""

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlflow.tracking import MlflowClient
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.baselines import improvement_pct, score_baselines
from src.data_preprocessing import CAT_FEATURES, FEATURE_COLS, NUM_FEATURES, prepare_train_val_split
from src.evaluate import compute_metrics, compute_metrics_from_predictions
from src.model_loader import CHAMPION_ALIAS, MODEL_NAME, resolve_tracking_uri

DEFAULT_DB = BASE_DIR / "data" / "processed" / "retail_sales.db"
DEFAULT_MODEL_DIR = BASE_DIR / "models"
DEFAULT_DOCS_DIR = BASE_DIR / "docs"

LOG_TARGET = True  # models are trained on log1p(sales); predictions are expm1'd back

try:  # Optuna is preferred; RandomizedSearchCV keeps the script usable without it.
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:  # pragma: no cover - exercised only without optuna installed
    HAS_OPTUNA = False


# --------------------------------------------------------------------------- pipelines
def build_pipeline(name: str, params: dict | None = None) -> Pipeline:
    params = params or {}
    linear_prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    tree_prep = ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ])

    if name == "Ridge_Regression":
        pipe = Pipeline([("prep", linear_prep), ("model", Ridge(random_state=42))])
    elif name == "Decision_Tree":
        pipe = Pipeline([("prep", tree_prep), ("model", DecisionTreeRegressor(random_state=42))])
    elif name == "Random_Forest":
        # Defaults are bounded on purpose: unbounded depth/tree count on ~800k rows is what
        # makes a full refit run for an hour.
        pipe = Pipeline([("prep", tree_prep), ("model", RandomForestRegressor(
            n_estimators=100, max_depth=20, min_samples_leaf=10, max_samples=0.6,
            n_jobs=-1, random_state=42))])
    elif name == "LightGBM":
        pipe = Pipeline([("prep", tree_prep), ("model", LGBMRegressor(
            n_estimators=600, learning_rate=0.08, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42, verbose=-1))])
    else:
        raise ValueError(f"Unknown model: {name}")
    if params:
        pipe.set_params(**params)
    return pipe


MODEL_NAMES = ["Ridge_Regression", "Decision_Tree", "Random_Forest", "LightGBM"]


def trials_for(name: str, args) -> int:
    """Trials for one family: --rf-trials can keep the Random Forest search cheap."""
    if args.no_tune:
        return 0
    if name == "Random_Forest" and args.rf_trials is not None:
        return args.rf_trials
    return args.trials


def clamp_for_refit(name: str, params: dict) -> tuple[dict, list[str]]:
    """Keep search-derived parameters inside bounds that stay affordable on the full window.

    The search runs on a subsample, so a 300-tree / depth-30 Random Forest looks cheap there
    and then takes tens of minutes to refit on 800k rows. The clamps are logged, never silent.
    """
    p = dict(params)
    notes: list[str] = []

    def cap(key: str, limit) -> None:
        full = f"model__{key}"
        if p.get(full) is not None and p[full] > limit:
            notes.append(f"{key} {p[full]} -> {limit}")
            p[full] = limit

    def floor(key: str, limit) -> None:
        full = f"model__{key}"
        if p.get(full) is not None and p[full] < limit:
            notes.append(f"{key} {p[full]} -> {limit}")
            p[full] = limit

    if name == "Random_Forest":
        cap("n_estimators", 150)
        cap("max_depth", 22)
        floor("min_samples_leaf", 10)
        if p.get("model__max_samples") is None or p.get("model__max_samples", 0) > 0.6:
            notes.append(f"max_samples {p.get('model__max_samples')} -> 0.6")
            p["model__max_samples"] = 0.6
    elif name == "LightGBM":
        cap("n_estimators", 800)
        cap("num_leaves", 63)
    elif name == "Decision_Tree":
        cap("max_depth", 22)
    return p, notes


def suggest_params(name: str, trial) -> dict:
    """Optuna search space (keys are sklearn pipeline parameter names)."""
    if name == "Ridge_Regression":
        return {"model__alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}
    if name == "Decision_Tree":
        return {
            "model__max_depth": trial.suggest_int("max_depth", 6, 30),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
        }
    if name == "Random_Forest":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "model__max_depth": trial.suggest_int("max_depth", 10, 30),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "model__max_samples": trial.suggest_float("max_samples", 0.3, 0.9),
        }
    return {  # LightGBM
        "model__n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "model__learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "model__num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
    }


FALLBACK_SPACES = {
    "Ridge_Regression": {"model__alpha": loguniform(1e-3, 100.0)},
    "Decision_Tree": {"model__max_depth": randint(6, 30), "model__min_samples_leaf": randint(5, 100)},
    "Random_Forest": {
        "model__n_estimators": randint(50, 300),
        "model__max_depth": randint(10, 30),
        "model__min_samples_leaf": randint(5, 50),
        "model__max_samples": uniform(0.3, 0.6),
    },
    "LightGBM": {
        "model__n_estimators": randint(300, 1200),
        "model__learning_rate": loguniform(0.02, 0.2),
        "model__num_leaves": randint(15, 127),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
    },
}


# --------------------------------------------------------------------------- tuning
def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def cross_validated_rmse(name: str, params: dict, folds, X, y_log, y_true) -> float:
    scores = []
    for train_idx, val_idx in folds:
        pipe = build_pipeline(name, params)
        pipe.fit(X.iloc[train_idx], y_log[train_idx])
        preds = np.clip(np.expm1(pipe.predict(X.iloc[val_idx])), 0, None)
        scores.append(_rmse(y_true[val_idx], preds))
    return float(np.mean(scores))


def tune_model(name, X, y_log, y_true, folds, trials, seed, progress: bool = True):
    """Search hyperparameters. Returns (best_params, cv_rmse, search_library, space_note)."""
    if trials <= 0:
        return {}, float("nan"), "defaults", "no search"

    if HAS_OPTUNA:
        started = time.perf_counter()

        def objective(trial):
            return cross_validated_rmse(name, suggest_params(name, trial), folds, X, y_log, y_true)

        def report(study, trial):
            if progress:
                print(f"          trial {trial.number + 1}/{trials}: cv_rmse={trial.value:,.2f} "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=trials, callbacks=[report])
        best_params = {f"model__{key}": value for key, value in study.best_params.items()}
        return best_params, float(study.best_value), "optuna", f"TPE, {trials} trials"

    search = RandomizedSearchCV(
        estimator=build_pipeline(name),
        param_distributions=FALLBACK_SPACES[name],
        n_iter=trials,
        cv=folds,
        scoring="neg_root_mean_squared_error",
        random_state=seed,
        n_jobs=-1,
        refit=False,
        verbose=1 if progress else 0,
    )
    search.fit(X, y_log)
    return dict(search.best_params_), float(-search.best_score_), "randomized_searchcv", f"{trials} samples (log-scale RMSE)"


# --------------------------------------------------------------------------- registry
def register_champion(run_id: str, model_name: str, version_note: str) -> str:
    """Register the run's model and move @champion onto the new version."""
    client = MlflowClient()
    registered = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=model_name)
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, registered.version)
    client.update_model_version(name=model_name, version=registered.version, description=version_note)
    return str(registered.version)


# --------------------------------------------------------------------------- reporting
def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join([header, sep] + rows)


def write_report(path: Path, args, cutoff: str, results: pd.DataFrame, best_row: pd.Series,
                 baselines: pd.DataFrame, search_note: str) -> None:
    naive = baselines[baselines["Model"].str.startswith("Naive")].iloc[0]
    seasonal = baselines[baselines["Model"].str.startswith("Seasonal")].iloc[0]
    table = df_to_markdown_table(pd.concat([results, baselines], ignore_index=True))

    text = (
        "# Phase 3: Model Evaluation & Benchmarking Report\n\n"
        f"- **Validation Split:** last {args.val_days} days held out (cutoff `{cutoff}`)\n"
        f"- **Model Selection:** {search_note}\n"
        "- **Reported Score:** the held-out window below is the test score; CV scores live in the MLflow runs\n"
        f"- **Best Model:** `{best_row['Model']}` (test RMSE = `{best_row['RMSE']:.2f}`)\n"
        "- **Target Transform:** log1p(sales); predictions returned with expm1\n\n"
        "## Models vs. naive baselines\n\n"
        f"{table}\n\n"
        "Baselines are scored on the same held-out rows as the models (open store-days with sales > 0).\n\n"
        "## Improvement over baselines (NFR-1 asks for at least 10%)\n\n"
        f"- vs. naive (last known value): RMSE {improvement_pct(naive['RMSE'], best_row['RMSE']):.1f}% lower, "
        f"MAE {improvement_pct(naive['MAE'], best_row['MAE']):.1f}% lower\n"
        f"- vs. seasonal naive (same weekday last week): RMSE {improvement_pct(seasonal['RMSE'], best_row['RMSE']):.1f}% lower, "
        f"MAE {improvement_pct(seasonal['MAE'], best_row['MAE']):.1f}% lower\n"
    )
    path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- CLI
def fit_with_autolog(pipe, X, y, enabled: bool = True):
    """Fit with MLflow autologging on, then switch autolog back off.

    Autolog stays off during the search so the hundreds of CV fits do not flood the run
    with conflicting parameters; it records the final refit instead.

    log_datasets must stay False: MLflow's default dataset logging digests the whole
    training frame on every fit, which took over 90 seconds on 150k rows and is the main
    reason a full 800k-row run appears to hang.
    """
    if not enabled:
        return pipe.fit(X, y)
    autolog_kwargs = dict(
        log_models=False,
        log_datasets=False,
        log_input_examples=False,
        log_model_signatures=False,
        silent=True,
    )
    mlflow.sklearn.autolog(**autolog_kwargs)
    mlflow.lightgbm.autolog(**autolog_kwargs)
    try:
        pipe.fit(X, y)
    finally:
        mlflow.autolog(disable=True)
    return pipe


def log_pipeline(pipe) -> None:
    """Log the fitted pipeline under the artifact path "model".

    MLflow renamed the argument (artifact_path -> name) in 3.x; support both.
    """
    try:
        mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
    except TypeError:
        mlflow.sklearn.log_model(pipe, artifact_path="model", serialization_format="cloudpickle")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Tune, train, benchmark and register the retail sales models.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--val-days", type=int, default=42)
    parser.add_argument("--trials", type=int, default=8, help="Hyperparameter trials per model family (0 = no search)")
    parser.add_argument("--cv-splits", type=int, default=3, help="Chronological CV folds used for model selection")
    parser.add_argument("--tune-sample-rows", type=int, default=200_000,
                        help="Chronological subsample of training rows used for the search (0 = all rows)")
    parser.add_argument("--model-name", default=MODEL_NAME, help="MLflow registered model name")
    parser.add_argument("--no-register", action="store_true", help="Skip MLflow Model Registry registration")
    parser.add_argument("--no-tune", action="store_true", help="Skip the search and train the default configurations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=0,
                        help="Refit on the most recent N training rows only (0 = all). For quick checks.")
    parser.add_argument("--clamp", choices=["safe", "none"], default="safe",
                        help="Refit parameter clamps: 'safe' (default, bounded cost) or 'none' (full capacity)")
    parser.add_argument("--no-clamp", action="store_true", help="Alias for --clamp none")
    parser.add_argument("--rf-trials", type=int, default=None,
                        help="Trials for Random Forest only; the other families use --trials")
    parser.add_argument("--no-autolog", action="store_true",
                        help="Skip MLflow autologging of the final refit (explicit logging still happens)")
    parser.add_argument("--fast", action="store_true",
                        help="Quick end-to-end check: 2 trials, 2 CV folds, 20k tuning rows, 150k refit rows")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.db.exists():
        raise SystemExit(f"Database not found: {args.db}\nRun `python sql/02_ingest_data.py` first.")

    if args.no_clamp:
        args.clamp = "none"

    if args.fast:
        args.trials = min(args.trials, 2)
        args.cv_splits = min(args.cv_splits, 2)
        args.tune_sample_rows = min(args.tune_sample_rows or 20_000, 20_000)
        args.max_train_rows = args.max_train_rows or 150_000
        print("[fast] 2 trials, 2 CV folds, 20k tuning rows, refit capped at 150k rows", flush=True)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.docs_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = resolve_tracking_uri(BASE_DIR)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    print("[1/4] Preparing train/validation split from SQLite DB...", flush=True)
    X_train, y_train_log, X_val, y_val_actual, artifacts = prepare_train_val_split(args.db, val_days=args.val_days)
    y_train_actual = np.expm1(y_train_log)
    print(f"      Train rows: {len(X_train):,} | Val rows: {len(X_val):,} (Cutoff: {artifacts['cutoff_date']})", flush=True)

    # The refit runs on the whole training window unless it is capped (--max-train-rows).
    if args.max_train_rows and args.max_train_rows < len(X_train):
        X_fit = X_train.iloc[-args.max_train_rows:]
        y_fit_log = y_train_log[-args.max_train_rows:]
        print(f"      Refit rows capped at {len(X_fit):,} (most recent)", flush=True)
    else:
        X_fit, y_fit_log = X_train, y_train_log

    # Chronological folds over the training window; the held-out window is never touched.
    if args.tune_sample_rows and args.tune_sample_rows < len(X_train):
        rng = np.random.default_rng(args.seed)
        sample_idx = np.sort(rng.choice(len(X_train), size=args.tune_sample_rows, replace=False))
        X_tune = X_train.iloc[sample_idx].reset_index(drop=True)
        y_tune_log = y_train_log[sample_idx]
        y_tune_actual = y_train_actual[sample_idx]
        tune_note = f"{args.tune_sample_rows:,}-row subsample of the training window"
    else:
        X_tune, y_tune_log, y_tune_actual = X_train, y_train_log, y_train_actual
        tune_note = "full training window"

    tune_folds = list(TimeSeriesSplit(n_splits=args.cv_splits).split(X_tune))
    trials = 0 if args.no_tune else args.trials
    search_library = "optuna" if HAS_OPTUNA else "randomized_searchcv"
    per_family = ", ".join(f"{name.split('_')[0]}={trials_for(name, args)}" for name in MODEL_NAMES)
    search_note = (
        ("no search (default configurations)" if not any(trials_for(n, args) for n in MODEL_NAMES)
         else f"{search_library} trials ({per_family})")
        + f" scored with TimeSeriesSplit({args.cv_splits}) RMSE on a {tune_note}; refit clamps: {args.clamp}"
    )

    mlflow.set_experiment("Retail_Sales_Forecasting")
    mlflow.autolog(disable=True)  # only the final refit is autologged

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    results = []
    best = {"rmse": float("inf"), "name": None, "pipe": None, "run_id": None, "params": {}, "cv": float("nan")}

    print(f"[2/4] Tuning & training ({search_note})...", flush=True)
    with mlflow.start_run(run_name=f"tuning_{stamp}") as parent_run:
        mlflow.log_params({
            "val_days": args.val_days,
            "cv_splits": args.cv_splits,
            "trials": trials,
            "search_library": "none" if trials == 0 else search_library,
            "tune_sample_rows": args.tune_sample_rows,
            "seed": args.seed,
            "log_target": LOG_TARGET,
        })

        for name in MODEL_NAMES:
            with mlflow.start_run(run_name=name, nested=True) as child_run:
                t0 = time.perf_counter()
                model_trials = trials_for(name, args)
                if model_trials:
                    print(f"\n      [{name}] searching: {model_trials} trials x {args.cv_splits} folds "
                          f"on {len(X_tune):,} rows", flush=True)
                else:
                    print(f"\n      [{name}] no search, default configuration", flush=True)

                params, cv_rmse, library, note = tune_model(
                    name, X_tune, y_tune_log, y_tune_actual, tune_folds, model_trials, args.seed
                )
                if args.clamp == "safe":
                    params, clamp_notes = clamp_for_refit(name, params)
                else:
                    clamp_notes = []
                if clamp_notes:
                    print(f"          refit clamps applied: {', '.join(clamp_notes)}", flush=True)
                elif args.clamp == "none":
                    print("          refit clamps off: using the search parameters as-is", flush=True)
                if model_trials:
                    print(f"          best cv_rmse={cv_rmse:,.2f}", flush=True)
                if args.clamp == "none" and name == "Random_Forest" and (params.get("model__n_estimators") or 0) > 150:
                    print("          note: a full-size Random Forest refit can take several minutes", flush=True)
                # Tuned params are logged before the fit: autolog then records the same
                # values, and MLflow refuses to change a param once it is set.
                # Prefixed keys: autolog also records the pipeline's own params during fits,
                # and MLflow refuses to change a param value once it is logged.
                mlflow.log_params({f"tuned_{k}": v for k, v in params.items()}
                                  | {"search": library, "search_note": note,
                                     "refit_rows": len(X_fit), "refit_clamp_mode": args.clamp,
                                     "refit_clamps": "; ".join(clamp_notes) or "none"})
                print(f"          refitting on {len(X_fit):,} rows...", flush=True)
                pipe = build_pipeline(name, params)
                refit_started = time.perf_counter()
                fit_with_autolog(pipe, X_fit, y_fit_log, enabled=not args.no_autolog)
                print(f"          refit done in {time.perf_counter() - refit_started:.1f}s", flush=True)
                preds_log = pipe.predict(X_val)
                elapsed = round(time.perf_counter() - t0, 2)

                metrics = compute_metrics(y_val_actual, preds_log)
                mlflow.log_metrics({"cv_rmse": cv_rmse, **{f"test_{k.lower()}": v for k, v in metrics.items()}})
                mlflow.log_metric("train_time_sec", elapsed)
                log_pipeline(pipe)

                results.append({"Model": name, **metrics, "Train_Time_s": elapsed})
                print(f"      {name:18s} | cv_rmse={cv_rmse:8.2f} | test RMSE={metrics['RMSE']:7.2f} | "
                      f"R2={metrics['R2']:.4f} | RMSPE={metrics['RMSPE']:.4f} | {elapsed}s", flush=True)

                if metrics["RMSE"] < best["rmse"]:
                    best.update({"rmse": metrics["RMSE"], "name": name, "pipe": pipe,
                                 "run_id": child_run.info.run_id, "params": params, "cv": cv_rmse})

        results_df = pd.DataFrame(results).sort_values("RMSE")

        print("[3/4] Scoring naive baselines on the same held-out window...", flush=True)
        baseline_rows = score_baselines(args.db, pd.Timestamp(artifacts["cutoff_date"]),
                                        compute_metrics_from_predictions)
        baselines_df = pd.DataFrame(baseline_rows)
        for row in baseline_rows:
            mlflow.log_metric(f"baseline_rmse_{row['Model'].split()[0].lower()}", row["RMSE"])
            print(f"      {row['Model']:42s} | RMSE={row['RMSE']:7.2f} | MAE={row['MAE']:7.2f}")

        mlflow.log_metric("best_test_rmse", best["rmse"])
        mlflow.set_tag("best_model", best["name"])

        print("[4/4] Saving the best model bundle, report and registry entry...", flush=True)
        model_path = args.model_dir / "best_model.pkl"
        bundle = {
            "model": best["pipe"],
            "model_name": best["name"],
            "feature_cols": list(FEATURE_COLS),
            "log_target": LOG_TARGET,
            "artifacts": artifacts,
            "params": best["params"],
            "cv_rmse": best["cv"],
            "test_metrics": compute_metrics(y_val_actual, best["pipe"].predict(X_val)),
            "mlflow_run_id": best["run_id"],
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        joblib.dump(bundle, model_path)
        print(f"      Bundle written to {model_path}")

        client = MlflowClient()
        client.log_artifact(best["run_id"], str(model_path), artifact_path="bundle")

        best_row = results_df[results_df["Model"] == best["name"]].iloc[0]
        report_path = args.docs_dir / "Model_Benchmark_Report.md"
        write_report(report_path, args, artifacts["cutoff_date"], results_df, best_row, baselines_df, search_note)
        print(f"      Benchmark report written to {report_path}")

        if args.no_register:
            print("      Registry registration skipped (--no-register).")
        else:
            try:
                version = register_champion(
                    best["run_id"], args.model_name,
                    version_note=f"{best['name']} test RMSE {best['rmse']:.2f}, cutoff {artifacts['cutoff_date']}",
                )
                print(f"      Registered {args.model_name} v{version} and moved @{CHAMPION_ALIAS} onto it.")
            except Exception as exc:  # registry is optional; never block training
                print(f"      [WARNING] Registry registration failed: {exc}")

        print(f"\nBest model: {best['name']} | test RMSE {best['rmse']:.2f}")
        print(f"Improvement over naive baseline: "
              f"{improvement_pct(baselines_df.iloc[0]['RMSE'], best['rmse']):.1f}% lower RMSE")
        print(f"Parent run: {parent_run.info.run_id}")


if __name__ == "__main__":
    main()
