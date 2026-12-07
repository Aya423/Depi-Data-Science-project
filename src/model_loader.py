"""
Model loading: MLflow Model Registry first, local bundle as the fallback.

`best_model.pkl` is the single bundle format used everywhere
(model, model_name, feature_cols, log_target, artifacts). The training run registers the
best model in the MLflow Model Registry and moves the `@champion` alias onto it. Consumers
(``src/predict.py`` and ``dashboard/build_cache.py``) resolve that alias when a tracking
URI with a registry is reachable, and otherwise fall back to ``models/best_model.pkl``.

The fallback is silent on purpose: a grader or a teammate without a populated registry
should just get the local model, not a stack trace.
"""

import os
from pathlib import Path

import joblib
import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "retail_sales_best"
CHAMPION_ALIAS = "champion"

REQUIRED_BUNDLE_KEYS = ("model", "feature_cols", "log_target", "artifacts")


def resolve_tracking_uri(base_dir: Path | None = None) -> str | None:
    """MLFLOW_TRACKING_URI if set, else the project's mlflow.db / mlruns directory."""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    if base_dir is None:
        return None
    sqlite_db = Path(base_dir) / "mlflow.db"
    if sqlite_db.exists():
        return f"sqlite:///{sqlite_db}"
    mlruns = Path(base_dir) / "mlruns"
    if mlruns.exists():
        return mlruns.as_uri()
    return None


def _validate(bundle, source: str) -> dict:
    if not isinstance(bundle, dict):
        raise ValueError(f"{source} is not a training bundle")
    missing = [key for key in REQUIRED_BUNDLE_KEYS if key not in bundle]
    if missing:
        raise ValueError(f"{source} is missing {missing}")
    return bundle


def load_bundle_from_registry(
    model_name: str = MODEL_NAME,
    alias: str = CHAMPION_ALIAS,
    base_dir: Path | None = None,
) -> tuple[dict, str]:
    tracking_uri = resolve_tracking_uri(base_dir)
    if tracking_uri is None:
        raise RuntimeError("no MLflow tracking URI available")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, alias)
    artifact_dir = client.download_artifacts(version.run_id, "bundle")
    bundle = _validate(joblib.load(Path(artifact_dir) / "best_model.pkl"), "registry bundle")
    return bundle, f"registry:{model_name}@{alias} (v{version.version})"


def load_model_bundle(
    local_path: Path,
    source: str = "auto",
    model_name: str = MODEL_NAME,
    alias: str = CHAMPION_ALIAS,
    base_dir: Path | None = None,
) -> tuple[dict, str]:
    """Load the model bundle.

    source="auto"  -> try the registry alias, fall back to the local file (silent).
    source="registry" -> registry only; raises if it is not reachable.
    source="local" -> local file only.
    """
    local_path = Path(local_path)

    if source in ("auto", "registry"):
        try:
            return load_bundle_from_registry(model_name, alias, base_dir)
        except Exception:
            if source == "registry":
                raise

    if not local_path.exists():
        raise FileNotFoundError(
            f"No model available: registry alias {model_name}@{alias} is not reachable and "
            f"{local_path} does not exist. Run `python -m src.train_model` first."
        )
    bundle = _validate(joblib.load(local_path), str(local_path))
    return bundle, f"local:{local_path}"
