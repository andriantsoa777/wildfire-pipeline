"""Copy the registered models out of MLflow into the folder models/, for the application.

python -m wildfire_pipeline.export_models

The application has no access to the MLflow database on the laptop. It reads small files that
are committed to Git: each model, a card saying where it comes from, and the two data samples
the monitoring compares (TP6).
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from wildfire_pipeline import features
from wildfire_pipeline.config import PROJECT_ROOT, load_config
from wildfire_pipeline.train import CLASSIFIER_NAME, CLUSTERING_NAME, TRACKING_URI, load_sequences

logger = logging.getLogger("wildfire_pipeline")
MODELS_DIR = PROJECT_ROOT / "models"
REFERENCE_NAME = "training_reference.parquet"  # a sample of the training years
NEW_DATA_NAME = "new_data.parquet"  # the most recent sequences, never used to train or choose
REFERENCE_ROWS = 5_000
DATA_COLUMNS = ["date_ref", "latitude", "longitude", "ignition", *features.CLASSIFIER_FEATURES]


def export(name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Save the latest registered version of `name` as models/<name>.joblib with a JSON card."""
    client = mlflow.MlflowClient()
    version = max(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    run = client.get_run(version.run_id)
    model = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    joblib.dump(model, model_path, compress=3)
    card = {
        "name": name,
        "version": int(version.version),
        "run_id": version.run_id,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "params": dict(run.data.params),
        "metrics": {key: round(value, 4) for key, value in run.data.metrics.items()},
    }
    (models_dir / f"{name}.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    logger.info("exported %s version %s to %s", name, version.version, model_path)
    return model_path


def export_monitoring_data(models_dir: Path = MODELS_DIR) -> None:
    """Save a fixed sample of the training years and the whole "new" period, for TP6."""
    config = load_config()
    train, _, new = features.time_split(load_sequences(), config.test_from, config.new_from)
    reference = train.sample(REFERENCE_ROWS, random_state=config.random_state).sort_values(
        "date_ref", kind="stable"
    )
    for table, file_name in [(reference, REFERENCE_NAME), (new, NEW_DATA_NAME)]:
        path = models_dir / file_name
        table[DATA_COLUMNS].reset_index(drop=True).to_parquet(path, index=False)
        logger.info(
            "exported %d sequences (%s -> %s) to %s",
            len(table),
            table["date_ref"].min().date(),
            table["date_ref"].max().date(),
            path,
        )


def load_monitoring_data(models_dir: Path = MODELS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (
        pd.read_parquet(models_dir / REFERENCE_NAME),
        pd.read_parquet(models_dir / NEW_DATA_NAME),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    for name in (CLASSIFIER_NAME, CLUSTERING_NAME):
        export(name)
    export_monitoring_data()


if __name__ == "__main__":
    main()
