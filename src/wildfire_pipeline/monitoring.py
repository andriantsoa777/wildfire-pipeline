"""Watch the data and the model: is the weather fresh, complete, has it drifted? Does the
classifier still separate fire days from other days?

python -m wildfire_pipeline.monitoring            write reports/monitoring.html, .json
python -m wildfire_pipeline.monitoring --check    same, and exit with code 1 if a check fails
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import pandera.errors
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from sklearn.base import clone
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from wildfire_pipeline import features, transform, validate
from wildfire_pipeline.config import PROJECT_ROOT, load_config
from wildfire_pipeline.pipeline import WEATHER_NAME

logger = logging.getLogger("wildfire_pipeline")
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

# gridMET publishes a day one or two days later. The age is counted from the END of the last
# day: 96 hours = the normal delay of about 2 days + 2 days of failed runs before an alert.
MAX_AGE_HOURS = 96
MAX_MISSING_SHARE = 0.02  # share of (site, day) pairs absent from the last 30 days
CURRENT_DAYS = 30  # the recent period that is examined
MONITORED_COLUMNS = ["tmmx", "rmin", "vs", "vpd", "fm100", "erc"]
DRIFT_METHOD = "wasserstein"  # a distance between the two distributions: larger = more drift
MODEL_DRIFT_COLUMNS = ["tmmx", "rmin", "vpd", "erc", "fm100", "pr_sum30d", "dry_days_30d"]
MIN_ROC_AUC = 0.60  # below this on the new data, the classifier is no longer worth showing
# The clustering was chosen in TP4 with a stability of at least 0.9 and no group under 5 %.
# On the new data it must still be close: refitted there, it finds about the same groups.
MIN_CLUSTER_SHARE = 0.05
MIN_REFIT_ARI = 0.80
SEQUENCE_KEY = ["latitude", "longitude", "date_ref"]


def freshness(daily: pd.DataFrame, now: datetime | None = None) -> dict:
    """Age of the most recent day of the table, in hours since the end of that day."""
    now = now or datetime.now(UTC)
    last = pd.Timestamp(daily["date"].max())
    end_of_day = last.tz_localize("UTC") + pd.Timedelta(days=1)
    age_hours = (pd.Timestamp(now) - end_of_day).total_seconds() / 3600
    return {
        "last_date": str(last.date()),
        "age_hours": round(age_hours, 1),
        "ok": age_hours <= MAX_AGE_HOURS,
    }


def completeness(daily: pd.DataFrame, days: int = CURRENT_DAYS) -> dict:
    """Share of (site, day) pairs missing from the last `days` days, or with no ERC value."""
    end = pd.Timestamp(daily["date"].max())
    expected_days = pd.date_range(end - pd.Timedelta(days=days - 1), end, freq="D")
    sites = sorted(daily["site"].unique())
    recent = daily[daily["date"] >= expected_days[0]].dropna(subset=["erc"])
    expected = len(sites) * len(expected_days)
    present = len(recent.drop_duplicates(["site", "date"]))
    missing_share = 1 - present / expected
    return {
        "sites": len(sites),
        "expected_site_days": expected,
        "missing_site_days": expected - present,
        "missing_share": round(missing_share, 4),
        "ok": missing_share <= MAX_MISSING_SHARE,
    }


def split_reference_current(
    daily: pd.DataFrame, days: int = CURRENT_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Current = the last `days` days. Reference = the same calendar days one year earlier.

    Fire weather has seasons: December would always "drift" from August. Comparing a period
    with the same period of the previous year asks a fairer question.
    """
    end = pd.Timestamp(daily["date"].max())
    start = end - pd.Timedelta(days=days)
    current = daily[daily["date"] > start]
    one_year = pd.Timedelta(days=365)
    reference = daily[(daily["date"] > start - one_year) & (daily["date"] <= end - one_year)]
    return reference, current


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], html_path: Path
) -> dict:
    """Run Evidently on the columns, save the HTML page, return drift per column."""
    # The method is chosen explicitly. Left alone, Evidently picks a test according to the
    # number of rows, and the meaning of the score changes with it (a p-value is "drift when
    # small", a distance is "drift when large").
    report = Report([DataDriftPreset(columns=columns, method=DRIFT_METHOD), DataSummaryPreset()])
    snapshot = report.run(current[columns], reference[columns])
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    drifted = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if str(config.get("type", "")).endswith("ValueDrift"):
            value, threshold = float(metric["value"]), float(config["threshold"])
            drifted[config["column"]] = {
                "score": round(value, 4),
                "threshold": threshold,
                "drifted": value > threshold,
            }
    return drifted


def load_exported(name: str, models_dir: Path = MODELS_DIR):
    """Return (model, card) exported by export_models, or (None, None) if absent."""
    model_path, card_path = models_dir / f"{name}.joblib", models_dir / f"{name}.json"
    if not model_path.exists() or not card_path.exists():
        return None, None
    return joblib.load(model_path), json.loads(card_path.read_text(encoding="utf-8"))


def classifier_performance(new: pd.DataFrame, model, card: dict) -> dict:
    """Exercise C: scores of the exported classifier on the new data, next to its card.

    The new data (2024-2025) was never used to train or to choose the model, and its true
    labels are known: it plays the part of the days that arrive after deployment.
    ROC-AUC does not depend on the share of ignitions; PR-AUC, precision and recall do, so
    their change mixes a change of the model's quality with a change of that share.
    """
    y_true = new["ignition"]
    scores = model.predict_proba(new[features.CLASSIFIER_FEATURES])[:, 1]
    y_pred = (scores >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(y_true, scores))
    return {
        "period": [str(new["date_ref"].min().date()), str(new["date_ref"].max().date())],
        "sequences": len(new),
        "ignition_rate": round(float(y_true.mean()), 4),
        "card_ignition_rate": float(card["params"]["test_ignition_rate"]),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "card_roc_auc": card["metrics"]["roc_auc"],
        "card_pr_auc": card["metrics"]["pr_auc"],
        "card_precision": card["metrics"]["precision"],
        "card_recall": card["metrics"]["recall"],
        "min_roc_auc": MIN_ROC_AUC,
        "ok": roc_auc >= MIN_ROC_AUC,
        "model_version": card["version"],
    }


def table_quality(table: pd.DataFrame) -> dict:
    """Missing values, duplicate sequences and values out of range in a table of sequences.

    The same pandera schema as the pipeline (TP2) gives the out-of-range values: a model
    file exported from a table that the pipeline would have refused is caught here.
    """
    ordered = table.sort_values("date_ref", kind="stable").reset_index(drop=True)
    try:
        validate.validate_sequences(ordered)
        schema_problems = 0
    except pandera.errors.SchemaErrors as error:
        schema_problems = len(error.failure_cases)
    missing = int(table[features.CLASSIFIER_FEATURES + ["ignition"]].isna().sum().sum())
    duplicates = int(table.duplicated(SEQUENCE_KEY).sum())
    return {
        "rows": len(table),
        "missing_values": missing,
        "duplicate_sequences": duplicates,
        "schema_problems": schema_problems,
        "ok": missing == 0 and duplicates == 0 and schema_problems == 0,
    }


def cluster_check(model, table: pd.DataFrame, seed: int = 0) -> dict:
    """Clustering re-checked on a new period: are the groups still there?

    1. smallest group: a group that almost disappears no longer describes the weather;
    2. stability: the same algorithm refitted on the new period alone must find about the
       same groups as the exported model (adjusted Rand index between the two labellings).
    """
    data = table[features.CLUSTER_FEATURES]
    labels = model.predict(data)
    smallest = float(pd.Series(labels).value_counts(normalize=True).min())
    refit = clone(model)
    seeds = {k: seed for k in refit.get_params() if k.endswith("random_state")}
    refit.set_params(**seeds).fit(data)
    ari = float(adjusted_rand_score(labels, refit.predict(data)))
    return {
        "rows": len(table),
        "smallest_cluster_share": round(smallest, 4),
        "refit_ari": round(ari, 4),
        "min_cluster_share": MIN_CLUSTER_SHARE,
        "min_refit_ari": MIN_REFIT_ARI,
        "ok": smallest >= MIN_CLUSTER_SHARE and ari >= MIN_REFIT_ARI,
    }


def cluster_shares(model, **periods: pd.DataFrame) -> dict:
    """Exercise D: share of each cluster in each period (tables with the cluster columns)."""
    shares = {}
    for name, table in periods.items():
        if table.empty:
            shares[name] = {}
            continue
        labels = pd.Series(model.predict(table[features.CLUSTER_FEATURES]))
        counts = labels.value_counts(normalize=True).sort_index()
        shares[name] = {str(label): round(float(share), 4) for label, share in counts.items()}
    return shares


def run(reports_dir: Path = REPORTS_DIR, now: datetime | None = None) -> dict:
    """Compute every check, write reports/monitoring.html, model_monitoring.html and .json."""
    daily = pd.read_parquet(load_config().data_dir / "processed" / WEATHER_NAME)
    reference, current = split_reference_current(daily)
    summary = {
        "generated_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        "rows": len(daily),
        "freshness": freshness(daily, now),
        "completeness": completeness(daily),
        "reference_period": [
            str(reference["date"].min().date()),
            str(reference["date"].max().date()),
        ],
        "current_period": [str(current["date"].min().date()), str(current["date"].max().date())],
        "drift": drift_report(
            reference, current, MONITORED_COLUMNS, reports_dir / "monitoring.html"
        ),
    }

    classifier, classifier_card = load_exported("ignition-classifier")
    clustering, _ = load_exported("fire-weather-clusters")
    data_paths = [MODELS_DIR / "training_reference.parquet", MODELS_DIR / "new_data.parquet"]
    if classifier is not None and all(path.exists() for path in data_paths):
        training, new = (pd.read_parquet(path) for path in data_paths)
        summary["data_quality"] = {
            "training_reference": table_quality(training),
            "new_data": table_quality(new),
        }
        summary["classifier_performance"] = classifier_performance(new, classifier, classifier_card)
        summary["model_input_drift"] = drift_report(
            training, new, MODEL_DRIFT_COLUMNS, reports_dir / "model_monitoring.html"
        )
        if clustering is not None:
            summary["cluster_check"] = cluster_check(clustering, new)
            site_days = transform.site_features(daily).dropna()
            one_year = pd.Timedelta(days=365)
            end = site_days["date"].max()
            start = end - pd.Timedelta(days=CURRENT_DAYS)
            summary["cluster_shares"] = cluster_shares(
                clustering,
                training=training,
                new_data=new,
                sites_last_year=site_days[
                    (site_days["date"] > start - one_year) & (site_days["date"] <= end - one_year)
                ],
                sites_recent=site_days[site_days["date"] > start],
            )
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "monitoring.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def failed_checks(summary: dict) -> list[str]:
    """The checks that must stop the scheduled workflow. Drift is reported, not blocking."""
    problems = []
    if not summary["freshness"]["ok"]:
        problems.append(f"data is stale: last day ended {summary['freshness']['age_hours']} h ago")
    if not summary["completeness"]["ok"]:
        missing = summary["completeness"]["missing_site_days"]
        problems.append(f"{missing} site-days missing in 30 days")
    performance = summary.get("classifier_performance")
    if performance is not None and not performance["ok"]:
        problems.append(
            f"classifier ROC-AUC {performance['roc_auc']} on the new data is below "
            f"{performance['min_roc_auc']}"
        )
    for name, quality in summary.get("data_quality", {}).items():
        if not quality["ok"]:
            problems.append(
                f"{name}: {quality['missing_values']} missing values, "
                f"{quality['duplicate_sequences']} duplicates, "
                f"{quality['schema_problems']} values refused by the schema"
            )
    clusters = summary.get("cluster_check")
    if clusters is not None and not clusters["ok"]:
        problems.append(
            f"clustering on the new data: smallest group {clusters['smallest_cluster_share']}, "
            f"refit ARI {clusters['refit_ari']}"
        )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor the weather table and the model.")
    parser.add_argument("--check", action="store_true", help="exit with code 1 if a check fails")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    summary = run()
    logger.info("freshness: %s", summary["freshness"])
    logger.info("completeness: %s", summary["completeness"])
    for column, result in summary["drift"].items():
        logger.info("drift %s: %s", column, result)
    for key in (
        "data_quality",
        "classifier_performance",
        "model_input_drift",
        "cluster_check",
        "cluster_shares",
    ):
        if key in summary:
            logger.info("%s: %s", key, summary[key])

    problems = failed_checks(summary)
    for problem in problems:
        logger.error("CHECK FAILED: %s", problem)
    if args.check and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
