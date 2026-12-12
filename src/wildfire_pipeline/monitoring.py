"""Watch the data: is the weather of the monitored sites fresh, complete, has it drifted?

python -m wildfire_pipeline.monitoring            write reports/monitoring.html, .json
python -m wildfire_pipeline.monitoring --check    same, and exit with code 1 if a check fails
"""

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from wildfire_pipeline.config import PROJECT_ROOT, load_config
from wildfire_pipeline.pipeline import WEATHER_NAME

logger = logging.getLogger("wildfire_pipeline")
REPORTS_DIR = PROJECT_ROOT / "reports"

# gridMET publishes a day one or two days later. The age is counted from the END of the last
# day: 96 hours = the normal delay of about 2 days + 2 days of failed runs before an alert.
MAX_AGE_HOURS = 96
MAX_MISSING_SHARE = 0.02  # share of (site, day) pairs absent from the last 30 days
CURRENT_DAYS = 30  # the recent period that is examined
MONITORED_COLUMNS = ["tmmx", "rmin", "vs", "vpd", "fm100", "erc"]
DRIFT_METHOD = "wasserstein"  # a distance between the two distributions: larger = more drift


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


def run(reports_dir: Path = REPORTS_DIR, now: datetime | None = None) -> dict:
    """Compute every check, write reports/monitoring.html and reports/monitoring.json."""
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
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor the weather table.")
    parser.add_argument("--check", action="store_true", help="exit with code 1 if a check fails")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    summary = run()
    logger.info("freshness: %s", summary["freshness"])
    logger.info("completeness: %s", summary["completeness"])
    for column, result in summary["drift"].items():
        logger.info("drift %s: %s", column, result)

    problems = failed_checks(summary)
    for problem in problems:
        logger.error("CHECK FAILED: %s", problem)
    if args.check and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
