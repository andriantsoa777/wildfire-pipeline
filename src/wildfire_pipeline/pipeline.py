"""Run the whole pipeline with one command per table:

python -m wildfire_pipeline.pipeline sequences --source frozen      training table, offline
python -m wildfire_pipeline.pipeline sequences --source kaggle      training table, full file
python -m wildfire_pipeline.pipeline weather --source frozen        sites table, offline
python -m wildfire_pipeline.pipeline weather --source api --days 10 sites table, last days
"""

import argparse
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pandera.errors

from wildfire_pipeline import ingest, transform, validate
from wildfire_pipeline.config import load_config

logger = logging.getLogger("wildfire_pipeline")
SEQUENCES_NAME = "sequences.parquet"
WEATHER_NAME = "sites_daily.parquet"


def run_sequences(source: str, data_dir: Path) -> Path:
    """Raw daily rows -> one row per sequence. The table is rebuilt from scratch each time."""
    data_dir = Path(data_dir)
    config = load_config()
    if source == "frozen":
        path = ingest.frozen_sample_path(data_dir)
    elif source == "kaggle":
        path = ingest.fetch_kaggle(config.kaggle_handle)
    else:
        raise ValueError(f"Unknown source {source!r}: use 'frozen' or 'kaggle'")

    rows, parts = 0, []
    for chunk in ingest.read_raw_chunks(path, config.sequence_days):
        validate.validate_raw_days(chunk)
        days = transform.clean_raw_days(chunk)
        parts.append(transform.build_sequences(days, config.sequence_days, config.reference_day))
        rows += len(chunk)
    logger.info("ingest: %d daily rows (source=%s)", rows, source)
    logger.info("validate: raw daily rows are valid")

    built = pd.concat(parts, ignore_index=True)
    sequences = transform.finalize_sequences(built)
    logger.info(
        "transform: %d sequences built, %d kept (%d repeated or with missing weather), "
        "%.1f%% ignitions, %s -> %s",
        len(built),
        len(sequences),
        len(built) - len(sequences),
        100 * sequences["ignition"].mean(),
        sequences["date_ref"].min().date(),
        sequences["date_ref"].max().date(),
    )
    sequences = validate.validate_sequences(sequences)
    logger.info("validate: sequences table is valid")
    return save(sequences, data_dir / "processed" / SEQUENCES_NAME)


def merge_with_existing(new: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Add the new rows to the file already on disk.

    When a (site, date) is both in the file and in the new data, the new row wins: gridMET
    revises its most recent, provisional days. Running it twice gives the same table.
    """
    if output_path.exists():
        new = pd.concat([pd.read_parquet(output_path), new], ignore_index=True)
    return (
        new.drop_duplicates(["site", "date"], keep="last")
        .sort_values(["site", "date"], kind="stable")
        .reset_index(drop=True)
    )


def run_weather(source: str, data_dir: Path, days: int = 10) -> Path:
    """gridMET of the monitored sites -> one row per site and day, merged with the file."""
    data_dir = Path(data_dir)
    config = load_config()
    if source == "frozen":
        raw = ingest.load_frozen_weather(data_dir)
    elif source == "api":
        today = datetime.now(UTC).date()
        raw = ingest.fetch_weather(config.sites, today - timedelta(days=days), today)
    else:
        raise ValueError(f"Unknown source {source!r}: use 'frozen' or 'api'")
    logger.info("ingest: %d gridMET rows for %d sites (source=%s)",
                len(raw), raw["site"].nunique(), source)  # fmt: skip

    validate.validate_raw_weather(raw)
    logger.info("validate: raw gridMET rows are valid")

    daily = transform.clean_gridmet(raw)
    logger.info("transform: %d site-days from %s to %s",
                len(daily), daily["date"].min().date(), daily["date"].max().date())  # fmt: skip

    output_path = data_dir / "processed" / WEATHER_NAME
    result = validate.validate_sites_daily(merge_with_existing(daily, output_path))
    logger.info("validate: sites table is valid")
    return save(result, output_path)


def save(table: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_path, index=False)
    logger.info("save: %d rows written to %s", len(table), output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the tables of the wildfire project.")
    parser.add_argument("table", choices=["sequences", "weather"])
    parser.add_argument("--source", choices=["frozen", "kaggle", "api"], default="frozen")
    parser.add_argument("--days", type=int, default=10, help="days to fetch with --source api")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_dir = load_config().data_dir
    try:
        if args.table == "sequences":
            run_sequences(args.source, data_dir)
        else:
            run_weather(args.source, data_dir, days=args.days)
    except pandera.errors.SchemaErrors as error:
        problems = error.failure_cases[["column", "check", "failure_case"]]
        logger.error(
            "validation failed, nothing was saved. %d problem(s), first ones:\n%s",
            len(problems),
            problems.head(10).to_string(index=False),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
