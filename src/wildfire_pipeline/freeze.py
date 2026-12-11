"""How the frozen copy in data/frozen/ was made. It only needs to run once.

python -m wildfire_pipeline.freeze sample     2,000 sequences drawn from the Kaggle file
python -m wildfire_pipeline.freeze weather    gridMET for the monitored sites since 2025-09-01

The frozen copy lets the project run and be tested without Kaggle and without network. It is
never modified by the pipeline: re-running this module is a deliberate decision.
"""

import argparse
import gzip
import logging
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from wildfire_pipeline import ingest
from wildfire_pipeline.config import load_config

logger = logging.getLogger("wildfire_pipeline")
SAMPLE_SEQUENCES = 2_000
WEATHER_START = date(2025, 9, 1)  # 13 months + 30 days of history: drift needs last year


def freeze_sample(seed: int = 42) -> None:
    """Copy 2,000 whole sequences (75 rows each) of the Kaggle file, rows unchanged."""
    config = load_config()
    source = ingest.fetch_kaggle(config.kaggle_handle)
    with source.open("rb") as file:
        total_rows = sum(1 for _ in file) - 1
    n_sequences = total_rows // config.sequence_days
    chosen = np.sort(
        np.random.default_rng(seed).choice(n_sequences, SAMPLE_SEQUENCES, replace=False)
    )
    keep_rows = (chosen[:, None] * config.sequence_days + np.arange(config.sequence_days)).ravel()

    parts, offset = [], 0
    for chunk in pd.read_csv(source, chunksize=config.sequence_days * 20_000, dtype=str):
        inside = keep_rows[(keep_rows >= offset) & (keep_rows < offset + len(chunk))] - offset
        parts.append(chunk.iloc[inside])
        offset += len(chunk)
    sample = pd.concat(parts)
    target = ingest.frozen_sample_path(config.data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8", compresslevel=9) as file:
        sample.to_csv(file, index=False)  # dtype=str: every value is written as in the source
    logger.info("froze %d sequences (%d rows) to %s", SAMPLE_SEQUENCES, len(sample), target)


def freeze_weather() -> None:
    """Download gridMET for every site from WEATHER_START to today, as the API returns it."""
    config = load_config()
    today = datetime.now(UTC).date()
    raw = ingest.fetch_weather(config.sites, WEATHER_START, today)
    target = config.data_dir / "frozen" / ingest.FROZEN_WEATHER
    target.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(target, index=False)
    logger.info("froze %d gridMET rows (%s -> %s) to %s",
                len(raw), raw["time"].min(), raw["time"].max(), target)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the frozen copy of the data.")
    parser.add_argument("what", choices=["sample", "weather"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    freeze_sample() if args.what == "sample" else freeze_weather()


if __name__ == "__main__":
    main()
