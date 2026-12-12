"""Turn the tables into inputs for the models of TP4."""

from datetime import date

import pandas as pd

from wildfire_pipeline.transform import FEATURES

# Weather only: no latitude, longitude or date. The model must judge the weather of any place
# of the contiguous US, including the monitored sites that are not in the Kaggle file.
CLASSIFIER_FEATURES = list(FEATURES)

# The ten variables of the original k-means (easy to interpret, not mainly seasonal).
CLUSTER_FEATURES = [
    "pr_sum7d", "pr_sum30d", "dry_days_30d", "tmmx", "rmin",
    "vpd", "vs", "fm100", "fm1000", "erc",
]  # fmt: skip
RAIN_TOTALS = ["pr_sum7d", "pr_sum30d"]  # very skewed: log(1 + x) before scaling
HISTORY_DAYS = 30  # a sequence reads the 30 days before its reference day


def time_split(
    sequences: pd.DataFrame, test_from: date, new_from: date
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the following years, keep the most recent ones aside.

    train: reference day before test_from, minus the last HISTORY_DAYS days (their weather
           history would overlap that of the first test sequences: a purge, never shuffled);
    test:  test_from <= reference day < new_from, used to compare and choose the models;
    new:   reference day >= new_from, never used to train or choose: the "new data" of TP6.
    """
    if not test_from < new_from:
        raise ValueError("test_from must be before new_from")
    day = pd.to_datetime(sequences["date_ref"])
    test_start, new_start = pd.Timestamp(test_from), pd.Timestamp(new_from)
    train = sequences[day < test_start - pd.Timedelta(days=HISTORY_DAYS)]
    test = sequences[(day >= test_start) & (day < new_start)]
    new = sequences[day >= new_start]
    for name, part in [("train", train), ("test", test)]:
        if part.empty:
            raise ValueError(f"The {name} period is empty: check test_from and new_from")
        if part["ignition"].nunique() < 2:
            raise ValueError(
                f"The {name} period contains only one class: no model can be trained or "
                "evaluated on it. Choose other dates."
            )
    return train, test, new


def describe_period(part: pd.DataFrame) -> dict[str, str | float | int]:
    """Dates, size and share of ignitions of one part of the split, for the MLflow run."""
    return {
        "from": str(pd.to_datetime(part["date_ref"]).min().date()),
        "to": str(pd.to_datetime(part["date_ref"]).max().date()),
        "rows": len(part),
        "ignition_rate": round(float(part["ignition"].mean()), 4),
    }
