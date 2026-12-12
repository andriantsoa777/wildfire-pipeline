"""Key indicators. Each KPI is a function with a written definition and a test.

Two tables are summarised:
- sites_daily (gridMET weather of the monitored sites, one row per site and day);
- sequences (the training table: one row per place and day to predict, with its label).
"""

import numpy as np
import pandas as pd

DRY_DAY_MM = 1.0  # same definition as the feature dry_days_30d: less than 1 mm of rain
SUMMARY_COLUMNS = ["tmmx", "rmin", "vs", "vpd", "fm100", "erc"]


def _dry_runs(daily_site: pd.DataFrame) -> pd.Series:
    """Length of the dry spell that ends on each day (0 on a wet or unknown day).

    A day absent from the table or with unknown rain ends the spell: a gap is not dry.
    """
    df = daily_site.sort_values("date")
    dates = pd.to_datetime(df["date"])
    dry = (df["pr"] < DRY_DAY_MM).to_numpy()  # NaN < 1 is False: unknown rain is not dry
    follows = (dates.diff().dt.days == 1).to_numpy()
    runs = np.zeros(len(df), dtype=int)
    for i in range(len(df)):
        if dry[i]:
            runs[i] = runs[i - 1] + 1 if i > 0 and follows[i] else 1
    return pd.Series(runs, index=df.index)


def days_since_rain(daily: pd.DataFrame) -> pd.Series:
    """Per site: number of consecutive dry days (rain < 1 mm) up to its last available day.

    0 means it rained on the last day. Unit: days. Missing or unknown days end the count.
    """
    return daily.groupby("site").apply(lambda g: int(_dry_runs(g).iloc[-1]), include_groups=False)


def longest_dry_spell(daily: pd.DataFrame) -> pd.Series:
    """Per site: longest run of consecutive dry days (rain < 1 mm) in the whole table. Days."""
    return daily.groupby("site").apply(lambda g: int(_dry_runs(g).max()), include_groups=False)


def fire_weather_summary(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per site: its last available day, the weather of that day, rain of 30 days.

    rain_30d_mm is the total of the 30 days ending on the last day (NaN if a day is missing).
    """
    rows = []
    for site, group in daily.sort_values("date").groupby("site"):
        last = group.iloc[-1]
        window = group[group["date"] > last["date"] - pd.Timedelta(days=30)]
        complete = len(window) == 30 and window["pr"].notna().all()
        rows.append(
            {
                "site": site,
                "date": last["date"],
                **{column: last[column] for column in SUMMARY_COLUMNS},
                "rain_30d_mm": window["pr"].sum() if complete else np.nan,
            }
        )
    summary = pd.DataFrame(rows)
    summary["days_since_rain"] = summary["site"].map(days_since_rain(daily))
    return summary


def ignition_rate_by_month(sequences: pd.DataFrame) -> pd.Series:
    """Share of sequences labelled as an ignition, per calendar month of the reference day.

    Warning: this is a property of the SAMPLE, not of the real world. The Kaggle authors drew
    the non-fire days themselves, in different numbers each year; this rate is not the
    probability that a fire starts on a given day.
    """
    month = pd.to_datetime(sequences["date_ref"]).dt.month.rename("month")
    return sequences.groupby(month)["ignition"].mean()
