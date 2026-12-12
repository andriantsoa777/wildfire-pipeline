import numpy as np
import pandas as pd
import pytest

from wildfire_pipeline.kpis import (
    days_since_rain,
    fire_weather_summary,
    ignition_rate_by_month,
    longest_dry_spell,
)


def site_days(rain: list[float], site: str = "A", start: str = "2026-07-01") -> pd.DataFrame:
    """One row per day for one site; only the rain changes."""
    return pd.DataFrame(
        {
            "site": site,
            "date": pd.date_range(start, periods=len(rain), freq="D"),
            "pr": rain,
            "tmmx": 30.0,
            "rmin": 15.0,
            "vs": 4.0,
            "vpd": 2.5,
            "fm100": 7.0,
            "erc": 70.0,
        }
    )


def test_days_since_rain_counts_the_last_dry_days():
    daily = pd.concat([site_days([5, 0, 0, 0.5]), site_days([0, 0, 0, 12], site="B")])
    assert days_since_rain(daily).to_dict() == {"A": 3, "B": 0}


def test_unknown_rain_ends_the_dry_spell():
    assert days_since_rain(site_days([0, 0, np.nan, 0, 0])).loc["A"] == 2


def test_longest_dry_spell_counts_consecutive_days_only():
    daily = site_days([0, 0, 0, 0, 5, 0, 0])
    daily = daily.drop(index=[2])  # a missing day breaks the spell: 2 + 1, not 4
    assert longest_dry_spell(daily).loc["A"] == 2


def test_longest_dry_spell_of_a_wet_site_is_zero():
    assert longest_dry_spell(site_days([3, 4, 5])).loc["A"] == 0


def test_summary_reads_the_last_day_and_30_days_of_rain():
    rain = [1.0] * 40
    rain[-1] = 0.0
    summary = fire_weather_summary(site_days(rain)).iloc[0]
    assert summary["date"] == pd.Timestamp("2026-08-09")
    assert summary["rain_30d_mm"] == pytest.approx(29.0)
    assert summary["days_since_rain"] == 1
    assert summary["erc"] == 70.0


def test_summary_rain_is_unknown_when_a_day_is_missing():
    daily = site_days([1.0] * 40).drop(index=[30])
    assert np.isnan(fire_weather_summary(daily).iloc[0]["rain_30d_mm"])


def test_ignition_rate_by_month():
    sequences = pd.DataFrame(
        {
            "date_ref": pd.to_datetime(["2020-07-01", "2021-07-15", "2020-01-10", "2020-01-11"]),
            "ignition": [1, 0, 0, 0],
        }
    )
    assert ignition_rate_by_month(sequences).to_dict() == {1: 0.0, 7: 0.5}
