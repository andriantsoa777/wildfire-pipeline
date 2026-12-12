from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wildfire_pipeline.transform import (
    FEATURES,
    WEATHER,
    build_sequences,
    check_blocks,
    clean_gridmet,
    clean_raw_days,
    finalize_sequences,
    site_features,
    weather_features,
)

FROZEN = Path(__file__).resolve().parents[1] / "data" / "frozen"
DAYS, REF = 75, 60


def raw_block(
    start: str = "2020-06-01",
    latitude: float = 39.0,
    longitude: float = -120.0,
    fire: bool = False,
    **daily: list,
) -> pd.DataFrame:
    """75 raw rows of one place, as in the Kaggle file (temperatures in kelvin, Yes/No labels).

    Every variable is constant unless a list of 75 values is given for it.
    """
    dates = pd.date_range(start, periods=DAYS, freq="D")
    df = pd.DataFrame(
        {
            "latitude": latitude,
            "longitude": longitude,
            "datetime": dates.strftime("%Y-%m-%d"),
            "Wildfire": ["Yes" if fire and i >= REF else "No" for i in range(DAYS)],
        }
    )
    base = {v: 10.0 for v in WEATHER} | {"pr": 0.0, "tmmn": 283.15, "tmmx": 298.15}
    for variable in WEATHER:
        df[variable] = daily.get(variable, base[variable])
    return df


def sequences_of(*blocks: pd.DataFrame) -> pd.DataFrame:
    return build_sequences(clean_raw_days(pd.concat(blocks, ignore_index=True)), DAYS, REF)


def test_clean_raw_days_converts_kelvin_and_missing_code():
    raw = raw_block(tmmx=[298.15] * 74 + [32767.0])
    days = clean_raw_days(raw)
    assert days.loc[0, "tmmx"] == pytest.approx(25.0)
    assert np.isnan(days.loc[74, "tmmx"])
    assert days["wildfire"].tolist() == [0] * DAYS


def test_clean_raw_days_does_not_modify_its_input_and_can_be_run_twice():
    raw = raw_block()
    before = raw.copy()
    first, second = clean_raw_days(raw), clean_raw_days(raw)
    pd.testing.assert_frame_equal(raw, before)
    pd.testing.assert_frame_equal(first, second)  # no double conversion of the kelvins


def test_clean_raw_days_converts_text_numbers():
    raw = raw_block().astype({"pr": str})
    raw.loc[3, "pr"] = "2.5"
    assert clean_raw_days(raw).loc[3, "pr"] == 2.5


def test_weather_features_averages_the_history():
    rmax = list(range(DAYS))  # day i has rmax = i
    row = sequences_of(raw_block(rmax=rmax)).iloc[0]
    assert row["rmax"] == 60  # the day itself
    assert row["rmax_mean7d"] == pytest.approx(np.mean(range(53, 60)))
    assert row["rmax_mean30d"] == pytest.approx(np.mean(range(30, 60)))


def test_rain_totals_and_dry_days_use_the_days_before_only():
    rain = [0.0] * DAYS
    rain[29] = 50.0  # 31 days before: outside every window
    rain[59] = 2.0  # yesterday
    rain[60] = 10.0  # the day itself: a feature of its own, not in the totals
    row = sequences_of(raw_block(pr=rain)).iloc[0]
    assert row["pr"] == 10.0
    assert row["pr_sum7d"] == 2.0
    assert row["pr_sum30d"] == 2.0
    assert row["dry_days_30d"] == 29


def test_no_information_from_after_the_reference_day_enters_the_features():
    """The 14 days after the reference day belong to the fire: they must change nothing."""
    calm = raw_block(fire=False)
    after = [10.0] * (REF + 1) + [999.0] * (DAYS - REF - 1)
    burning = raw_block(fire=True, start="2021-06-01", erc=after, vpd=after, pr=[0.0] * DAYS)
    table = sequences_of(calm, burning)
    assert table["ignition"].tolist() == [0, 1]
    pd.testing.assert_series_equal(
        table.loc[0, FEATURES], table.loc[1, FEATURES], check_names=False
    )


def test_label_before_the_reference_day_is_refused():
    raw = raw_block()
    raw.loc[10, "Wildfire"] = "Yes"
    with pytest.raises(ValueError, match="before the reference day"):
        sequences_of(raw)


def test_blocks_must_be_one_place_on_consecutive_days():
    two_places = clean_raw_days(raw_block())
    two_places.loc[40, "latitude"] = 45.0
    with pytest.raises(ValueError, match="mix places or skip days"):
        check_blocks(two_places, DAYS)
    with pytest.raises(ValueError, match="not a multiple"):
        check_blocks(clean_raw_days(raw_block()).iloc[:-1], DAYS)


def test_missing_rain_is_not_counted_as_a_dry_day():
    rain = [0.0] * DAYS
    rain[45] = 32767.0
    row = sequences_of(raw_block(pr=rain)).iloc[0]
    assert np.isnan(row["dry_days_30d"])


def test_finalize_drops_repeated_and_incomplete_sequences():
    good = raw_block()
    repeated = raw_block()
    gap = raw_block(start="2022-07-01", srad=[10.0] * 50 + [32767.0] + [10.0] * 24)
    table = finalize_sequences(sequences_of(good, repeated, gap))
    assert len(table) == 1
    assert table["ignition"].dtype == int


def test_clean_gridmet_unpacks_the_integers():
    raw = pd.DataFrame(
        {
            "site": ["A", "A"],
            "latitude": 48.13,
            "longitude": -97.28,
            "time": ["2018-08-16T00:00:00Z", "2018-08-15T00:00:00Z"],
            **{v: [0, 0] for v in WEATHER},
        }
    )
    raw["tmmx"] = [849, 816]  # what the API returns for the first row of the Kaggle file
    raw["vpd"] = [193, 32767]
    daily = clean_gridmet(raw)
    assert daily["date"].tolist() == [pd.Timestamp("2018-08-15"), pd.Timestamp("2018-08-16")]
    # Kaggle stores 301.6 K for this place and day: 816 * 0.1 + 220
    assert daily.loc[0, "tmmx"] == pytest.approx(301.6 - 273.15)
    assert np.isnan(daily.loc[0, "vpd"])
    assert daily.loc[1, "vpd"] == pytest.approx(1.93)


def test_clean_gridmet_drops_days_with_minimum_above_maximum():
    raw = pd.DataFrame(
        {
            "site": ["A", "A", "A"],
            "latitude": 48.13,
            "longitude": -97.28,
            "time": ["2018-08-15T00:00:00Z", "2018-08-16T00:00:00Z", "2018-08-17T00:00:00Z"],
            **{v: [0, 0, 0] for v in WEATHER},
        }
    )
    raw["tmmx"] = [816, 849, 32767]  # 28.5 °C, 31.8 °C, unknown
    raw["tmmn"] = [950, 700, 700]  # 31.9 °C (above the maximum), 6.9 °C, 6.9 °C
    daily = clean_gridmet(raw)
    assert daily["date"].tolist() == [pd.Timestamp("2018-08-16"), pd.Timestamp("2018-08-17")]
    assert np.isnan(daily.loc[1, "tmmx"])  # an unknown maximum is not a contradiction


def test_site_features_are_the_features_of_training():
    """Same weather, two code paths (Kaggle sequence, gridMET site): same features."""
    rng = np.random.default_rng(0)
    values = {v: list(rng.uniform(1, 20, DAYS)) for v in WEATHER}
    block = raw_block(**values)
    from_training = sequences_of(block).loc[0, FEATURES]

    days = clean_raw_days(block).assign(site="A")
    from_site = site_features(days)
    on_reference_day = from_site[from_site["date"] == days.loc[REF, "date"]].iloc[0]
    pd.testing.assert_series_equal(
        on_reference_day[FEATURES].astype(float), from_training.astype(float), check_names=False
    )


def test_site_features_skip_windows_with_a_missing_day():
    days = clean_raw_days(raw_block()).assign(site="A").drop(index=[40])
    features = site_features(days)
    gap = pd.Timestamp("2020-06-01") + pd.Timedelta(days=40)
    # a window ending on day e covers days e-30 .. e: valid for e = 30..39 and e = 71..74
    assert len(features) == 10 + 4
    covers_gap = (features["date"] >= gap) & (features["date"] <= gap + pd.Timedelta(days=30))
    assert not covers_gap.any()


def test_weather_features_refuse_a_short_window():
    with pytest.raises(ValueError, match="window must have shape"):
        weather_features(np.zeros((1, 10, len(WEATHER))))


def test_frozen_sample_gives_the_expected_table():
    raw = pd.read_csv(FROZEN / "wildfire_sample.csv.gz")
    days = clean_raw_days(raw)
    table = finalize_sequences(build_sequences(days, DAYS, REF))
    assert raw.shape == (150_000, 19)
    assert len(table) == 1997
    assert table["ignition"].sum() == 565
    assert table["date_ref"].is_monotonic_increasing
