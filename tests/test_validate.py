import pandas as pd
import pandera.errors
import pytest

from wildfire_pipeline.transform import FEATURES, WEATHER
from wildfire_pipeline.validate import (
    validate_raw_days,
    validate_sequences,
    validate_sites_daily,
)


def small_sequences() -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "latitude": [39.0, 40.0, 39.0],
            "longitude": [-120.0, -121.0, -120.0],
            "date_ref": pd.to_datetime(["2020-07-01", "2020-07-01", "2020-07-02"]),
            "ignition": [0, 1, 0],
        }
    )
    for feature in FEATURES:
        table[feature] = 5.0
    table["tmmx"] = 30.0
    for feature in ("sph", "sph_mean7d", "sph_mean30d"):
        table[feature] = 0.005  # specific humidity is in kg/kg
    return table


def small_raw_days() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "latitude": [39.0, 39.0],
            "longitude": [-120.0, -120.0],
            "datetime": ["2020-07-01", "2020-07-02"],
            "Wildfire": ["No", "No"],
            **{v: [5.0, 32767.0] for v in WEATHER},  # the missing-value code is allowed raw
            "sph": [0.005, 0.006],
            "tmmn": [283.0, 284.0],
            "tmmx": [300.0, 32767.0],
        }
    )


def test_valid_sequences_are_accepted():
    assert len(validate_sequences(small_sequences())) == 3


def test_missing_code_left_in_the_sequences_is_rejected():
    table = small_sequences()
    table.loc[1, "fm100"] = 32767.0  # forgot to remove the code
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_sequences(table)


def test_temperature_still_in_kelvin_is_rejected():
    table = small_sequences()
    table["tmmx"] = 303.15
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_sequences(table)


def test_the_same_sequence_twice_is_rejected():
    table = pd.concat([small_sequences(), small_sequences().iloc[[0]]], ignore_index=True)
    table = table.sort_values("date_ref", kind="stable").reset_index(drop=True)
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_sequences(table)


def test_a_column_from_after_the_reference_day_is_rejected():
    table = small_sequences()
    table["erc_day70"] = 80.0  # would leak the outcome: not allowed by strict=True
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_sequences(table)


def test_missing_label_is_rejected():
    table = small_sequences().astype({"ignition": float})
    table.loc[0, "ignition"] = None
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_sequences(table)


def test_raw_days_accept_the_missing_code_and_refuse_an_unknown_label():
    raw = small_raw_days()
    assert len(validate_raw_days(raw)) == 2
    raw.loc[0, "Wildfire"] = "Maybe"
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_raw_days(raw)


def test_sites_table_refuses_packed_values():
    table = pd.DataFrame(
        {
            "site": ["A", "A"],
            "date": pd.to_datetime(["2026-12-01", "2026-12-02"]),
            "latitude": 39.0,
            "longitude": -121.0,
            **{v: [5.0, None] for v in WEATHER},  # a provisional day may miss values
            "sph": [0.004, 0.005],
        }
    )
    assert len(validate_sites_daily(table)) == 2
    table.loc[0, "tmmx"] = 816.0  # packed integer, not unpacked
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_sites_daily(table)
