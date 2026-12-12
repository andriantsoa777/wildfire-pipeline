from datetime import date

import pandas as pd
import pytest

from wildfire_pipeline.features import CLASSIFIER_FEATURES, describe_period, time_split


def sequences(days: list[str], labels: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"date_ref": pd.to_datetime(days), "ignition": labels, "erc": 50.0})


TABLE = sequences(
    ["2021-01-05", "2021-11-01", "2021-12-15", "2022-03-01", "2023-06-01", "2024-02-01"],
    [0, 1, 0, 1, 0, 1],
)


def test_time_split_orders_the_three_periods():
    train, test, new = time_split(TABLE, date(2022, 1, 1), date(2024, 1, 1))
    assert train["date_ref"].max() < test["date_ref"].min()
    assert test["date_ref"].max() < new["date_ref"].min()
    assert len(new) == 1


def test_time_split_purges_the_last_30_days_before_the_test():
    train, _, _ = time_split(TABLE, date(2022, 1, 1), date(2024, 1, 1))
    # 2021-12-15 reads weather from 2021-11-15 to 2021-12-14 ... and the first test
    # sequences read December too: it is left out of the training set.
    assert pd.Timestamp("2021-12-15") not in set(train["date_ref"])
    assert len(train) == 2


def test_time_split_refuses_a_period_with_one_class():
    with pytest.raises(ValueError, match="only one class"):
        time_split(TABLE, date(2022, 1, 1), date(2023, 1, 1))  # test = one ignition only


def test_time_split_refuses_dates_in_the_wrong_order():
    with pytest.raises(ValueError, match="before new_from"):
        time_split(TABLE, date(2024, 1, 1), date(2022, 1, 1))


def test_no_place_or_date_among_the_features():
    assert not {"latitude", "longitude", "date_ref", "ignition"} & set(CLASSIFIER_FEATURES)


def test_describe_period():
    assert describe_period(TABLE.iloc[:2]) == {
        "from": "2021-01-05",
        "to": "2021-11-01",
        "rows": 2,
        "ignition_rate": 0.5,
    }
