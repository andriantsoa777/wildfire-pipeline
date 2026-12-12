from datetime import UTC, datetime

import numpy as np
import pandas as pd

from wildfire_pipeline.monitoring import (
    MAX_AGE_HOURS,
    classifier_performance,
    cluster_check,
    cluster_shares,
    completeness,
    failed_checks,
    freshness,
    split_reference_current,
    table_quality,
)


def site_days(start: str, days: int, sites: tuple[str, ...] = ("A", "B")) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    return pd.DataFrame(
        [{"site": s, "date": d, "erc": 50.0} for s in sites for d in dates]
    ).sort_values(["site", "date"])


def test_freshness_counts_from_the_end_of_the_last_day():
    table = site_days("2026-01-01", 10)  # last day: 10 January, ends 11 January 00:00 UTC
    result = freshness(table, now=datetime(2026, 1, 11, 12, 0, tzinfo=UTC))
    assert result["last_date"] == "2026-01-10"
    assert result["age_hours"] == 12.0
    assert result["ok"]


def test_freshness_tolerates_the_usual_delay_of_gridmet():
    table = site_days("2026-01-01", 10)
    two_days_late = freshness(table, now=datetime(2026, 1, 13, 6, 0, tzinfo=UTC))
    assert two_days_late["ok"]  # 54 h: gridMET simply has not published yet


# Exercise A ------------------------------------------------------------------------------


def test_freshness_fails_when_last_day_is_nine_days_old():
    table = site_days("2026-01-01", 10)
    result = freshness(table, now=datetime(2026, 1, 20, 0, 0, tzinfo=UTC))
    assert result["age_hours"] == 9 * 24
    assert result["age_hours"] > MAX_AGE_HOURS
    assert not result["ok"]


def test_completeness_counts_two_missing_days_near_the_end():
    table = site_days("2026-01-01", 40)  # 2 sites x 40 days, last day 9 February
    end = table["date"].max()
    gap = (table["date"] > end - pd.Timedelta(days=5)) & (
        table["date"] <= end - pd.Timedelta(days=3)
    )
    result = completeness(table[~gap])
    assert result["expected_site_days"] == 2 * 30
    assert result["missing_site_days"] == 2 * 2
    assert not result["ok"]  # 6.7 % missing, above the 2 % allowed


def test_completeness_counts_a_day_without_erc_as_missing():
    table = site_days("2026-01-01", 40)
    table.loc[table.index[-1], "erc"] = np.nan  # provisional day not filled yet
    assert completeness(table)["missing_site_days"] == 1


def test_completeness_ok_when_nothing_is_missing():
    result = completeness(site_days("2026-01-01", 40))
    assert result["missing_site_days"] == 0
    assert result["ok"]


def summary(fresh: bool, complete: bool, drifted: bool, model_ok: bool | None = None) -> dict:
    result = {
        "freshness": {"ok": fresh, "age_hours": 10.0 if fresh else 216.0},
        "completeness": {"ok": complete, "missing_site_days": 0 if complete else 48},
        "drift": {"erc": {"score": 0.9 if drifted else 0.01, "drifted": drifted}},
    }
    if model_ok is not None:
        result["classifier_performance"] = {
            "ok": model_ok,
            "roc_auc": 0.7 if model_ok else 0.55,
            "min_roc_auc": 0.6,
        }
    return result


def test_failed_checks_one_message_when_only_freshness_fails():
    problems = failed_checks(summary(fresh=False, complete=True, drifted=False))
    assert len(problems) == 1
    assert problems[0].startswith("data is stale")


def test_failed_checks_nothing_when_only_drift_is_flagged():
    assert failed_checks(summary(fresh=True, complete=True, drifted=True, model_ok=True)) == []


def test_failed_checks_two_messages_when_stale_and_incomplete():
    problems = failed_checks(summary(fresh=False, complete=False, drifted=False))
    assert len(problems) == 2
    assert "48 site-days missing" in problems[1]


def test_failed_checks_when_the_classifier_falls_below_its_minimum():
    problems = failed_checks(summary(fresh=True, complete=True, drifted=False, model_ok=False))
    assert problems == ["classifier ROC-AUC 0.55 on the new data is below 0.6"]


# The reference period, exercises C and D -------------------------------------------------


def test_reference_is_the_same_days_one_year_earlier():
    table = site_days("2025-01-01", 400)
    reference, current = split_reference_current(table, days=30)
    assert len(reference) == len(current) == 2 * 30
    assert current["date"].min() - reference["date"].min() == pd.Timedelta(days=365)


class ErcAbove50:
    """A stand-in model: probability 0.9 when ERC is above 50, otherwise 0.1."""

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = np.where(x["erc"] > 50, 0.9, 0.1)
        return np.column_stack([1 - p, p])

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return (x["erc"] > 50).astype(int).to_numpy()


def new_data(erc: list[float], ignition: list[int]) -> pd.DataFrame:
    from wildfire_pipeline.features import CLASSIFIER_FEATURES

    table = pd.DataFrame({f: 1.0 for f in CLASSIFIER_FEATURES}, index=range(len(erc)))
    table["erc"] = erc
    table["ignition"] = ignition
    table["date_ref"] = pd.date_range("2024-01-01", periods=len(erc), freq="D")
    return table


CARD = {
    "version": 1,
    "params": {"test_ignition_rate": "0.5"},
    "metrics": {"roc_auc": 0.65, "pr_auc": 0.62, "precision": 0.6, "recall": 0.6},
}


def test_classifier_performance_compares_with_the_card():
    new = new_data([80, 70, 20, 30, 90], [1, 1, 0, 0, 0])
    result = classifier_performance(new, ErcAbove50(), CARD)
    assert result["precision"] == round(2 / 3, 4)
    assert result["recall"] == 1.0
    assert result["ignition_rate"] == 0.4
    assert result["card_roc_auc"] == 0.65
    assert result["ok"]  # roc_auc = 0.83


def test_classifier_performance_fails_when_the_ranking_is_lost():
    new = new_data([10, 20, 80, 90], [1, 1, 0, 0])  # fires on the calm days only
    result = classifier_performance(new, ErcAbove50(), CARD)
    assert result["roc_auc"] == 0.0
    assert not result["ok"]


def test_cluster_shares_per_period():
    from wildfire_pipeline.features import CLUSTER_FEATURES

    def period(erc: list[float]) -> pd.DataFrame:
        table = pd.DataFrame({f: 1.0 for f in CLUSTER_FEATURES}, index=range(len(erc)))
        table["erc"] = erc
        return table

    shares = cluster_shares(ErcAbove50(), last_year=period([10, 20, 30, 40]),
                            recent=period([10, 60, 70, 80]), empty=period([]))  # fmt: skip
    assert shares["last_year"] == {"0": 1.0}
    assert shares["recent"] == {"0": 0.25, "1": 0.75}
    assert shares["empty"] == {}


# Checks asked for a classification and a clustering project ------------------------------


def valid_sequences(n: int = 4) -> pd.DataFrame:
    from wildfire_pipeline.features import CLASSIFIER_FEATURES

    table = pd.DataFrame({f: 1.0 for f in CLASSIFIER_FEATURES}, index=range(n))
    table[["sph", "sph_mean7d", "sph_mean30d"]] = 0.005  # kg/kg
    table["latitude"], table["longitude"] = 40.0, -120.0
    table["date_ref"] = pd.date_range("2024-01-01", periods=n, freq="D")
    table["ignition"] = [0, 1] * (n // 2)
    return table


def test_table_quality_accepts_a_clean_table():
    result = table_quality(valid_sequences())
    assert result == {
        "rows": 4,
        "missing_values": 0,
        "duplicate_sequences": 0,
        "schema_problems": 0,
        "ok": True,
    }


def test_table_quality_finds_missing_duplicate_and_out_of_range_values():
    table = valid_sequences()
    table.loc[1, "erc"] = np.nan
    table.loc[2, "date_ref"] = table.loc[3, "date_ref"]  # the same sequence twice
    table.loc[0, "tmmx"] = 300.0  # still in kelvin
    result = table_quality(table)
    assert result["missing_values"] == 1
    assert result["duplicate_sequences"] == 1
    assert result["schema_problems"] >= 2  # the kelvin value and the null ERC at least
    assert not result["ok"]
    assert (
        "training_reference: 1 missing values"
        in failed_checks(
            {**summary(True, True, False), "data_quality": {"training_reference": result}}
        )[0]
    )


def weather_types(sizes: list[int], seed: int = 0) -> pd.DataFrame:
    """Groups of days around clearly different ERC values, the other columns constant."""
    from wildfire_pipeline.features import CLUSTER_FEATURES

    rng = np.random.default_rng(seed)
    erc = np.concatenate([rng.normal(20 + 40 * i, 2, n) for i, n in enumerate(sizes)])
    table = pd.DataFrame({f: 5.0 for f in CLUSTER_FEATURES}, index=range(len(erc)))
    table["erc"] = erc
    return table


def fitted_clusters():
    from sklearn.cluster import KMeans

    from wildfire_pipeline.features import CLUSTER_FEATURES
    from wildfire_pipeline.train import clustering_pipeline

    model = clustering_pipeline(KMeans(n_clusters=3, n_init=10, random_state=0))
    return model.fit(weather_types([100, 100, 100])[CLUSTER_FEATURES])


def test_cluster_check_ok_when_the_groups_are_still_there():
    result = cluster_check(fitted_clusters(), weather_types([80, 120, 100], seed=1))
    assert result["refit_ari"] > 0.95
    assert result["ok"]


def test_cluster_check_fails_when_a_group_almost_disappears():
    result = cluster_check(fitted_clusters(), weather_types([150, 147, 3], seed=2))
    assert result["smallest_cluster_share"] == 0.01
    assert not result["ok"]
    problems = failed_checks({**summary(True, True, False), "cluster_check": result})
    assert problems[0].startswith("clustering on the new data")
