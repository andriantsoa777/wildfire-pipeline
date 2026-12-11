import shutil
from pathlib import Path

import pandas as pd
import pytest
import requests

from wildfire_pipeline import pipeline
from wildfire_pipeline.ingest import FROZEN_SAMPLE, FROZEN_WEATHER

FROZEN = Path(__file__).resolve().parents[1] / "data" / "frozen"


@pytest.fixture
def no_internet(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("no internet in this test")

    monkeypatch.setattr(requests, "get", refuse)


def data_dir_with_frozen_copy(folder: Path) -> Path:
    shutil.copytree(FROZEN, folder / "frozen")
    return folder


def test_sequences_frozen_runs_offline(tmp_path, no_internet):
    output = pipeline.run_sequences("frozen", data_dir_with_frozen_copy(tmp_path))
    table = pd.read_parquet(output)
    assert len(table) == 1997
    assert table["ignition"].isin([0, 1]).all()
    assert not table.isna().any().any()


def test_sequences_are_rebuilt_not_appended(tmp_path, no_internet):
    data_dir = data_dir_with_frozen_copy(tmp_path)
    first = pd.read_parquet(pipeline.run_sequences("frozen", data_dir))
    second = pd.read_parquet(pipeline.run_sequences("frozen", data_dir))
    pd.testing.assert_frame_equal(first, second)


def test_weather_frozen_runs_offline(tmp_path, no_internet):
    output = pipeline.run_weather("frozen", data_dir_with_frozen_copy(tmp_path))
    table = pd.read_parquet(output)
    assert table["site"].nunique() == 8
    assert not table.duplicated(["site", "date"]).any()
    assert table["tmmx"].between(-50, 60).all()  # unpacked and in °C


def test_weather_is_idempotent(tmp_path, no_internet):
    data_dir = data_dir_with_frozen_copy(tmp_path)
    first = pd.read_parquet(pipeline.run_weather("frozen", data_dir))
    second = pd.read_parquet(pipeline.run_weather("frozen", data_dir))
    pd.testing.assert_frame_equal(first, second)


def test_pipeline_works_in_path_with_spaces_and_accents(tmp_path, no_internet):
    folder = tmp_path / "Mes données 2026"
    folder.mkdir()
    data_dir = data_dir_with_frozen_copy(folder)
    assert len(pd.read_parquet(pipeline.run_sequences("frozen", data_dir))) == 1997
    assert len(pd.read_parquet(pipeline.run_weather("frozen", data_dir))) > 3000


def test_merge_keeps_the_new_row_for_the_same_site_and_day(tmp_path):
    day = pd.Timestamp("2026-12-01")
    output = tmp_path / "table.parquet"
    pd.DataFrame({"site": ["A"], "date": [day], "erc": [40.0]}).to_parquet(output)
    new = pd.DataFrame(
        {"site": ["A", "A"], "date": [day, day + pd.Timedelta(days=1)], "erc": [42.0, 45.0]}
    )
    merged = pipeline.merge_with_existing(new, output)
    assert merged["erc"].tolist() == [42.0, 45.0]


def test_invalid_frozen_sample_exits_with_code_1_and_saves_nothing(
    tmp_path, monkeypatch, no_internet
):
    data_dir = data_dir_with_frozen_copy(tmp_path)
    sample = data_dir / "frozen" / FROZEN_SAMPLE
    raw = pd.read_csv(sample)
    raw.loc[0, "Wildfire"] = "Maybe"
    raw.to_csv(sample, index=False)

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setattr("sys.argv", ["pipeline", "sequences", "--source", "frozen"])
    with pytest.raises(SystemExit) as exit_info:
        pipeline.main()
    assert exit_info.value.code == 1
    assert not (data_dir / "processed" / pipeline.SEQUENCES_NAME).exists()


def test_weather_without_unpacking_is_refused(tmp_path, monkeypatch, no_internet):
    """A gridMET value sent already in kelvin (not packed) must not reach the table."""
    data_dir = data_dir_with_frozen_copy(tmp_path)
    frozen = data_dir / "frozen" / FROZEN_WEATHER
    raw = pd.read_csv(frozen)
    raw.loc[0, "tmmx"] = 40000  # not an unsigned 16-bit value
    raw.to_csv(frozen, index=False)

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setattr("sys.argv", ["pipeline", "weather", "--source", "frozen"])
    with pytest.raises(SystemExit) as exit_info:
        pipeline.main()
    assert exit_info.value.code == 1
    assert not (data_dir / "processed" / pipeline.WEATHER_NAME).exists()
