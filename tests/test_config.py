from dataclasses import FrozenInstanceError
from datetime import date
from pathlib import Path

import pytest

from wildfire_pipeline.config import PROJECT_ROOT, Site, load_config

CONFIG = """
[paths]
data_dir = "data"

[dataset]
kaggle_handle = "owner/dataset"
sequence_days = 75
reference_day = 60

[model]
target = "ignition"
test_from = "2022-01-01"
new_from = "2024-01-01"
random_state = 42

[[sites]]
name = "Somewhere, CA"
latitude = 39.0
longitude = -121.0
"""


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def test_default_config_is_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    config = load_config()
    assert config.data_dir == PROJECT_ROOT / "data"
    assert config.kaggle_handle == "firecastrl/us-wildfire-dataset"
    assert (config.sequence_days, config.reference_day) == (75, 60)
    assert config.test_from < config.new_from
    assert len(config.sites) == 8


def test_values_are_typed(config_path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    config = load_config(config_path)
    assert config.test_from == date(2022, 1, 1)
    assert config.random_state == 42
    assert config.sites == (Site("Somewhere, CA", 39.0, -121.0),)


def test_relative_data_path_is_resolved_from_config_location(config_path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert load_config(config_path).data_dir == config_path.parent / "data"


def test_absolute_environment_override_wins(config_path, tmp_path, monkeypatch):
    override = tmp_path / "other-data"
    monkeypatch.setenv("DATA_DIR", str(override))
    assert load_config(config_path).data_dir == override


def test_relative_environment_override_uses_config_location(config_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", "other-data")
    assert load_config(config_path).data_dir == config_path.parent / "other-data"


def test_empty_environment_override_falls_back_to_file(config_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", "")
    assert load_config(config_path).data_dir == config_path.parent / "data"


def test_relative_config_path_is_supported(config_path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.chdir(config_path.parent)
    assert load_config(Path("config.toml")).data_dir == config_path.parent / "data"


def test_reference_day_outside_the_sequence_is_refused(config_path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    config_path.write_text(CONFIG.replace("reference_day = 60", "reference_day = 80"))
    with pytest.raises(ValueError, match="reference_day"):
        load_config(config_path)


def test_config_is_immutable(config_path, monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    config = load_config(config_path)
    with pytest.raises(FrozenInstanceError):
        config.reference_day = 0
