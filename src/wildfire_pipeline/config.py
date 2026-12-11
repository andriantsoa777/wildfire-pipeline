"""Read the project settings from config.toml and the DATA_DIR environment variable."""

import os
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Config:
    data_dir: Path
    kaggle_handle: str
    sequence_days: int
    reference_day: int
    target: str
    test_from: date
    new_from: date
    random_state: int
    sites: tuple[Site, ...]


def load_config(path: Path | None = None) -> Config:
    """Load the settings; relative data paths are relative to the configuration file."""
    path = Path(path or DEFAULT_CONFIG_PATH).resolve()
    with path.open("rb") as file:
        raw = tomllib.load(file)

    data_dir = Path(os.environ.get("DATA_DIR") or raw["paths"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = path.parent / data_dir

    dataset, model = raw["dataset"], raw["model"]
    if not 0 < dataset["reference_day"] < dataset["sequence_days"]:
        raise ValueError("reference_day must be inside the sequence (0 < day < sequence_days)")
    return Config(
        data_dir=data_dir,
        kaggle_handle=str(dataset["kaggle_handle"]),
        sequence_days=int(dataset["sequence_days"]),
        reference_day=int(dataset["reference_day"]),
        target=str(model["target"]),
        test_from=date.fromisoformat(str(model["test_from"])),
        new_from=date.fromisoformat(str(model["new_from"])),
        random_state=int(model["random_state"]),
        sites=tuple(
            Site(str(s["name"]), float(s["latitude"]), float(s["longitude"]))
            for s in raw.get("sites", [])
        ),
    )
