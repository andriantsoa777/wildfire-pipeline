"""Step 1 of the pipeline: get the raw data, from the frozen copy, Kaggle or the gridMET API."""

import io
import time
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from wildfire_pipeline.config import Site
from wildfire_pipeline.transform import WEATHER

FROZEN_SAMPLE = "wildfire_sample.csv.gz"  # 2,000 sequences of the Kaggle file, unchanged
FROZEN_WEATHER = "gridmet_sites.csv"  # gridMET for the monitored sites, as the API returned it
KAGGLE_FILE = "Wildfire_Dataset.csv"

GRIDMET_URL = (
    "https://thredds.northwestknowledge.net/thredds/ncss/grid/"
    "agg_met_{short}_1979_CurrentYear_CONUS.nc"
)
# short name in the Kaggle file -> variable name on the gridMET server
GRIDMET_VARIABLES = {
    "pr": "precipitation_amount",
    "rmax": "daily_maximum_relative_humidity",
    "rmin": "daily_minimum_relative_humidity",
    "sph": "daily_mean_specific_humidity",
    "srad": "daily_mean_shortwave_radiation_at_surface",
    "tmmn": "daily_minimum_temperature",
    "tmmx": "daily_maximum_temperature",
    "vs": "daily_mean_wind_speed",
    "bi": "daily_mean_burning_index_g",
    "fm100": "dead_fuel_moisture_100hr",
    "fm1000": "dead_fuel_moisture_1000hr",
    "erc": "daily_mean_energy_release_component-g",
    "etr": "daily_mean_reference_evapotranspiration_alfalfa",
    "pet": "daily_mean_reference_evapotranspiration_grass",
    "vpd": "daily_mean_vapor_pressure_deficit",
}
RAW_WEATHER_COLUMNS = ["site", "latitude", "longitude", "time", *WEATHER]
TIMEOUT_SECONDS = 60
PAUSE_SECONDS = 0.2  # one request at a time, with a pause: a shared university server


def frozen_sample_path(data_dir: Path) -> Path:
    """The frozen sample of the Kaggle file, shipped with the repository. Works offline."""
    return Path(data_dir) / "frozen" / FROZEN_SAMPLE


def fetch_kaggle(handle: str) -> Path:
    """Download the full Kaggle file (1.1 GB, once: kagglehub keeps a cache) and return its path.

    The dataset is public: no account is needed. A Kaggle token in the environment
    (KAGGLE_API_TOKEN, never in a committed file) is used if present.
    """
    import kagglehub  # imported here: only this source needs it

    return Path(kagglehub.dataset_download(handle)) / KAGGLE_FILE


def read_raw_chunks(
    path: Path, sequence_days: int, sequences_per_chunk: int = 20_000
) -> Iterator[pd.DataFrame]:
    """Read the raw daily file in pieces that never cut a sequence in two."""
    yield from pd.read_csv(path, chunksize=sequence_days * sequences_per_chunk)


def load_frozen_weather(data_dir: Path) -> pd.DataFrame:
    """The dated gridMET download of the monitored sites. Works offline."""
    return pd.read_csv(Path(data_dir) / "frozen" / FROZEN_WEATHER)


def fetch_gridmet(site: Site, start: date, end: date) -> pd.DataFrame:
    """Daily gridMET values for one site, start <= day <= end, as packed integers.

    One request per variable (gridMET stores each variable in its own dataset). The most
    recent day available is usually one or two days ago; later days are simply absent.
    """
    table = None
    for short, name in GRIDMET_VARIABLES.items():
        response = requests.get(
            GRIDMET_URL.format(short=short),
            params={
                "var": name,
                "latitude": site.latitude,
                "longitude": site.longitude,
                "time_start": f"{start.isoformat()}T00:00:00Z",
                "time_end": f"{end.isoformat()}T00:00:00Z",
                "accept": "csv",
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        part = pd.read_csv(io.StringIO(response.text)) if response.text.strip() else None
        if part is None or part.empty:
            return pd.DataFrame(columns=RAW_WEATHER_COLUMNS)
        # columns: time, latitude[unit=...], longitude[unit=...], <variable>[unit=...]
        part = part.iloc[:, [0, 3]].set_axis(["time", short], axis=1)
        table = part if table is None else table.merge(part, on="time", how="outer")
        time.sleep(PAUSE_SECONDS)
    table.insert(0, "site", site.name)
    table.insert(1, "latitude", site.latitude)
    table.insert(2, "longitude", site.longitude)
    return table[RAW_WEATHER_COLUMNS]


def fetch_weather(sites: tuple[Site, ...], start: date, end: date) -> pd.DataFrame:
    """gridMET for every site, one after the other."""
    parts = [fetch_gridmet(site, start, end) for site in sites]
    parts = [part for part in parts if not part.empty]
    if not parts:
        return pd.DataFrame(columns=RAW_WEATHER_COLUMNS)
    return pd.concat(parts, ignore_index=True)
