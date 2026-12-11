"""Check the data before it is used and before it is saved."""

import pandas as pd
import pandera.pandas as pa

from wildfire_pipeline.transform import FEATURES, MISSING_CODE, WEATHER

# Physical ranges in the units of the CLEAN tables (temperatures in °C). Chosen from the whole
# Kaggle file (min and max of each variable over 9.5 million days), with a margin.
CLEAN_RANGES = {
    "pr": (0, 600),  # mm/day; Kaggle maximum 528
    "rmax": (0, 100),  # %
    "rmin": (0, 100),
    "sph": (0, 0.03),  # kg/kg
    "srad": (0, 500),  # W/m²
    "tmmn": (-60, 50),  # °C; Kaggle extremes -42 and 37
    "tmmx": (-50, 60),  # °C; Kaggle extremes -31 and 51
    "vs": (0, 40),  # m/s
    "bi": (0, 300),  # burning index
    "fm100": (0, 60),  # % dead fuel moisture
    "fm1000": (0, 70),
    "erc": (0, 200),  # energy release component
    "etr": (0, 35),  # mm/day
    "pet": (0, 25),
    "vpd": (0, 12),  # kPa
}
KELVIN_RANGES = {"tmmn": (200, 330), "tmmx": (210, 340)}
CONUS = {"latitude": (24, 50), "longitude": (-125.5, -66)}


def _in_range_or_missing_code(low: float, high: float) -> pa.Check:
    """The Kaggle file keeps gridMET's missing-value code: allowed here, removed by cleaning."""
    return pa.Check(
        lambda s: s.between(low, high) | (s == MISSING_CODE),
        error=f"in_range({low}, {high}) or {MISSING_CODE}",
    )


RAW_DAYS_SCHEMA = pa.DataFrameSchema(
    {
        "latitude": pa.Column(float, pa.Check.in_range(*CONUS["latitude"]), coerce=True),
        "longitude": pa.Column(float, pa.Check.in_range(*CONUS["longitude"]), coerce=True),
        "datetime": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$")),
        "Wildfire": pa.Column(str, pa.Check.isin(["Yes", "No"])),
        **{
            v: pa.Column(
                float,
                _in_range_or_missing_code(*KELVIN_RANGES.get(v, CLEAN_RANGES[v])),
                coerce=True,  # the frozen copy is read as text then converted
            )
            for v in WEATHER
        },
    },
    strict=True,  # a new or renamed column in the Kaggle file stops the pipeline
)

SEQUENCES_SCHEMA = pa.DataFrameSchema(
    {
        "latitude": pa.Column(float, pa.Check.in_range(*CONUS["latitude"])),
        "longitude": pa.Column(float, pa.Check.in_range(*CONUS["longitude"])),
        "date_ref": pa.Column("datetime64[ns]", nullable=False),
        "ignition": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        # Every feature is described: with strict=True, a column computed from days after the
        # reference day (or the label itself under another name) cannot slip into the table.
        **{
            f: pa.Column(float, pa.Check.in_range(*CLEAN_RANGES[f]), nullable=False)
            for f in FEATURES
            if f in CLEAN_RANGES
        },
        **{
            f: pa.Column(float, pa.Check.in_range(*CLEAN_RANGES[f.split("_")[0]]), nullable=False)
            for f in FEATURES
            if "_mean" in f
        },
        "pr_sum7d": pa.Column(float, pa.Check.in_range(0, 7 * 600), nullable=False),
        "pr_sum30d": pa.Column(float, pa.Check.in_range(0, 30 * 600), nullable=False),
        "dry_days_30d": pa.Column(float, pa.Check.in_range(0, 30), nullable=False),
    },
    strict=True,
    unique=["latitude", "longitude", "date_ref"],  # the same sample is never counted twice
    checks=pa.Check(
        lambda df: df["date_ref"].is_monotonic_increasing, error="sequences sorted by date"
    ),
)

RAW_WEATHER_SCHEMA = pa.DataFrameSchema(
    {
        "site": pa.Column(str, nullable=False),
        "time": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}T00:00:00Z$")),
        # gridMET sends unsigned 16-bit integers: anything else is not what we expect.
        **{
            v: pa.Column(float, pa.Check.in_range(0, MISSING_CODE), coerce=True, nullable=True)
            for v in WEATHER
        },
    },
    strict=False,  # latitude and longitude are added by us
)

SITES_DAILY_SCHEMA = pa.DataFrameSchema(
    {
        "site": pa.Column(str, nullable=False),
        "date": pa.Column("datetime64[ns]", nullable=False),
        "latitude": pa.Column(float, pa.Check.in_range(*CONUS["latitude"])),
        "longitude": pa.Column(float, pa.Check.in_range(*CONUS["longitude"])),
        # A missing value is allowed on a provisional day, but never a value out of range:
        # forgetting to unpack (tmmx = 816) or to convert kelvin (tmmx = 300) is caught here.
        **{
            v: pa.Column(float, pa.Check.in_range(*CLEAN_RANGES[v]), nullable=True) for v in WEATHER
        },
    },
    strict=True,
    unique=["site", "date"],
    checks=pa.Check(
        lambda df: bool((df.sort_values(["site", "date"]).index == df.index).all()),
        error="rows sorted by site then date",
    ),
)


def validate_raw_days(df: pd.DataFrame) -> pd.DataFrame:
    """Check the raw Kaggle rows. lazy=True reports every problem, not only the first."""
    return RAW_DAYS_SCHEMA.validate(df, lazy=True)


def validate_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Check the training table before it is written to disk."""
    return SEQUENCES_SCHEMA.validate(df, lazy=True)


def validate_raw_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Check what the gridMET API returned."""
    return RAW_WEATHER_SCHEMA.validate(df, lazy=True)


def validate_sites_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Check the daily weather table of the monitored sites before it is written to disk."""
    return SITES_DAILY_SCHEMA.validate(df, lazy=True)
