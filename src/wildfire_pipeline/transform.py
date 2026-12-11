"""Clean the raw daily weather, then turn it into one row per (place, day to predict).

Two sources share the same 15 gridMET variables:
- the Kaggle file: 75 consecutive daily rows per sample, the label on each row;
- the gridMET API: daily values for the monitored sites, stored as packed integers.
Both go through `weather_features`, so the model sees the same columns in training and in use.
"""

import numpy as np
import pandas as pd

WEATHER = [
    "pr", "rmax", "rmin", "sph", "srad", "tmmn", "tmmx", "vs",
    "bi", "fm100", "fm1000", "erc", "etr", "pet", "vpd",
]  # fmt: skip
TEMPERATURES = ["tmmn", "tmmx"]
MISSING_CODE = 32767  # gridMET stores 16-bit integers; this value means "no data"
KELVIN = 273.15
HISTORY_WINDOWS = (7, 30)  # days before the day to predict
DRY_DAY_MM = 1.0  # a day with less rain than this counts as dry
FEATURE_WINDOW = max(HISTORY_WINDOWS) + 1  # history + the day itself

# gridMET packs each value as an integer: physical value = integer * scale + offset.
# Read from the attributes of each dataset (scale_factor, add_offset) on the THREDDS server.
GRIDMET_PACKING = {
    "pr": (0.1, 0.0),
    "rmax": (0.1, 0.0),
    "rmin": (0.1, 0.0),
    "sph": (1e-5, 0.0),
    "srad": (0.1, 0.0),
    "tmmn": (0.1, 210.0),
    "tmmx": (0.1, 220.0),
    "vs": (0.1, 0.0),
    "bi": (1.0, 0.0),
    "fm100": (0.1, 0.0),
    "fm1000": (0.1, 0.0),
    "erc": (1.0, 0.0),
    "etr": (0.1, 0.0),
    "pet": (0.1, 0.0),
    "vpd": (0.01, 0.0),
}


def _feature_names() -> list[str]:
    names = list(WEATHER)
    for days in HISTORY_WINDOWS:
        names += [f"{v}_mean{days}d" for v in WEATHER if v != "pr"]
        names.append(f"pr_sum{days}d")  # for rain a total means more than a mean
    names.append("dry_days_30d")
    return names


FEATURES = _feature_names()
SEQUENCE_KEY = ["latitude", "longitude", "date_ref"]
SEQUENCE_COLUMNS = [*SEQUENCE_KEY, "ignition", *FEATURES]
SITE_DAILY_COLUMNS = ["site", "date", "latitude", "longitude", *WEATHER]


def clean_raw_days(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per place and day, in the order of the file (the order defines the sequences).

    Dates are parsed, numbers converted, the missing-value code 32767 becomes NaN,
    temperatures go from kelvin to °C, and the label Yes/No becomes 1/0.
    """
    df = raw.copy()
    df["date"] = pd.to_datetime(df["datetime"]).dt.normalize()
    for column in WEATHER:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df[WEATHER] = df[WEATHER].mask(df[WEATHER] == MISSING_CODE)
    df[TEMPERATURES] = df[TEMPERATURES] - KELVIN
    df["wildfire"] = df["Wildfire"].map({"Yes": 1, "No": 0})
    return df[["latitude", "longitude", "date", "wildfire", *WEATHER]].reset_index(drop=True)


def weather_features(window: np.ndarray) -> pd.DataFrame:
    """Features of the last day of each window, from that day and the days before it only.

    window: array (n, days, 15), days in time order, variables in the order of WEATHER, at
    least FEATURE_WINDOW days long. Any missing value in the 30 days of history or on the day
    itself makes the features of that window NaN.
    """
    window = np.asarray(window, dtype=float)
    if window.ndim != 3 or window.shape[1] < FEATURE_WINDOW or window.shape[2] != len(WEATHER):
        raise ValueError(f"window must have shape (n, >= {FEATURE_WINDOW}, {len(WEATHER)})")
    rain = WEATHER.index("pr")
    day = window[:, -1, :]
    history = window[:, :-1, :]

    columns = {v: day[:, j] for j, v in enumerate(WEATHER)}
    for days in HISTORY_WINDOWS:
        recent = history[:, -days:, :]
        for j, v in enumerate(WEATHER):
            if v != "pr":
                columns[f"{v}_mean{days}d"] = recent[:, :, j].mean(axis=1)
        columns[f"pr_sum{days}d"] = recent[:, :, rain].sum(axis=1)
    rain_30 = history[:, -30:, rain]
    dry = (rain_30 < DRY_DAY_MM).sum(axis=1).astype(float)
    dry[np.isnan(rain_30).any(axis=1)] = np.nan  # NaN < 1 is False: a gap is not a dry day
    columns["dry_days_30d"] = dry
    return pd.DataFrame(columns)[FEATURES]


def check_blocks(days: pd.DataFrame, sequence_days: int) -> None:
    """Raise ValueError unless every block of rows is one place on consecutive days."""
    if len(days) % sequence_days:
        raise ValueError(f"{len(days)} rows is not a multiple of {sequence_days}")
    n = len(days) // sequence_days
    lat = days["latitude"].to_numpy().reshape(n, sequence_days)
    lon = days["longitude"].to_numpy().reshape(n, sequence_days)
    dates = days["date"].to_numpy().reshape(n, sequence_days)
    one_place = (lat == lat[:, :1]).all(axis=1) & (lon == lon[:, :1]).all(axis=1)
    consecutive = (np.diff(dates, axis=1) == np.timedelta64(1, "D")).all(axis=1)
    bad = np.flatnonzero(~(one_place & consecutive))
    if bad.size:
        raise ValueError(f"{bad.size} block(s) mix places or skip days, first one: block {bad[0]}")


def build_sequences(
    days: pd.DataFrame, sequence_days: int = 75, reference_day: int = 60
) -> pd.DataFrame:
    """One row per sequence: place, reference date, label, and features of the reference day.

    Only days 0 .. reference_day are read. The days after it carry the label of the fire
    that was already burning: reading them would give the model the answer.
    """
    check_blocks(days, sequence_days)
    n = len(days) // sequence_days
    labels = days["wildfire"].to_numpy().reshape(n, sequence_days)
    if np.nansum(labels[:, :reference_day]) > 0:
        raise ValueError("an ignition label appears before the reference day")
    cube = days[WEATHER].to_numpy(dtype=float).reshape(n, sequence_days, len(WEATHER))
    window = cube[:, reference_day + 1 - FEATURE_WINDOW : reference_day + 1, :]

    reference = days.iloc[reference_day::sequence_days].reset_index(drop=True)
    sequences = pd.DataFrame(
        {
            "latitude": reference["latitude"],
            "longitude": reference["longitude"],
            "date_ref": reference["date"],
            "ignition": labels[:, reference_day],
        }
    )
    return pd.concat([sequences, weather_features(window)], axis=1)


def finalize_sequences(sequences: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated sequences and sequences with missing weather, sort by date and place."""
    return (
        sequences.drop_duplicates(SEQUENCE_KEY, keep="first")
        .dropna(subset=["ignition", *FEATURES])
        .astype({"ignition": int})
        .sort_values(["date_ref", "latitude", "longitude"], kind="stable")
        .loc[:, SEQUENCE_COLUMNS]
        .reset_index(drop=True)
    )


def clean_gridmet(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per site and day, in physical units (°C for temperatures).

    The API returns packed integers: each one is unpacked with its scale and offset; the
    missing-value code becomes NaN. A day whose minimum temperature is above its maximum is
    impossible: it is dropped, so it counts as a missing day. One row per (site, date) is
    kept, sorted.
    """
    df = raw.copy()
    df["date"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    for column, (scale, offset) in GRIDMET_PACKING.items():
        packed = pd.to_numeric(df[column], errors="coerce")
        df[column] = packed.mask(packed == MISSING_CODE) * scale + offset
    df[TEMPERATURES] = df[TEMPERATURES] - KELVIN
    impossible = df["tmmn"] > df["tmmx"]  # False when either value is missing
    return (
        df[~impossible]
        .dropna(subset=["date"])
        .drop_duplicates(["site", "date"], keep="last")
        .sort_values(["site", "date"], kind="stable")
        .loc[:, SITE_DAILY_COLUMNS]
        .reset_index(drop=True)
    )


def site_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Features of every site and day that has the 30 previous days without a gap.

    Returns site, date and FEATURES: the same columns as the training sequences.
    """
    parts = []
    for site, group in daily.sort_values(["site", "date"]).groupby("site", sort=True):
        values = group[WEATHER].to_numpy(dtype=float)
        dates = group["date"].to_numpy()
        if len(group) < FEATURE_WINDOW:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(values, FEATURE_WINDOW, axis=0)
        windows = windows.transpose(0, 2, 1)  # (n, days, variables)
        span = dates[FEATURE_WINDOW - 1 :] - dates[: len(dates) - FEATURE_WINDOW + 1]
        complete = span == np.timedelta64(FEATURE_WINDOW - 1, "D")
        features = weather_features(windows[complete])
        features.insert(0, "date", dates[FEATURE_WINDOW - 1 :][complete])
        features.insert(0, "site", site)
        parts.append(features)
    if not parts:
        return pd.DataFrame(columns=["site", "date", *FEATURES])
    return pd.concat(parts, ignore_index=True)
