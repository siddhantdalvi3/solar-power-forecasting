from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_COLUMNS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
]

TIME_COLUMNS = [
    "hour",
    "day_of_year",
    "day_of_week",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "sin_day_of_year",
    "cos_day_of_year",
]

FEATURE_COLUMNS = ["site_id", *WEATHER_COLUMNS, *TIME_COLUMNS]


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)

    out["hour"] = out["timestamp_utc"].dt.hour
    out["day_of_year"] = out["timestamp_utc"].dt.dayofyear
    out["day_of_week"] = out["timestamp_utc"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    out["sin_hour"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["sin_day_of_year"] = np.sin(2 * np.pi * out["day_of_year"] / 365.0)
    out["cos_day_of_year"] = np.cos(2 * np.pi * out["day_of_year"] / 365.0)

    for col in WEATHER_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0

    return out


def build_feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    featured = add_time_features(frame)
    featured[FEATURE_COLUMNS[1:]] = featured[FEATURE_COLUMNS[1:]].fillna(0.0)
    return featured
