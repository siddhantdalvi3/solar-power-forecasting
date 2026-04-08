from __future__ import annotations

import numpy as np
import pandas as pd

from solar_forecasting.features.build_features import build_feature_matrix


def test_build_feature_matrix_adds_time_columns() -> None:
    frame = pd.DataFrame({
        "site_id": ["a"],
        "timestamp_utc": ["2026-01-01T10:00:00Z"],
        "temperature_2m": [20.0],
        "relative_humidity_2m": [50.0],
        "cloud_cover": [10.0],
        "shortwave_radiation": [500.0],
        "direct_radiation": [250.0],
        "diffuse_radiation": [150.0],
    })

    out = build_feature_matrix(frame)

    assert "sin_hour" in out.columns
    assert "cos_day_of_year" in out.columns
    assert out.loc[0, "hour"] == 10


def test_build_feature_matrix_fills_missing_weather_columns() -> None:
    frame = pd.DataFrame({
        "site_id": ["a"],
        "timestamp_utc": ["2026-01-01T10:00:00Z"],
        "temperature_2m": [21.0],
    })

    out = build_feature_matrix(frame)

    assert out.loc[0, "relative_humidity_2m"] == 0.0
    assert out.loc[0, "cloud_cover"] == 0.0
    assert out.loc[0, "shortwave_radiation"] == 0.0
    assert out.loc[0, "direct_radiation"] == 0.0
    assert out.loc[0, "diffuse_radiation"] == 0.0


def test_cyclic_features_stay_within_unit_bounds() -> None:
    frame = pd.DataFrame({
        "site_id": ["a", "a", "a"],
        "timestamp_utc": [
            "2026-01-01T00:00:00Z",
            "2026-01-01T12:00:00Z",
            "2026-07-01T12:00:00Z",
        ],
        "temperature_2m": [10.0, 20.0, 30.0],
        "relative_humidity_2m": [20.0, 40.0, 60.0],
        "cloud_cover": [0.0, 50.0, 100.0],
        "shortwave_radiation": [0.0, 300.0, 800.0],
        "direct_radiation": [0.0, 100.0, 300.0],
        "diffuse_radiation": [0.0, 80.0, 200.0],
    })

    out = build_feature_matrix(frame)

    cyclic_cols = [
        "sin_hour", "cos_hour", "sin_day_of_year", "cos_day_of_year"
    ]
    for col in cyclic_cols:
        assert np.all(out[col] <= 1.0)
        assert np.all(out[col] >= -1.0)
