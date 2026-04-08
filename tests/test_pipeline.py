from __future__ import annotations

import pandas as pd

from solar_forecasting.pipeline import rolling_origin_splits, split_train_test


def _sample_frame(hours: int = 120) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    rows = []
    for site in ["a", "b"]:
        for ts in index:
            rows.append({
                "site_id": site,
                "timestamp_utc": ts,
                "target_power_kw": 10.0,
            })
    return pd.DataFrame(rows)


def test_split_train_test_per_site_horizon() -> None:
    frame = _sample_frame(hours=60)

    train, test = split_train_test(frame, horizon_hours=24)

    assert len(test) == 48
    assert len(train) == 72
    assert set(test["site_id"].value_counts().tolist()) == {24}


def test_rolling_origin_splits_shape() -> None:
    frame = _sample_frame(hours=140)

    splits = rolling_origin_splits(frame,
                                   horizon_hours=24,
                                   n_splits=3,
                                   step_hours=12)

    assert len(splits) == 3
    for train, test in splits:
        assert set(test["site_id"].value_counts().tolist()) == {24}
        assert train["timestamp_utc"].max() < test["timestamp_utc"].min()


def test_rolling_origin_raises_when_insufficient_history() -> None:
    frame = _sample_frame(hours=48)

    try:
        rolling_origin_splits(frame, horizon_hours=24, n_splits=3)
    except ValueError as exc:
        assert "Not enough rows" in str(exc)
    else:
        raise AssertionError("Expected ValueError for insufficient rows")
