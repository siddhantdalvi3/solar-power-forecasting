from __future__ import annotations

import pandas as pd

from solar_forecasting.models.baselines import ClimatologyModel, PersistenceModel


def _frame(start: str, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "site_id": "zone",
        "timestamp_utc": pd.date_range(start, periods=len(values), freq="h", tz="UTC"),
        "target_power_kw": values,
    })


def test_climatology_averages_same_month_and_hour() -> None:
    train = pd.concat([_frame("2020-06-01", [0.0, 10.0]), _frame("2020-06-02", [0.0, 30.0])])
    model = ClimatologyModel().fit(train)
    pred = model.predict(_frame("2020-06-20", [0.0, 0.0]))
    assert pred["prediction_kw"].tolist() == [0.0, 20.0]


def test_persistence_uses_previous_day_from_training_and_holdout() -> None:
    train = _frame("2020-06-01", list(range(24)))
    test = _frame("2020-06-02", [100.0 + h for h in range(48)])
    pred = PersistenceModel().fit(train).predict(test)["prediction_kw"].tolist()
    assert pred[:24] == list(range(24))
    assert pred[24:] == [100.0 + h for h in range(24)]


def test_persistence_falls_back_to_climatology_without_history() -> None:
    train = _frame("2020-06-01", [5.0] * 24)
    future = _frame("2020-06-10", [float("nan")] * 3).drop(columns="target_power_kw")
    pred = PersistenceModel().fit(train).predict(future)
    assert pred["prediction_kw"].tolist() == [5.0, 5.0, 5.0]
