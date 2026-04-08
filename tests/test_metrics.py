from __future__ import annotations

import pandas as pd

from solar_forecasting.evaluation.metrics import compute_metrics, summarize_backtest_metrics


def test_compute_metrics_non_negative() -> None:
    y_true = pd.Series([10.0, 20.0, 30.0])
    y_pred = pd.Series([12.0, 18.0, 29.0])

    metrics = compute_metrics(y_true, y_pred)

    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
    assert metrics["mape"] >= 0
    assert metrics["nrmse"] >= 0


def test_summarize_backtest_metrics_outputs_expected_frames() -> None:
    frame = pd.DataFrame({
        "split_index": [1, 1, 2, 2],
        "site_id": ["a", "b", "a", "b"],
        "target_power_kw": [10.0, 12.0, 11.0, 13.0],
        "prediction_kw": [9.0, 11.5, 10.5, 12.5],
    })

    overall, by_split, by_site_split = summarize_backtest_metrics(frame)

    assert overall["rmse"] >= 0
    assert len(by_split) == 2
    assert len(by_site_split) == 4
