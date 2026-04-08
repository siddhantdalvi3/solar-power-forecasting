from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from solar_forecasting import cli


@dataclass
class DummySettings:
    data_root: Path
    default_horizon_hours: int = 24
    history_days: int = 60

    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_root / "artifacts"

    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def resolved_sites_file(self) -> Path:
        return self.data_root / "sites.csv"

    def ensure_dirs(self) -> None:
        for path in [
                self.data_root, self.processed_dir, self.artifacts_dir,
                self.raw_dir
        ]:
            path.mkdir(parents=True, exist_ok=True)


class DummyModel:

    def fit(self, frame: pd.DataFrame) -> DummyModel:
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        pred = frame[
            "target_power_kw"] if "target_power_kw" in frame.columns else 1.0
        out = frame[["site_id", "timestamp_utc"]].copy()
        out["prediction_kw"] = pred
        return out

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text("dummy", encoding="utf-8")


class DummyWeatherClient:

    def fetch_hourly_forecast(self, lat: float, lon: float,
                              horizon_hours: int) -> pd.DataFrame:
        del lat, lon
        ts = pd.date_range("2026-01-01",
                           periods=horizon_hours,
                           freq="h",
                           tz="UTC")
        return pd.DataFrame({
            "timestamp_utc": ts,
            "temperature_2m": [20.0] * horizon_hours,
            "relative_humidity_2m": [40.0] * horizon_hours,
            "cloud_cover": [10.0] * horizon_hours,
            "shortwave_radiation": [300.0] * horizon_hours,
            "direct_radiation": [100.0] * horizon_hours,
            "diffuse_radiation": [80.0] * horizon_hours,
        })


def _write_training_frame(path: Path, hours: int = 120) -> None:
    ts = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "site_id": ["site_a"] * hours,
        "timestamp_utc":
        ts,
        "target_power_kw": [10.0 + (i % 5) for i in range(hours)],
        "temperature_2m": [20.0] * hours,
        "relative_humidity_2m": [40.0] * hours,
        "cloud_cover": [15.0] * hours,
        "shortwave_radiation": [300.0] * hours,
        "direct_radiation": [100.0] * hours,
        "diffuse_radiation": [80.0] * hours,
    })
    frame.to_parquet(path, index=False)


def _seed_metric_file(processed_dir: Path, model: str, rmse: float) -> None:
    payload = {"mae": rmse, "rmse": rmse, "mape": rmse, "nrmse": rmse}
    with (processed_dir / f"metrics_{model}.json").open(
            "w", encoding="utf-8") as fp:
        json.dump(payload, fp)


def _seed_backtest_metric_file(processed_dir: Path, model: str,
                               rmse: float) -> None:
    payload = {
        "overall": {
            "mae": rmse,
            "rmse": rmse,
            "mape": rmse,
            "nrmse": rmse
        },
        "split_mean": {
            "mae": rmse,
            "rmse": rmse,
            "mape": rmse,
            "nrmse": rmse
        },
        "split_std": {
            "mae": 0.1,
            "rmse": 0.1,
            "mape": 0.1,
            "nrmse": 0.1
        },
    }
    with (processed_dir / f"backtest_metrics_{model}.json").open(
            "w", encoding="utf-8") as fp:
        json.dump(payload, fp)


def test_select_best_model_from_metrics(monkeypatch, tmp_path: Path) -> None:
    settings = DummySettings(tmp_path / "data")
    settings.ensure_dirs()

    _seed_metric_file(settings.processed_dir, "prophet", 2.0)
    _seed_metric_file(settings.processed_dir, "sklearn", 1.5)
    _seed_metric_file(settings.processed_dir, "hybrid", 3.0)

    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    assert cli._select_best_model_from_metrics() == "sklearn"


def test_cmd_evaluate_auto_writes_backtest_reports(monkeypatch,
                                                   tmp_path: Path) -> None:
    settings = DummySettings(tmp_path / "data")
    settings.ensure_dirs()

    _write_training_frame(settings.processed_dir / "training_data.parquet",
                          hours=120)
    _seed_metric_file(settings.processed_dir, "prophet", 2.0)
    _seed_metric_file(settings.processed_dir, "sklearn", 1.0)
    _seed_metric_file(settings.processed_dir, "hybrid", 3.0)

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "_load_model", lambda model_name: DummyModel())
    monkeypatch.setattr(cli, "_build_model", lambda model_name: DummyModel())

    args = argparse.Namespace(
        model="auto",
        horizon_hours=24,
        backtest_splits=2,
        backtest_step_hours=24,
    )
    cli.cmd_evaluate(args)

    assert (settings.processed_dir / "metrics_sklearn.json").exists()
    assert (settings.processed_dir / "backtest_metrics_sklearn.json").exists()
    assert (settings.processed_dir / "model_card_sklearn.md").exists()
    assert (settings.processed_dir / "report_evaluate_sklearn.json").exists()


def test_cmd_forecast_auto_uses_best_model(monkeypatch,
                                           tmp_path: Path) -> None:
    settings = DummySettings(tmp_path / "data")
    settings.ensure_dirs()

    pd.DataFrame([{
        "site_id": "site_a",
        "lat": 1.0,
        "lon": 2.0,
        "capacity_kw": 50.0
    }]).to_csv(settings.resolved_sites_file, index=False)

    _seed_metric_file(settings.processed_dir, "prophet", 0.8)
    _seed_metric_file(settings.processed_dir, "sklearn", 1.1)
    _seed_metric_file(settings.processed_dir, "hybrid", 1.4)

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "OpenMeteoClient", DummyWeatherClient)
    monkeypatch.setattr(cli, "_load_model", lambda model_name: DummyModel())

    args = argparse.Namespace(model="auto", horizon_hours=4)
    cli.cmd_forecast(args)

    assert (settings.processed_dir / "forecast_prophet.csv").exists()
    assert (settings.processed_dir / "report_forecast_prophet.json").exists()


def test_cmd_summarize_writes_consolidated_outputs(monkeypatch,
                                                   tmp_path: Path) -> None:
    settings = DummySettings(tmp_path / "data")
    settings.ensure_dirs()

    _seed_metric_file(settings.processed_dir, "prophet", 2.0)
    _seed_metric_file(settings.processed_dir, "sklearn", 1.0)
    _seed_metric_file(settings.processed_dir, "hybrid", 3.0)
    _seed_backtest_metric_file(settings.processed_dir, "prophet", 1.9)
    _seed_backtest_metric_file(settings.processed_dir, "sklearn", 1.1)

    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    args = argparse.Namespace(sort_by="holdout_rmse")
    cli.cmd_summarize(args)

    assert (settings.processed_dir / "experiment_summary.csv").exists()
    assert (settings.processed_dir / "experiment_summary.md").exists()
    assert (settings.processed_dir / "experiment_summary.json").exists()

    with (settings.processed_dir / "experiment_summary.json").open(
            "r", encoding="utf-8") as fp:
        payload = json.load(fp)
    assert payload["best_holdout_model"] == "sklearn"
