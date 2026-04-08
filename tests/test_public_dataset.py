from __future__ import annotations

from pathlib import Path

import pandas as pd

from solar_forecasting.data import public_dataset
from solar_forecasting.data.open_meteo_client import OpenMeteoClient


class DummyClient(OpenMeteoClient):

    def fetch_hourly_history(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        del lat, lon, start_date, end_date
        timestamps = pd.to_datetime(
            ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], utc=True)
        return pd.DataFrame({
            "timestamp_utc": timestamps,
            "temperature_2m": [20.0, 20.0],
            "relative_humidity_2m": [50.0, 50.0],
            "cloud_cover": [20.0, 80.0],
            "shortwave_radiation": [300.0, 0.0],
            "direct_radiation": [120.0, 0.0],
            "diffuse_radiation": [80.0, 0.0],
        })


def test_build_training_frame_tracks_benchmark_vs_bootstrap(
        monkeypatch, tmp_path: Path) -> None:
    sites = pd.DataFrame([{
        "site_id": "site_a",
        "lat": 1.0,
        "lon": 2.0,
        "capacity_kw": 50.0
    }])

    def fake_benchmark_labels(**kwargs) -> pd.DataFrame:
        del kwargs
        return pd.DataFrame({
            "site_id": ["site_a"],
            "timestamp_utc":
            pd.to_datetime(["2026-01-01T00:00:00Z"], utc=True),
            "target_power_kw": [10.0],
            "label_source": ["benchmark_opsd"],
        })

    monkeypatch.setattr(public_dataset, "_build_opsd_site_labels",
                        fake_benchmark_labels)

    out = public_dataset.build_training_frame(
        sites=sites,
        client=DummyClient(),
        start_date="2026-01-01",
        end_date="2026-01-01",
        benchmark_source="opsd",
        raw_dir=tmp_path,
    )

    assert set(out["label_source"]) == {"benchmark_opsd", "bootstrap"}


def test_user_labels_take_priority_over_benchmark(monkeypatch,
                                                  tmp_path: Path) -> None:
    sites = pd.DataFrame([{
        "site_id": "site_a",
        "lat": 1.0,
        "lon": 2.0,
        "capacity_kw": 50.0
    }])

    def fake_benchmark_labels(**kwargs) -> pd.DataFrame:
        del kwargs
        return pd.DataFrame({
            "site_id": ["site_a", "site_a"],
            "timestamp_utc":
            pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
                           utc=True),
            "target_power_kw": [5.0, 6.0],
            "label_source": ["benchmark_opsd", "benchmark_opsd"],
        })

    labels_file = tmp_path / "labels.csv"
    pd.DataFrame({
        "site_id": ["site_a"],
        "timestamp_utc": ["2026-01-01T00:00:00Z"],
        "target_power_kw": [99.0],
    }).to_csv(labels_file, index=False)

    monkeypatch.setattr(public_dataset, "_build_opsd_site_labels",
                        fake_benchmark_labels)

    out = public_dataset.build_training_frame(
        sites=sites,
        client=DummyClient(),
        start_date="2026-01-01",
        end_date="2026-01-01",
        labels_file=labels_file,
        benchmark_source="opsd",
        raw_dir=tmp_path,
    ).sort_values("timestamp_utc")

    assert out.iloc[0]["target_power_kw"] == 99.0
    assert out.iloc[0]["label_source"] == "user_labels"
    assert out.iloc[1]["label_source"] == "benchmark_opsd"
