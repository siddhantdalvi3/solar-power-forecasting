from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from prophet import Prophet


class ProphetModel:

    def __init__(self) -> None:
        self.models: dict[str, Prophet] = {}

    @staticmethod
    def _to_ds(series: pd.Series) -> pd.Series:
        return pd.to_datetime(
            series, utc=True).dt.tz_convert("UTC").dt.tz_localize(None)

    def fit(self, train_frame: pd.DataFrame) -> ProphetModel:
        self.models = {}
        for site_id, group in train_frame.groupby("site_id"):
            model = Prophet()
            model.add_seasonality(name="daily", period=1, fourier_order=8)
            model.add_seasonality(name="weekly", period=7, fourier_order=6)
            model.add_seasonality(name="yearly",
                                  period=365.25,
                                  fourier_order=10)
            prophet_df = pd.DataFrame({
                "ds":
                self._to_ds(group["timestamp_utc"]),
                "y":
                group["target_power_kw"].astype(float),
            })
            model.fit(prophet_df)
            self.models[str(site_id)] = model
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows: list[pd.DataFrame] = []

        for site_id, group in frame.groupby("site_id"):
            key = str(site_id)
            if key not in self.models:
                raise ValueError(
                    f"No trained Prophet model for site {site_id}")

            future = pd.DataFrame({"ds": self._to_ds(group["timestamp_utc"])})
            pred = self.models[key].predict(future)

            out = group[["site_id", "timestamp_utc"]].copy()
            out["prediction_kw"] = pred["yhat"].clip(lower=0).to_numpy()
            rows.append(out)

        return pd.concat(rows, ignore_index=True)

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models}, model_path)

    @classmethod
    def load(cls, model_path: Path) -> ProphetModel:
        payload = joblib.load(model_path)
        instance = cls()
        instance.models = payload["models"]
        return instance
