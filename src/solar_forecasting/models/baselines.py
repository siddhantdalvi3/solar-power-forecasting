"""Simple reference forecasts that the real models have to beat."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

KEY = ["site_id", "timestamp_utc"]


class ClimatologyModel:
    """Average output for the same site, month and hour in the training data."""

    def __init__(self, target_column: str = "target_power_kw") -> None:
        self.target_column = target_column
        self.profile: pd.DataFrame | None = None

    @staticmethod
    def _keys(frame: pd.DataFrame) -> pd.DataFrame:
        timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True)
        return pd.DataFrame({
            "site_id": frame["site_id"].astype(str).to_numpy(),
            "month": timestamps.dt.month.to_numpy(),
            "hour": timestamps.dt.hour.to_numpy(),
        }, index=frame.index)

    def fit(self, train_frame: pd.DataFrame) -> ClimatologyModel:
        keyed = self._keys(train_frame)
        keyed["value"] = train_frame[self.target_column].astype(float)
        self.profile = keyed.groupby(["site_id", "month", "hour"],
                                     as_index=False)["value"].mean()
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.profile is None:
            raise ValueError("ClimatologyModel is not fitted")
        keyed = self._keys(frame).merge(self.profile, on=["site_id", "month", "hour"],
                                        how="left")
        out = frame[KEY].copy()
        out["prediction_kw"] = keyed["value"].fillna(0.0).to_numpy()
        return out

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"profile": self.profile, "target_column": self.target_column},
                    model_path)

    @classmethod
    def load(cls, model_path: Path) -> ClimatologyModel:
        payload = joblib.load(model_path)
        instance = cls(target_column=payload["target_column"])
        instance.profile = payload["profile"]
        return instance


class PersistenceModel:
    """Output at the same hour on the previous day, a standard day-ahead baseline.

    It uses actual output from the frame it predicts when that is available (yesterday
    is known when forecasting today) and falls back to climatology otherwise.
    """

    def __init__(self, target_column: str = "target_power_kw") -> None:
        self.target_column = target_column
        self.history: pd.DataFrame | None = None
        self.fallback = ClimatologyModel(target_column)

    def fit(self, train_frame: pd.DataFrame) -> PersistenceModel:
        self.fallback.fit(train_frame)
        frame = train_frame[[*KEY, self.target_column]].copy()
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
        last = frame.groupby("site_id")["timestamp_utc"].transform("max")
        self.history = frame[frame["timestamp_utc"] > last - pd.Timedelta(hours=24)]
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.history is None:
            raise ValueError("PersistenceModel is not fitted")
        known = self.history
        if self.target_column in frame.columns:
            current = frame[[*KEY, self.target_column]].copy()
            current["timestamp_utc"] = pd.to_datetime(current["timestamp_utc"], utc=True)
            known = pd.concat([known, current.dropna(subset=[self.target_column])])
        known = known.drop_duplicates(KEY, keep="last").copy()
        known["timestamp_utc"] = known["timestamp_utc"] + pd.Timedelta(hours=24)
        known = known.rename(columns={self.target_column: "yesterday"})

        out = frame[KEY].copy()
        out["timestamp_utc"] = pd.to_datetime(out["timestamp_utc"], utc=True)
        out["site_id"] = out["site_id"].astype(str)
        known["site_id"] = known["site_id"].astype(str)
        merged = out.merge(known, on=KEY, how="left")
        fallback = self.fallback.predict(frame)["prediction_kw"].to_numpy()
        out["prediction_kw"] = merged["yesterday"].fillna(
            pd.Series(fallback, index=merged.index)).to_numpy()
        return out

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"history": self.history, "profile": self.fallback.profile,
                     "target_column": self.target_column}, model_path)

    @classmethod
    def load(cls, model_path: Path) -> PersistenceModel:
        payload = joblib.load(model_path)
        instance = cls(target_column=payload["target_column"])
        instance.history = payload["history"]
        instance.fallback.profile = payload["profile"]
        return instance
