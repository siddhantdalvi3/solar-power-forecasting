from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from solar_forecasting.models.prophet_model import ProphetModel
from solar_forecasting.models.sklearn_model import SklearnModel


class HybridModel:

    def __init__(self) -> None:
        self.prophet_model = ProphetModel()
        self.residual_model = SklearnModel(target_column="residual_kw")

    def fit(self, train_frame: pd.DataFrame) -> HybridModel:
        self.prophet_model.fit(train_frame)

        base_pred = self.prophet_model.predict(train_frame)
        residual_frame = train_frame.merge(base_pred,
                                           on=["site_id", "timestamp_utc"],
                                           how="left")
        residual_frame["residual_kw"] = residual_frame[
            "target_power_kw"] - residual_frame["prediction_kw"]
        residual_frame = residual_frame.drop(columns=["prediction_kw"])

        self.residual_model.fit(residual_frame)
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        base_pred = self.prophet_model.predict(frame)
        residual_pred = self.residual_model.predict(frame).rename(
            columns={"prediction_kw": "residual_kw"})

        merged = base_pred.merge(residual_pred,
                                 on=["site_id", "timestamp_utc"],
                                 how="left")
        merged["prediction_kw"] = (merged["prediction_kw"] +
                                   merged["residual_kw"].fillna(0.0)).clip(
                                       lower=0)
        return merged[["site_id", "timestamp_utc", "prediction_kw"]]

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "prophet_models": self.prophet_model.models,
            "residual_pipeline": self.residual_model.pipeline,
            "feature_columns": self.residual_model.feature_columns,
        }
        joblib.dump(payload, model_path)

    @classmethod
    def load(cls, model_path: Path) -> HybridModel:
        payload = joblib.load(model_path)

        instance = cls()
        instance.prophet_model.models = payload["prophet_models"]
        instance.residual_model.pipeline = payload["residual_pipeline"]
        instance.residual_model.feature_columns = payload["feature_columns"]
        return instance
