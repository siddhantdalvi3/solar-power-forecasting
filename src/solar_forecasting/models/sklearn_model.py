from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from solar_forecasting.features.build_features import FEATURE_COLUMNS, build_feature_matrix


class SklearnModel:

    def __init__(self, target_column: str = "target_power_kw") -> None:
        self.target_column = target_column
        self.feature_columns = FEATURE_COLUMNS
        self.pipeline: Pipeline | None = None

    def fit(self, train_frame: pd.DataFrame) -> SklearnModel:
        featured = build_feature_matrix(train_frame)
        x_train = featured[self.feature_columns]
        y_train = featured[self.target_column].astype(float)

        categorical_cols = ["site_id"]
        numeric_cols = [
            col for col in self.feature_columns if col not in categorical_cols
        ]

        preprocessor = ColumnTransformer(transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"),
             categorical_cols),
            ("numeric", "passthrough", numeric_cols),
        ])

        estimator = RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )

        self.pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])
        self.pipeline.fit(x_train, y_train)
        return self

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.pipeline is None:
            raise ValueError("SklearnModel is not fitted")

        featured = build_feature_matrix(frame)
        pred = self.pipeline.predict(featured[self.feature_columns])

        out = frame[["site_id", "timestamp_utc"]].copy()
        out["prediction_kw"] = np.clip(pred, a_min=0, a_max=None)
        return out

    def save(self, model_path: Path) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "target_column": self.target_column,
            "feature_columns": self.feature_columns,
        }
        joblib.dump(payload, model_path)

    @classmethod
    def load(cls, model_path: Path) -> SklearnModel:
        payload = joblib.load(model_path)
        instance = cls(target_column=payload["target_column"])
        instance.pipeline = payload["pipeline"]
        instance.feature_columns = payload["feature_columns"]
        return instance
