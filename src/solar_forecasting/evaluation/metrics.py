from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    diff = y_true - y_pred
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(np.square(diff))))

    denominator = y_true.abs().replace(0, np.nan)
    mape = float((np.abs(diff) / denominator).dropna().mean() *
                 100) if denominator.notna().any() else 0.0

    y_range = float(y_true.max() - y_true.min())
    nrmse = float(rmse / y_range) if y_range > 0 else 0.0

    return {"mae": mae, "rmse": rmse, "mape": mape, "nrmse": nrmse}


def summarize_metrics(
        predictions: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    overall = compute_metrics(predictions["target_power_kw"],
                              predictions["prediction_kw"])

    by_site = (predictions.groupby(
        "site_id", as_index=False).apply(lambda g: pd.Series(
            compute_metrics(g["target_power_kw"], g["prediction_kw"]))).
               reset_index(drop=True))

    return overall, by_site


def write_metrics(overall: dict[str, float], by_site: pd.DataFrame,
                  out_dir: Path, model_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"metrics_{model_name}.json").open("w",
                                                       encoding="utf-8") as fp:
        json.dump(overall, fp, indent=2)
    by_site.to_csv(out_dir / f"metrics_{model_name}_by_site.csv", index=False)


def summarize_backtest_metrics(
    backtest_predictions: pd.DataFrame,
    split_column: str = "split_index",
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    required = {split_column, "site_id", "target_power_kw", "prediction_kw"}
    missing = required - set(backtest_predictions.columns)
    if missing:
        raise ValueError(
            f"Missing required backtest columns: {sorted(missing)}")

    overall = compute_metrics(backtest_predictions["target_power_kw"],
                              backtest_predictions["prediction_kw"])

    by_split = (backtest_predictions.groupby(
        split_column, as_index=False).apply(lambda g: pd.Series(
            compute_metrics(g["target_power_kw"], g["prediction_kw"]))).
                reset_index(drop=True))

    by_site_split = (backtest_predictions.groupby(
        [split_column, "site_id"], as_index=False).apply(lambda g: pd.Series(
            compute_metrics(g["target_power_kw"], g["prediction_kw"]))).
                     reset_index(drop=True))

    return overall, by_split, by_site_split


def write_backtest_metrics(
    overall: dict[str, float],
    by_split: pd.DataFrame,
    by_site_split: pd.DataFrame,
    out_dir: Path,
    model_name: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "overall": overall,
        "split_mean": {
            "mae": float(by_split["mae"].mean()),
            "rmse": float(by_split["rmse"].mean()),
            "mape": float(by_split["mape"].mean()),
            "nrmse": float(by_split["nrmse"].mean()),
        },
        "split_std": {
            "mae": float(by_split["mae"].std(ddof=0)),
            "rmse": float(by_split["rmse"].std(ddof=0)),
            "mape": float(by_split["mape"].std(ddof=0)),
            "nrmse": float(by_split["nrmse"].std(ddof=0)),
        },
    }

    with (out_dir / f"backtest_metrics_{model_name}.json").open(
            "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    by_split.to_csv(out_dir / f"backtest_metrics_{model_name}_by_split.csv",
                    index=False)
    by_site_split.to_csv(out_dir /
                         f"backtest_metrics_{model_name}_by_site_split.csv",
                         index=False)
