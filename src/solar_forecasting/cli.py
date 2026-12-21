from __future__ import annotations

import argparse
import json
import math
import numbers
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from solar_forecasting.config import get_settings
from solar_forecasting.data.open_meteo_client import OpenMeteoClient
from solar_forecasting.data.public_dataset import build_training_frame, load_sites, site_weather
from solar_forecasting.evaluation.metrics import (
    summarize_backtest_metrics,
    summarize_metrics,
    write_backtest_metrics,
    write_metrics,
)
from solar_forecasting.models.baselines import ClimatologyModel, PersistenceModel
from solar_forecasting.models.hybrid_model import HybridModel
from solar_forecasting.models.prophet_model import ProphetModel
from solar_forecasting.models.sklearn_model import SklearnModel
from solar_forecasting.pipeline import history_window, rolling_origin_splits, split_train_test

AVAILABLE_MODELS = ("prophet", "sklearn", "hybrid", "climatology", "persistence")


def _artifact_path(model_name: str) -> Path:
    settings = get_settings()
    return settings.artifacts_dir / f"{model_name}_model.joblib"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = _json_safe(payload)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(safe_payload, fp, indent=2, allow_nan=False)


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        return numeric
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def _append_run_metadata(command: str, args: argparse.Namespace,
                         details: dict[str, Any]) -> Path:
    settings = get_settings()
    settings.ensure_dirs()
    path = settings.processed_dir / "run_metadata.jsonl"
    payload = {
        "run_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "command": command,
        "args": _json_safe(vars(args)),
        "details": _json_safe(details),
    }
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload) + "\n")
    return path


def _select_best_model_from_metrics() -> str:
    settings = get_settings()
    candidates: list[tuple[str, float]] = []
    for model_name in AVAILABLE_MODELS:
        metric_path = settings.processed_dir / f"metrics_{model_name}.json"
        if not metric_path.exists():
            continue
        with metric_path.open("r", encoding="utf-8") as fp:
            metric_payload = json.load(fp)
        rmse = metric_payload.get("rmse")
        if isinstance(rmse, (int, float)):
            candidates.append((model_name, float(rmse)))

    if not candidates:
        raise FileNotFoundError(
            "No metrics found for model auto-selection. Run evaluate for at least one model first."
        )

    return min(candidates, key=lambda item: item[1])[0]


def _resolve_model_arg(model_arg: str) -> tuple[str, bool]:
    if model_arg == "auto":
        return _select_best_model_from_metrics(), True
    return model_arg, False


def _write_model_card(
    model_name: str,
    overall_metrics: dict[str, float],
    by_site_metrics: pd.DataFrame,
    backtest_overall: dict[str, float],
    auto_selected: bool,
) -> Path:
    settings = get_settings()
    card_path = settings.processed_dir / f"model_card_{model_name}.md"

    lines = [
        f"# Model Card: {model_name}",
        "",
        f"Generated at (UTC): {datetime.now(tz=timezone.utc).isoformat()}",
        f"Auto-selected for run: {'yes' if auto_selected else 'no'}",
        "",
        "## Holdout Metrics",
        "",
        f"- MAE: {overall_metrics['mae']:.6f}",
        f"- RMSE: {overall_metrics['rmse']:.6f}",
        f"- MAPE: {overall_metrics['mape']:.6f}",
        f"- nRMSE: {overall_metrics['nrmse']:.6f}",
        "",
        "## Rolling-Origin Backtest Metrics",
        "",
        f"- MAE: {backtest_overall['mae']:.6f}",
        f"- RMSE: {backtest_overall['rmse']:.6f}",
        f"- MAPE: {backtest_overall['mape']:.6f}",
        f"- nRMSE: {backtest_overall['nrmse']:.6f}",
        "",
        "## Per-Site Holdout Metrics",
        "",
        by_site_metrics.to_string(index=False),
        "",
    ]

    card_path.write_text("\n".join(lines), encoding="utf-8")
    return card_path


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def cmd_summarize(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()

    rows: list[dict[str, Any]] = []
    for model_name in AVAILABLE_MODELS:
        holdout = _load_json_if_exists(settings.processed_dir /
                                       f"metrics_{model_name}.json")
        if holdout is None:
            continue

        backtest = _load_json_if_exists(settings.processed_dir /
                                        f"backtest_metrics_{model_name}.json")
        backtest_overall = backtest.get("overall", {}) if backtest else {}
        split_mean = backtest.get("split_mean", {}) if backtest else {}
        split_std = backtest.get("split_std", {}) if backtest else {}

        rows.append({
            "model": model_name,
            "holdout_mae": holdout.get("mae"),
            "holdout_rmse": holdout.get("rmse"),
            "holdout_mape": holdout.get("mape"),
            "holdout_nrmse": holdout.get("nrmse"),
            "backtest_overall_mae": backtest_overall.get("mae"),
            "backtest_overall_rmse": backtest_overall.get("rmse"),
            "backtest_overall_mape": backtest_overall.get("mape"),
            "backtest_overall_nrmse": backtest_overall.get("nrmse"),
            "backtest_split_mean_rmse": split_mean.get("rmse"),
            "backtest_split_std_rmse": split_std.get("rmse"),
            "has_backtest": backtest is not None,
        })

    if not rows:
        raise FileNotFoundError(
            "No metrics files found to summarize. Run evaluate for one or more models first."
        )

    summary = pd.DataFrame(rows)
    if args.sort_by not in summary.columns:
        raise ValueError(f"Unsupported sort field: {args.sort_by}")

    summary = summary.sort_values(args.sort_by,
                                  na_position="last").reset_index(drop=True)
    summary.insert(0, "rank", summary.index + 1)

    best_holdout_model = (summary.dropna(
        subset=["holdout_rmse"]).iloc[0]["model"]
                          if summary["holdout_rmse"].notna().any() else None)
    best_backtest_model = (
        summary.dropna(subset=["backtest_overall_rmse"]).iloc[0]["model"]
        if summary["backtest_overall_rmse"].notna().any() else None)

    csv_path = settings.processed_dir / "experiment_summary.csv"
    md_path = settings.processed_dir / "experiment_summary.md"
    json_path = settings.processed_dir / "experiment_summary.json"

    summary.to_csv(csv_path, index=False)
    md_lines = [
        "# Experiment Summary",
        "",
        f"Generated at (UTC): {datetime.now(tz=timezone.utc).isoformat()}",
        f"Sorted by: {args.sort_by}",
        f"Best holdout RMSE model: {best_holdout_model}",
        f"Best backtest RMSE model: {best_backtest_model}",
        "",
        summary.to_string(index=False),
        "",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    summary_json_rows = (summary.astype(object).where(
        pd.notna(summary), None).to_dict(orient="records"))

    summary_payload = {
        "generated_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "sorted_by": args.sort_by,
        "best_holdout_model": best_holdout_model,
        "best_backtest_model": best_backtest_model,
        "rows": summary_json_rows,
    }
    _write_json(json_path, summary_payload)
    metadata_path = _append_run_metadata("summarize", args, summary_payload)

    print(f"Wrote experiment summary: {csv_path}")
    print(f"Wrote experiment summary markdown: {md_path}")
    print(f"Wrote experiment summary json: {json_path}")
    print(f"Updated run metadata: {metadata_path}")


def _build_model(model_name: str):
    if model_name == "prophet":
        return ProphetModel()
    if model_name == "sklearn":
        return SklearnModel()
    if model_name == "hybrid":
        return HybridModel()
    if model_name == "climatology":
        return ClimatologyModel()
    if model_name == "persistence":
        return PersistenceModel()
    raise ValueError(f"Unsupported model type: {model_name}")


def _load_model(model_name: str):
    path = _artifact_path(model_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. Run train first for model '{model_name}'."
        )

    if model_name == "prophet":
        return ProphetModel.load(path)
    if model_name == "sklearn":
        return SklearnModel.load(path)
    if model_name == "hybrid":
        return HybridModel.load(path)
    if model_name == "climatology":
        return ClimatologyModel.load(path)
    if model_name == "persistence":
        return PersistenceModel.load(path)
    raise ValueError(f"Unsupported model type: {model_name}")


def cmd_fetch_data(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()

    if args.start_date and args.end_date:
        start_date, end_date = args.start_date, args.end_date
    elif args.start_date or args.end_date:
        raise ValueError("Pass both --start-date and --end-date, or neither.")
    else:
        start_date, end_date = history_window(args.history_days
                                              or settings.history_days)
    sites = load_sites(settings.resolved_sites_file)

    labels_file = Path(args.labels_file) if args.labels_file else None
    client = OpenMeteoClient()
    frame = build_training_frame(
        sites=sites,
        client=client,
        start_date=start_date,
        end_date=end_date,
        labels_file=labels_file,
        benchmark_source=args.benchmark_source,
        benchmark_country=args.benchmark_country,
        raw_dir=settings.raw_dir,
        drop_unlabelled=args.drop_unlabelled,
    )

    out_path = settings.processed_dir / "training_data.parquet"
    frame.to_parquet(out_path, index=False)
    report_payload = {
        "start_date":
        start_date,
        "end_date":
        end_date,
        "row_count":
        int(len(frame)),
        "site_count":
        int(frame["site_id"].nunique()),
        "label_source_counts":
        frame["label_source"].value_counts(dropna=False).to_dict(),
        "output":
        str(out_path),
    }
    report_path = settings.processed_dir / "report_fetch_data.json"
    _write_json(report_path, report_payload)
    metadata_path = _append_run_metadata("fetch-data", args, report_payload)

    print(f"Wrote training frame: {out_path} (rows={len(frame)})")
    print(f"Wrote fetch report: {report_path}")
    print(f"Updated run metadata: {metadata_path}")


def cmd_train(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()

    source_path = settings.processed_dir / "training_data.parquet"
    if not source_path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {source_path}. Run fetch-data first.")

    frame = pd.read_parquet(source_path)
    train, test = split_train_test(
        frame, args.horizon_hours or settings.default_horizon_hours)

    model = _build_model(args.model)
    model.fit(train)

    model_path = _artifact_path(args.model)
    model.save(model_path)

    holdout_path = settings.processed_dir / "holdout_data.parquet"
    test.to_parquet(holdout_path, index=False)

    report_payload = {
        "model": args.model,
        "horizon_hours": args.horizon_hours or settings.default_horizon_hours,
        "train_rows": int(len(train)),
        "holdout_rows": int(len(test)),
        "artifact": str(model_path),
        "holdout_output": str(holdout_path),
        "train_time_min_utc": str(train["timestamp_utc"].min()),
        "train_time_max_utc": str(train["timestamp_utc"].max()),
    }
    report_path = settings.processed_dir / f"report_train_{args.model}.json"
    _write_json(report_path, report_payload)
    metadata_path = _append_run_metadata("train", args, report_payload)

    print(f"Wrote model artifact: {model_path}")
    print(f"Wrote holdout frame: {holdout_path} (rows={len(test)})")
    print(f"Wrote train report: {report_path}")
    print(f"Updated run metadata: {metadata_path}")


def cmd_forecast(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()

    sites = load_sites(settings.resolved_sites_file)
    client = OpenMeteoClient()

    horizon_hours = args.horizon_hours or settings.default_horizon_hours
    future_frame = site_weather(
        sites,
        lambda lat, lon: client.fetch_hourly_forecast(
            lat=lat, lon=lon, horizon_hours=horizon_hours),
    )
    resolved_model, auto_selected = _resolve_model_arg(args.model)
    model = _load_model(resolved_model)
    predictions = model.predict(future_frame)

    out_path = settings.processed_dir / f"forecast_{resolved_model}.csv"
    predictions.to_csv(out_path, index=False)

    report_payload = {
        "requested_model": args.model,
        "resolved_model": resolved_model,
        "auto_selected": auto_selected,
        "horizon_hours": args.horizon_hours or settings.default_horizon_hours,
        "row_count": int(len(predictions)),
        "output": str(out_path),
    }
    report_path = settings.processed_dir / f"report_forecast_{resolved_model}.json"
    _write_json(report_path, report_payload)
    metadata_path = _append_run_metadata("forecast", args, report_payload)

    print(f"Wrote forecast: {out_path} (rows={len(predictions)})")
    if auto_selected:
        print(f"Auto-selected model from latest metrics: {resolved_model}")
    print(f"Wrote forecast report: {report_path}")
    print(f"Updated run metadata: {metadata_path}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()

    source_path = settings.processed_dir / "training_data.parquet"
    if not source_path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {source_path}. Run fetch-data first.")

    frame = pd.read_parquet(source_path)
    horizon_hours = args.horizon_hours or settings.default_horizon_hours
    _, test = split_train_test(frame, horizon_hours)

    resolved_model, auto_selected = _resolve_model_arg(args.model)
    model = _load_model(resolved_model)
    pred = model.predict(test)

    eval_frame = test[["site_id", "timestamp_utc", "target_power_kw"]].merge(
        pred,
        on=["site_id", "timestamp_utc"],
        how="inner",
    )

    overall, by_site = summarize_metrics(eval_frame)
    write_metrics(overall, by_site, settings.processed_dir, resolved_model)

    backtest_rows: list[pd.DataFrame] = []
    backtest_splits = rolling_origin_splits(
        frame,
        horizon_hours=horizon_hours,
        n_splits=args.backtest_splits,
        step_hours=args.backtest_step_hours,
    )

    for split_idx, (train_split, test_split) in enumerate(backtest_splits,
                                                          start=1):
        split_model = _build_model(resolved_model)
        split_model.fit(train_split)
        split_pred = split_model.predict(test_split)
        split_eval = test_split[[
            "site_id", "timestamp_utc", "target_power_kw"
        ]].merge(
            split_pred,
            on=["site_id", "timestamp_utc"],
            how="inner",
        )
        split_eval["split_index"] = split_idx
        backtest_rows.append(split_eval)

    backtest_frame = pd.concat(backtest_rows, ignore_index=True)
    backtest_overall, backtest_by_split, backtest_by_site_split = summarize_backtest_metrics(
        backtest_frame)
    write_backtest_metrics(
        overall=backtest_overall,
        by_split=backtest_by_split,
        by_site_split=backtest_by_site_split,
        out_dir=settings.processed_dir,
        model_name=resolved_model,
    )

    card_path = _write_model_card(
        model_name=resolved_model,
        overall_metrics=overall,
        by_site_metrics=by_site,
        backtest_overall=backtest_overall,
        auto_selected=auto_selected,
    )

    report_payload = {
        "requested_model": args.model,
        "resolved_model": resolved_model,
        "auto_selected": auto_selected,
        "horizon_hours": horizon_hours,
        "holdout_metrics": overall,
        "backtest_metrics": backtest_overall,
        "backtest_splits": args.backtest_splits,
        "backtest_step_hours": args.backtest_step_hours or horizon_hours,
        "model_card": str(card_path),
    }
    report_path = settings.processed_dir / f"report_evaluate_{resolved_model}.json"
    _write_json(report_path, report_payload)
    metadata_path = _append_run_metadata("evaluate", args, report_payload)

    print("Overall metrics")
    print(json.dumps(overall, indent=2))
    print("Backtest metrics")
    print(json.dumps(backtest_overall, indent=2))
    if auto_selected:
        print(f"Auto-selected model from latest metrics: {resolved_model}")
    print(f"Wrote evaluation report: {report_path}")
    print(f"Wrote model card: {card_path}")
    print(f"Updated run metadata: {metadata_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solar power forecasting")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser(
        "fetch-data", help="Fetch weather and build training frame")
    fetch_parser.add_argument("--history-days", type=int, default=None)
    fetch_parser.add_argument("--start-date", type=str, default=None,
                              help="First day (YYYY-MM-DD); use with --end-date.")
    fetch_parser.add_argument("--end-date", type=str, default=None,
                              help="Last day (YYYY-MM-DD); use with --start-date.")
    fetch_parser.add_argument("--drop-unlabelled", action="store_true",
                              help="Drop hours without a real label.")
    fetch_parser.add_argument("--labels-file", type=str, default=None)
    fetch_parser.add_argument("--benchmark-source",
                              choices=["opsd", "none"],
                              default="opsd")
    fetch_parser.add_argument("--benchmark-country", type=str, default="DE")
    fetch_parser.set_defaults(func=cmd_fetch_data)

    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument("--model",
                              choices=list(AVAILABLE_MODELS),
                              required=True)
    train_parser.add_argument("--horizon-hours", type=int, default=None)
    train_parser.set_defaults(func=cmd_train)

    forecast_parser = subparsers.add_parser(
        "forecast", help="Generate next horizon predictions")
    forecast_parser.add_argument("--model",
                                 choices=[*AVAILABLE_MODELS, "auto"],
                                 required=True)
    forecast_parser.add_argument("--horizon-hours", type=int, default=None)
    forecast_parser.set_defaults(func=cmd_forecast)

    eval_parser = subparsers.add_parser("evaluate",
                                        help="Evaluate a trained model")
    eval_parser.add_argument("--model",
                             choices=[*AVAILABLE_MODELS, "auto"],
                             required=True)
    eval_parser.add_argument("--horizon-hours", type=int, default=None)
    eval_parser.add_argument("--backtest-splits", type=int, default=3)
    eval_parser.add_argument("--backtest-step-hours", type=int, default=None)
    eval_parser.set_defaults(func=cmd_evaluate)

    summarize_parser = subparsers.add_parser(
        "summarize",
        help="Build consolidated holdout/backtest model comparison report")
    summarize_parser.add_argument(
        "--sort-by",
        choices=[
            "holdout_rmse",
            "holdout_mae",
            "backtest_overall_rmse",
            "backtest_overall_mae",
        ],
        default="holdout_rmse",
    )
    summarize_parser.set_defaults(func=cmd_summarize)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
