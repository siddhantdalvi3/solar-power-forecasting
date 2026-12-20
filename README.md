# Solar Power Forecasting

This project predicts hourly solar output for multiple sites using:

- Prophet for baseline time-series forecasting
- scikit-learn for feature-based regression
- Open-Meteo API for weather inputs

## Data and limitations

Weather inputs are real: hourly history from the Open-Meteo archive for each site in `config/sites.csv`.

The power labels are not measured at those sites. They come from Germany's national solar output in [Open Power System Data](https://data.open-power-system-data.org/time_series/) (2015 to September 2020), scaled to each site's capacity. For later dates the pipeline reuses the value from the same month, day and hour in earlier years, so labels and weather do not come from the same day. The same German profile is also used for the Madrid and Phoenix sites.

So the metrics this pipeline writes show that training, evaluation and backtesting work end to end. They are not a measure of real forecast accuracy. For that, pass measured output for your own sites with `--labels-csv`.

## Tech stack

- Python 3.11+
- uv for dependency management
- Prophet, scikit-learn, pandas, numpy

## Quick start

1. Sync dependencies

   uv sync --extra dev

2. Build training data from Open-Meteo history and OPSD benchmark labels

   uv run solar-forecast fetch-data --history-days 60 --benchmark-source opsd --benchmark-country DE

3. Train a model

   uv run solar-forecast train --model hybrid --horizon-hours 24

4. Forecast next 24 hours

   uv run solar-forecast forecast --model hybrid --horizon-hours 24

5. Evaluate model on holdout

   uv run solar-forecast evaluate --model hybrid --horizon-hours 24

6. Auto-select best model from latest holdout metrics for forecasting

   uv run solar-forecast forecast --model auto --horizon-hours 24

7. Evaluate auto-selected best model with rolling-origin backtesting

   uv run solar-forecast evaluate --model auto --horizon-hours 24 --backtest-splits 3

8. Build consolidated experiment summary across models

   uv run solar-forecast summarize --sort-by holdout_rmse

## Input files

- config/sites.csv defines site_id, lat, lon, capacity_kw
- Optional labels CSV can be passed to fetch-data with columns:
  site_id, timestamp_utc, target_power_kw

By default, fetch-data uses the Open Power System Data public benchmark time series as real historical label profiles and scales by each site's configured capacity.

If the benchmark cannot be retrieved or a timestamp is missing, the pipeline falls back to deterministic weather-based bootstrapped labels for those rows.

The training dataset includes a label provenance column named label_source with values:

- user_labels
- benchmark_opsd
- bootstrap

## Outputs

- data/processed/training_data.parquet
- data/processed/forecast\_<model>.csv
- data/processed/metrics\_<model>.json
- data/processed/metrics\_<model>\_by_site.csv
- data/processed/backtest_metrics\_<model>.json
- data/processed/backtest_metrics\_<model>\_by_split.csv
- data/processed/backtest_metrics\_<model>\_by_site_split.csv
- data/processed/model_card\_<model>.md
- data/processed/report_fetch_data.json
- data/processed/report_train\_<model>.json
- data/processed/report_forecast\_<model>.json
- data/processed/report_evaluate\_<model>.json
- data/processed/experiment_summary.csv
- data/processed/experiment_summary.md
- data/processed/experiment_summary.json
- data/processed/run_metadata.jsonl
- data/artifacts/<model>\_model.joblib

## Reproducibility and reporting

- Every CLI command appends structured run details to data/processed/run_metadata.jsonl.
- Each stage writes a deterministic report JSON under data/processed for auditability.
- Evaluate writes a model card markdown summary with holdout and backtest metrics.
- Use --model auto to select the best model by lowest RMSE from latest metrics files.
- Use summarize to build one comparison table across all models.
