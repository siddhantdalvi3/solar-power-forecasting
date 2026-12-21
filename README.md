# Solar Power Forecasting

Predict hourly solar output for Germany's four electricity grid zones from the weather, and compare a random forest, Prophet and a Prophet + random forest hybrid against two simple baselines.

![Hourly solar output in the TenneT zone, actual vs predicted from weather](docs/holdout_weeks.png)

## Data

- **Solar output:** measured hourly output for each grid zone (50Hertz, Amprion, TenneT, TransnetBW) from [Open Power System Data](https://data.open-power-system-data.org/time_series/), January 2016 to September 2020. `scripts/prepare_opsd_zones.py` builds the labels.
- **Weather:** hourly temperature, humidity, cloud cover and radiation from the [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api), averaged over three cities in each zone (`config/sites.csv`).

Two adjustments make the labels and weather comparable:

- **Capacity growth.** Panels were added at very different rates: 50Hertz's peak output grew by about half from 2015 to 2020, TransnetBW's by about a tenth. Each zone's capacity is estimated from the 90th percentile of its daily peaks over the previous 365 days, and every hour is scaled to the latest estimate, so all values are at roughly 2020 capacity. 2015 is only used to start that estimate.
- **Hour alignment.** Open-Meteo labels radiation by the end of each hour and OPSD labels output by its start, so radiation is moved back one hour. After that, output and radiation correlate at 0.98 in every zone.

## Results

Models are trained on everything before October 2019 and tested on the next 12 months (October 2019 to September 2020). A second backtest trains on data before October 2018 and tests on the following year.

| Model | RMSE (MW) | MAE (MW) | RMSE, backtest year (MW) |
| --- | ---: | ---: | ---: |
| **Random forest on weather** | **354** | **161** | **382** |
| Persistence (same hour yesterday) | 790 | 350 | 824 |
| Climatology (average for zone, month and hour) | 824 | 395 | 857 |
| Prophet + random forest hybrid | 715 | 440 | 858 |
| Prophet | 1,055 | 644 | 1,098 |

Per zone, the random forest's RMSE is 3.7–3.9% of the zone's peak output, against 7.7–10.6% for persistence:

| Zone | Peak (MW) | Random forest RMSE | Persistence RMSE |
| --- | ---: | ---: | ---: |
| 50Hertz | 9,577 | **377** | 917 |
| Amprion | 7,949 | **307** | 642 |
| TenneT | 12,867 | **480** | 997 |
| TransnetBW | 4,678 | **185** | 497 |

- **The random forest more than halves the baselines' error.** It sees the radiation and cloud cover for each hour, so it follows cloudy days that persistence and climatology miss.
- **Prophet does poorly here.** It only models time (daily, weekly and yearly cycles) and can't see the weather, so every day gets the same smooth curve. The hybrid adds a random forest on Prophet's errors, which helps, but it still loses to the random forest on its own.
- **The weather is observed, not forecast.** The test uses the weather that actually happened, as if the weather forecast were perfect. Real day-ahead forecasts would be less accurate.
- **Three cities per zone are a rough summary.** The zones are large (TenneT runs from the North Sea to the Alps), and more weather points would likely help.

## Tech stack

- Python 3.11+
- uv for dependency management
- scikit-learn, Prophet, pandas, numpy

## Quick start

1. Sync dependencies

   uv sync --extra dev

2. Build the zone labels (downloads about 130 MB from OPSD)

   uv run python scripts/prepare_opsd_zones.py

3. Fetch the matching weather and build the training data

   uv run solar-forecast fetch-data --start-date 2016-01-01 --end-date 2020-09-30 --labels-file data/raw/opsd_zone_labels.csv --benchmark-source none --drop-unlabelled

4. Train a model, holding out the last 12 months (models: `sklearn`, `prophet`, `hybrid`, `climatology`, `persistence`)

   uv run solar-forecast train --model sklearn --horizon-hours 8760

5. Evaluate it on those 12 months, with one more backtest year

   uv run solar-forecast evaluate --model sklearn --horizon-hours 8760 --backtest-splits 2 --backtest-step-hours 8760

6. Compare all evaluated models

   uv run solar-forecast summarize --sort-by holdout_rmse

7. Draw the chart above

   uv run python scripts/plot_holdout_weeks.py --model sklearn --site tennet

8. Forecast the next 24 hours from the current weather forecast

   uv run solar-forecast forecast --model auto --horizon-hours 24

## Input files

- `config/sites.csv` lists site_id, place, lat, lon and capacity_kw. A site can have several rows, one per weather point, and its weather is the average over them. capacity_kw is only used for the fallback labels below.
- `--labels-file` takes a CSV with site_id, timestamp_utc and target_power_kw.

Without a labels file, `fetch-data` scales Germany's national solar output from OPSD to each site's capacity (`--benchmark-source opsd`), which only works for 2015 to September 2020. Hours without a label get weather-based stand-in values unless `--drop-unlabelled` is set. The column `label_source` records which applies to each row: `user_labels`, `benchmark_opsd` or `bootstrap`.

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
- Use --model auto to pick the model with the lowest RMSE in the latest metrics files.
- Use summarize to build one comparison table across all models.
