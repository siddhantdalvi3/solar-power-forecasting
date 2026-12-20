from __future__ import annotations

import warnings
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from solar_forecasting.data.open_meteo_client import OpenMeteoClient

REQUIRED_SITE_COLUMNS = {"site_id", "lat", "lon", "capacity_kw"}
REQUIRED_LABEL_COLUMNS = {"site_id", "timestamp_utc", "target_power_kw"}
OPSD_HOURLY_URL = "https://data.open-power-system-data.org/time_series/latest/time_series_60min_singleindex.csv"
LABEL_SOURCE_COLUMN = "label_source"
LABEL_SOURCE_USER = "user_labels"
LABEL_SOURCE_BENCHMARK = "benchmark_opsd"
LABEL_SOURCE_BOOTSTRAP = "bootstrap"


def load_sites(sites_file: Path) -> pd.DataFrame:
    sites = pd.read_csv(sites_file)
    missing = REQUIRED_SITE_COLUMNS - set(sites.columns)
    if missing:
        raise ValueError(f"Missing columns in sites file: {sorted(missing)}")
    return sites


def load_labels(labels_file: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_file)
    missing = REQUIRED_LABEL_COLUMNS - set(labels.columns)
    if missing:
        raise ValueError(f"Missing columns in labels file: {sorted(missing)}")
    labels["timestamp_utc"] = pd.to_datetime(labels["timestamp_utc"], utc=True)
    return labels


def _bootstrap_labels(weather: pd.DataFrame) -> pd.Series:
    hour = weather["timestamp_utc"].dt.hour
    radiation = weather["shortwave_radiation"].clip(lower=0) / 1000.0
    cloud_factor = 1.0 - (weather["cloud_cover"].clip(lower=0, upper=100) /
                          100.0)
    temp_factor = 1.0 - ((weather["temperature_2m"] - 25.0).abs() / 60.0).clip(
        lower=0, upper=0.5)

    site_hash = weather["site_id"].astype("category").cat.codes
    periodic_noise = 0.02 * np.sin((hour + site_hash) * np.pi / 12)

    target = weather["capacity_kw"] * radiation * cloud_factor * temp_factor * (
        1.0 + periodic_noise)
    return target.clip(lower=0)


def _opsd_cache_path(raw_dir: Path, country_code: str) -> Path:
    return raw_dir / f"opsd_{country_code.lower()}_solar_hourly.parquet"


def _resolve_opsd_solar_column(columns: pd.Index, country_code: str) -> str:
    prefix = f"{country_code.upper()}_solar_"
    candidates = [
        f"{country_code.upper()}_solar_generation_actual",
        f"{country_code.upper()}_solar_profile",
        f"{country_code.upper()}_solar_generation_forecast",
    ]

    for candidate in candidates:
        if candidate in columns:
            return candidate

    for col in columns:
        if col.startswith(prefix):
            return str(col)

    raise ValueError(
        f"No OPSD solar column found for country '{country_code}'. "
        "Check supported country codes in the OPSD dataset.")


def _fetch_opsd_country_series(country_code: str,
                               raw_dir: Path) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _opsd_cache_path(raw_dir, country_code)
    if cache_path.exists():
        return pd.read_parquet(cache_path)

    header = pd.read_csv(OPSD_HOURLY_URL, nrows=0)
    solar_col = _resolve_opsd_solar_column(header.columns, country_code)

    labels = pd.read_csv(
        OPSD_HOURLY_URL,
        usecols=["utc_timestamp", solar_col],
    )
    labels = labels.rename(columns={
        "utc_timestamp": "timestamp_utc",
        solar_col: "solar_mw"
    })
    labels["timestamp_utc"] = pd.to_datetime(labels["timestamp_utc"], utc=True)
    labels["solar_mw"] = pd.to_numeric(labels["solar_mw"], errors="coerce")
    labels = labels.dropna(
        subset=["solar_mw"]).sort_values("timestamp_utc").reset_index(
            drop=True)

    labels.to_parquet(cache_path, index=False)
    return labels


def _build_opsd_site_labels(
    sites: pd.DataFrame,
    start_date: str,
    end_date: str,
    country_code: str,
    raw_dir: Path,
) -> pd.DataFrame:
    national = _fetch_opsd_country_series(country_code=country_code,
                                          raw_dir=raw_dir)

    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23)
    requested_window = national[(national["timestamp_utc"] >= start_ts) &
                                (national["timestamp_utc"] <= end_ts)].copy()

    if requested_window.empty:
        # OPSD historical coverage may not include the requested calendar year.
        # Build a seasonal profile from real historical measurements and map it to
        # the requested timestamps by month/day/hour.
        target_index = pd.date_range(start=start_ts,
                                     end=end_ts,
                                     freq="h",
                                     tz="UTC")
        target = pd.DataFrame({"timestamp_utc": target_index})
        target["month"] = target["timestamp_utc"].dt.month
        target["day"] = target["timestamp_utc"].dt.day
        target["hour"] = target["timestamp_utc"].dt.hour

        reference = national.copy()
        reference["month"] = reference["timestamp_utc"].dt.month
        reference["day"] = reference["timestamp_utc"].dt.day
        reference["hour"] = reference["timestamp_utc"].dt.hour

        by_month_day_hour = (reference.groupby(
            ["month", "day", "hour"], as_index=False)["solar_mw"].median())
        by_month_hour = reference.groupby(["month", "hour"],
                                          as_index=False)["solar_mw"].median()
        by_hour = reference.groupby(["hour"],
                                    as_index=False)["solar_mw"].median()

        by_month_hour["solar_mw_month_hour"] = by_month_hour["solar_mw"]
        by_month_hour = by_month_hour.drop(columns=["solar_mw"])
        by_hour["solar_mw_hour"] = by_hour["solar_mw"]
        by_hour = by_hour.drop(columns=["solar_mw"])

        mapped = target.merge(by_month_day_hour,
                              on=["month", "day", "hour"],
                              how="left")
        mapped = mapped.merge(by_month_hour, on=["month", "hour"], how="left")
        mapped = mapped.merge(by_hour, on=["hour"], how="left")

        mapped["solar_mw"] = mapped["solar_mw"].fillna(
            mapped["solar_mw_month_hour"])
        mapped["solar_mw"] = mapped["solar_mw"].fillna(mapped["solar_mw_hour"])

        national = mapped[["timestamp_utc", "solar_mw"]].copy()
    else:
        national = requested_window

    if national["solar_mw"].isna().all():
        raise ValueError(
            "OPSD benchmark could not provide solar labels for the requested horizon"
        )

    national["solar_mw"] = national["solar_mw"].interpolate(
        limit_direction="both").clip(lower=0)
    peak_mw = float(national["solar_mw"].max())
    if peak_mw <= 0:
        raise ValueError(
            "OPSD benchmark series has zero peak output for selected period.")

    national["capacity_factor"] = (national["solar_mw"] / peak_mw).clip(
        lower=0, upper=1)

    rows: list[pd.DataFrame] = []
    for site in sites.itertuples(index=False):
        site_capacity_kw = cast(float, site.capacity_kw)
        site_frame = national[["timestamp_utc", "capacity_factor"]].copy()
        site_frame["site_id"] = str(site.site_id)
        site_frame["target_power_kw"] = site_frame[
            "capacity_factor"] * site_capacity_kw
        site_frame[LABEL_SOURCE_COLUMN] = LABEL_SOURCE_BENCHMARK
        rows.append(site_frame[[
            "site_id", "timestamp_utc", "target_power_kw", LABEL_SOURCE_COLUMN
        ]])

    return pd.concat(rows, ignore_index=True)


def _apply_label_priority(
    frame: pd.DataFrame,
    user_labels: pd.DataFrame | None,
    benchmark_labels: pd.DataFrame | None,
) -> pd.DataFrame:
    merged = frame.copy()

    if user_labels is not None:
        merged = merged.merge(
            user_labels.rename(
                columns={"target_power_kw": "target_power_kw_user"}),
            on=["site_id", "timestamp_utc"],
            how="left",
        )
    else:
        merged["target_power_kw_user"] = np.nan

    if benchmark_labels is not None:
        benchmark = benchmark_labels.rename(
            columns={
                "target_power_kw": "target_power_kw_benchmark",
                LABEL_SOURCE_COLUMN: "label_source_benchmark",
            })
        merged = merged.merge(benchmark,
                              on=["site_id", "timestamp_utc"],
                              how="left")
    else:
        merged["target_power_kw_benchmark"] = np.nan
        merged["label_source_benchmark"] = np.nan

    merged["target_power_kw_bootstrap"] = _bootstrap_labels(merged)

    merged["target_power_kw"] = merged["target_power_kw_user"]
    merged["target_power_kw"] = merged["target_power_kw"].fillna(
        merged["target_power_kw_benchmark"])
    merged["target_power_kw"] = merged["target_power_kw"].fillna(
        merged["target_power_kw_bootstrap"])

    source = np.where(
        merged["target_power_kw_user"].notna(),
        LABEL_SOURCE_USER,
        np.where(
            merged["target_power_kw_benchmark"].notna(),
            LABEL_SOURCE_BENCHMARK,
            LABEL_SOURCE_BOOTSTRAP,
        ),
    )
    merged[LABEL_SOURCE_COLUMN] = source

    return merged.drop(
        columns=[
            "target_power_kw_user",
            "target_power_kw_benchmark",
            "target_power_kw_bootstrap",
            "label_source_benchmark",
        ],
        errors="ignore",
    )


def build_training_frame(
    sites: pd.DataFrame,
    client: OpenMeteoClient,
    start_date: str,
    end_date: str,
    labels_file: Path | None = None,
    benchmark_source: str = "opsd",
    benchmark_country: str = "DE",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    for site in sites.itertuples(index=False):
        site_lat = cast(float, site.lat)
        site_lon = cast(float, site.lon)
        site_capacity_kw = cast(float, site.capacity_kw)

        weather = client.fetch_hourly_history(
            lat=site_lat,
            lon=site_lon,
            start_date=start_date,
            end_date=end_date,
        )
        weather["site_id"] = str(site.site_id)
        weather["capacity_kw"] = site_capacity_kw
        rows.append(weather)

    frame = pd.concat(rows, ignore_index=True)

    benchmark_labels: pd.DataFrame | None = None
    if benchmark_source.lower() == "opsd":
        if raw_dir is None:
            raise ValueError(
                "raw_dir is required when benchmark_source='opsd'")
        try:
            benchmark_labels = _build_opsd_site_labels(
                sites=sites,
                start_date=start_date,
                end_date=end_date,
                country_code=benchmark_country,
                raw_dir=raw_dir,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Falling back from OPSD benchmark labels to bootstrap labels: {exc}",
                stacklevel=2,
            )

    user_labels = None
    if labels_file is not None and labels_file.exists():
        user_labels = load_labels(labels_file)

    merged = _apply_label_priority(
        frame=frame,
        user_labels=user_labels,
        benchmark_labels=benchmark_labels,
    )
    return merged
