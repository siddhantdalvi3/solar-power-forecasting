"""Build hourly solar labels for Germany's four grid zones from Open Power System Data.

Source: Open Power System Data, "Time series" package, hourly single-index file.
Each grid operator (50Hertz, Amprion, TenneT, TransnetBW) reports the measured
solar output in its control area.

Solar capacity grew at very different rates per zone between 2015 and 2020 (about
half in 50Hertz, about a tenth in TransnetBW). Each zone's
capacity is estimated from its own past output: the 90th percentile of daily peaks
over the previous 365 days. Every hour is scaled to the estimate at the end of the
data, so the growth in panels doesn't look like a change in the weather. The first
year has no full history and is only used for that estimate.

Usage:
    uv run python scripts/prepare_opsd_zones.py
    uv run python scripts/prepare_opsd_zones.py --opsd-csv time_series_60min_singleindex.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OPSD_HOURLY_URL = ("https://data.open-power-system-data.org/time_series/latest/"
                   "time_series_60min_singleindex.csv")
CAPACITY_WINDOW = "365D"
CAPACITY_QUANTILE = 0.9
ZONES = {
    "DE_50hertz_solar_generation_actual": "50hertz",
    "DE_amprion_solar_generation_actual": "amprion",
    "DE_tennet_solar_generation_actual": "tennet",
    "DE_transnetbw_solar_generation_actual": "transnetbw",
}
# The hourly zone data ends in September 2020; 2015 is only used as capacity history.
DEFAULT_START, DEFAULT_END = "2016-01-01", "2020-09-30"


def capacity_estimate(output_mw: pd.Series) -> pd.Series:
    """Estimate capacity per hour from daily peaks over the previous 365 days.

    Only days before the current one are used, so the estimate is known in advance.
    """
    daily_peak = output_mw.resample("D").max()
    estimate = daily_peak.rolling(CAPACITY_WINDOW, min_periods=300).quantile(CAPACITY_QUANTILE)
    estimate = estimate.shift(1)
    return estimate.reindex(output_mw.index, method="ffill")


def zone_labels(opsd: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Return site_id, timestamp_utc and capacity-scaled output in kW per zone and hour."""
    frame = opsd.copy()
    frame.index = pd.to_datetime(frame.pop("utc_timestamp"), utc=True)
    frame = frame.sort_index()
    window_start = pd.Timestamp(start, tz="UTC")
    window_end = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)

    parts = []
    for column, site_id in ZONES.items():
        output_mw = pd.to_numeric(frame[column], errors="coerce")
        capacity = capacity_estimate(output_mw)
        in_window = (output_mw.index >= window_start) & (output_mw.index < window_end)
        output_mw, capacity = output_mw[in_window], capacity[in_window]
        scaled = output_mw * capacity.iloc[-1] / capacity
        parts.append(pd.DataFrame({
            "site_id": site_id,
            "timestamp_utc": output_mw.index,
            "target_power_kw": (scaled * 1000).clip(lower=0).to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True).dropna(subset=["target_power_kw"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--opsd-csv", default=OPSD_HOURLY_URL,
                        help="Local copy of the OPSD hourly file (else downloads ~130 MB).")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--output", type=Path, default=Path("data/raw/opsd_zone_labels.csv"))
    args = parser.parse_args()

    opsd = pd.read_csv(args.opsd_csv, usecols=["utc_timestamp", *ZONES])
    labels = zone_labels(opsd, args.start, args.end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(args.output, index=False)

    summary = labels.groupby("site_id").agg(
        first=("timestamp_utc", "min"), last=("timestamp_utc", "max"),
        hours=("timestamp_utc", "size"), peak_mw=("target_power_kw", "max"))
    summary["peak_mw"] = (summary["peak_mw"] / 1000).round(0)
    print(f"{len(labels):,} rows -> {args.output}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
