"""Draw actual vs predicted solar output for one zone in a summer and a winter week.

Run after `train` and `evaluate`; it predicts the saved holdout year again.

Usage:
    uv run python scripts/plot_holdout_weeks.py --model sklearn --site tennet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from solar_forecasting.cli import _load_model
from solar_forecasting.config import get_settings

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ACTUAL, PREDICTED = "#9c9c9c", "#257de0"
ZONE_NAMES = {"50hertz": "50Hertz", "amprion": "Amprion", "tennet": "TenneT",
              "transnetbw": "TransnetBW"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="sklearn")
    parser.add_argument("--site", default="tennet")
    parser.add_argument("--summer", default="2020-06-22", help="First day of the summer week.")
    parser.add_argument("--winter", default="2020-01-13", help="First day of the winter week.")
    parser.add_argument("--output", type=Path, default=Path("docs/holdout_weeks.png"))
    args = parser.parse_args()

    holdout = pd.read_parquet(get_settings().processed_dir / "holdout_data.parquet")
    holdout = holdout[holdout["site_id"] == args.site]
    pred = _load_model(args.model).predict(holdout)
    frame = holdout[["timestamp_utc", "target_power_kw"]].merge(
        pred[["timestamp_utc", "prediction_kw"]], on="timestamp_utc")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=200, sharey=True)
    for ax, (label, start) in zip(axes, [("Summer", args.summer), ("Winter", args.winter)],
                                  strict=True):
        begin = pd.Timestamp(start, tz="UTC")
        week = frame[(frame["timestamp_utc"] >= begin)
                     & (frame["timestamp_utc"] < begin + pd.Timedelta(days=7))]
        ax.plot(week["timestamp_utc"], week["target_power_kw"] / 1e6, color=ACTUAL,
                linewidth=2, label="Actual")
        ax.plot(week["timestamp_utc"], week["prediction_kw"] / 1e6, color=PREDICTED,
                linewidth=1.5, label="Predicted")
        ax.set_title(f"{label} week from {begin:%d %b %Y}", loc="left", color=INK, fontsize=9)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
        ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel("GW", color=MUTED, fontsize=8)
    axes[0].set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=8,
               labelcolor=INK)
    fig.suptitle(f"Hourly solar output in the {ZONE_NAMES.get(args.site, args.site)} zone, "
                 "actual vs predicted from weather", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor="white")


if __name__ == "__main__":
    main()
