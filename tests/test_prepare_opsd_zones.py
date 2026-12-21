from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_opsd_zones import ZONES, capacity_estimate, zone_labels  # noqa: E402


def test_capacity_estimate_only_uses_previous_days() -> None:
    index = pd.date_range("2018-01-01", "2019-12-31 23:00", freq="h", tz="UTC")
    output = pd.Series(1.0, index=index)
    output[output.index >= "2019-06-01"] = 2.0
    estimate = capacity_estimate(output)
    # The jump on 1 June is not visible on that day yet.
    assert estimate.loc["2019-06-01 12:00"] == 1.0


def test_zone_labels_scale_growth_to_latest_capacity() -> None:
    index = pd.date_range("2017-01-01", "2019-12-31 23:00", freq="h", tz="UTC")
    hour_profile = np.clip(np.sin((index.hour - 6) / 12 * np.pi), 0, None)
    growth = np.where(index < pd.Timestamp("2019-01-01", tz="UTC"), 1.0, 2.0)
    opsd = pd.DataFrame({"utc_timestamp": index.astype(str)})
    for column in ZONES:
        opsd[column] = hour_profile * growth * 1000

    labels = zone_labels(opsd, "2018-06-01", "2019-12-31")
    zone = labels[labels["site_id"] == "50hertz"].set_index("timestamp_utc")["target_power_kw"]
    noon_2018 = zone[zone.index == pd.Timestamp("2018-07-01 12:00", tz="UTC")].iloc[0]
    noon_2019 = zone[zone.index == pd.Timestamp("2019-12-01 12:00", tz="UTC")].iloc[0]
    # After a year at double output, both noons are expressed at the new capacity.
    assert abs(noon_2018 - noon_2019) / noon_2019 < 0.01
