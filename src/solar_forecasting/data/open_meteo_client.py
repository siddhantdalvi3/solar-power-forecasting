from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Any

import pandas as pd
import requests

# Open-Meteo reports radiation as the mean over the hour that ends at the timestamp.
# Power data (OPSD) labels an hour by its start, so these are moved back one hour.
RADIATION_VARS = ["shortwave_radiation", "direct_radiation", "diffuse_radiation"]

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
]


class OpenMeteoClient:

    def __init__(self, timeout_seconds: int = 30) -> None:
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()

    def _request_json(self, base_url: str,
                      params: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for _ in range(3):
            try:
                response = self.session.get(base_url,
                                            params=params,
                                            timeout=self.timeout_seconds)
                response.raise_for_status()
                return response.json()
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if last_error is None:
            raise RuntimeError(
                "Open-Meteo request failed without an exception")
        raise RuntimeError(
            f"Open-Meteo request failed: {last_error}") from last_error

    @staticmethod
    def _hourly_to_frame(payload: dict[str, Any]) -> pd.DataFrame:
        hourly = payload.get("hourly")
        if not hourly:
            raise ValueError("Open-Meteo payload missing hourly data")

        frame = pd.DataFrame(hourly)
        frame = frame.rename(columns={"time": "timestamp_utc"})
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"],
                                                utc=True)
        for column in RADIATION_VARS:
            if column in frame.columns:
                frame[column] = frame[column].shift(-1)
        return frame

    def fetch_hourly_history(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        payload = self._request_json(
            "https://archive-api.open-meteo.com/v1/archive",
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start_date,
                "end_date": end_date,
                "hourly": ",".join(HOURLY_VARS),
                "timezone": "UTC",
            },
        )
        return self._hourly_to_frame(payload)

    def fetch_hourly_forecast(self, lat: float, lon: float,
                              horizon_hours: int) -> pd.DataFrame:
        # One extra day, since the window starts at the current hour, not at midnight.
        forecast_days = max(1, ceil(horizon_hours / 24)) + 1
        payload = self._request_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": lat,
                "longitude": lon,
                "hourly": ",".join(HOURLY_VARS),
                "timezone": "UTC",
                "forecast_days": forecast_days,
            },
        )
        frame = self._hourly_to_frame(payload)

        now_hour = datetime.now(tz=timezone.utc).replace(minute=0,
                                                         second=0,
                                                         microsecond=0)
        max_ts = now_hour + timedelta(hours=horizon_hours)
        future = frame[(frame["timestamp_utc"] >= now_hour)
                       & (frame["timestamp_utc"] < max_ts)].copy()
        return future.head(horizon_hours).reset_index(drop=True)
