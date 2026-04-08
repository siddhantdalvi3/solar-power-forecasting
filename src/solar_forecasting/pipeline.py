from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd


def history_window(history_days: int) -> tuple[str, str]:
    end = datetime.now(tz=timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=history_days)
    return start.isoformat(), end.isoformat()


def split_train_test(frame: pd.DataFrame,
                     horizon_hours: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = frame.sort_values(["site_id",
                               "timestamp_utc"]).reset_index(drop=True)
    trains: list[pd.DataFrame] = []
    tests: list[pd.DataFrame] = []

    for _, group in frame.groupby("site_id"):
        if len(group) <= horizon_hours:
            raise ValueError(
                "Not enough rows for split. Increase SPF_HISTORY_DAYS or reduce horizon hours."
            )
        trains.append(group.iloc[:-horizon_hours])
        tests.append(group.iloc[-horizon_hours:])

    train = pd.concat(trains, ignore_index=True)
    test = pd.concat(tests, ignore_index=True)
    return train, test


def rolling_origin_splits(
    frame: pd.DataFrame,
    horizon_hours: int,
    n_splits: int = 3,
    step_hours: int | None = None,
    min_train_hours: int | None = None,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1")

    step = step_hours or horizon_hours
    min_train = min_train_hours or max(horizon_hours * 2, 48)

    ordered = frame.sort_values(["site_id",
                                 "timestamp_utc"]).reset_index(drop=True)
    by_site = {
        site_id: grp.reset_index(drop=True)
        for site_id, grp in ordered.groupby("site_id")
    }

    if not by_site:
        raise ValueError("No site rows found for rolling-origin backtesting")

    max_len = min(len(grp) for grp in by_site.values())
    required = min_train + horizon_hours + (n_splits - 1) * step
    if max_len < required:
        raise ValueError(
            "Not enough rows for rolling-origin backtesting. "
            "Increase SPF_HISTORY_DAYS or reduce backtest settings.")

    splits: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for split_idx in range(n_splits):
        offset = (n_splits - 1 - split_idx) * step
        test_start = max_len - horizon_hours - offset
        test_end = test_start + horizon_hours

        train_rows: list[pd.DataFrame] = []
        test_rows: list[pd.DataFrame] = []
        for grp in by_site.values():
            train_rows.append(grp.iloc[:test_start])
            test_rows.append(grp.iloc[test_start:test_end])

        train = pd.concat(train_rows, ignore_index=True)
        test = pd.concat(test_rows, ignore_index=True)
        splits.append((train, test))

    return splits
