"""Shared clock-time feature construction for training and inference."""
import numpy as np
import pandas as pd

HORIZON = pd.Timedelta(hours=24)
SURGE = 400
CALENDAR = ["hour", "weekday", "month", "holiday", "workingday"]
LAGS = ["lag_48h", "lag_168h", "lag_336h", "last_day_mean", "same_hour_mean"]
FEATURES = CALENDAR + LAGS


def checked_index(index):
    dates = pd.DatetimeIndex(pd.to_datetime(index, errors="raise"))
    if dates.tz is not None or dates.hasnans or not (dates == dates.floor("h")).all():
        raise ValueError("Use local date-times on the hour, without timezone offsets.")
    if dates.empty or dates.has_duplicates:
        raise ValueError("Supply a nonempty table with one row per local hour.")
    return dates


def make_features(history, targets):
    """history is a timestamp-indexed count Series, targets an indexed holiday Series."""
    history = history.copy()
    history.index = checked_index(history.index)
    dates = checked_index(targets.index)
    counts = pd.to_numeric(history, errors="raise").astype(float)
    if not (np.isfinite(counts) & (counts >= 0) & (counts % 1 == 0)).all():
        raise ValueError("Observed counts must be finite nonnegative integers. Omit missing hours.")
    if not targets.isin([0, 1]).all():
        raise ValueError("holiday must be 0 or 1.")
    # Look up exact clock hours. Row shifts would silently shorten lags over archive gaps.
    def lag(hours):
        return counts.reindex(dates - pd.Timedelta(hours=hours)).to_numpy()

    frame = pd.DataFrame(index=dates)
    frame["hour"] = dates.hour
    frame["weekday"] = dates.dayofweek
    frame["month"] = dates.month
    frame["holiday"] = targets.to_numpy(dtype=int)
    frame["workingday"] = ((dates.dayofweek < 5) & (frame["holiday"] == 0)).astype(int)
    for hours in (48, 168, 336):
        frame[f"lag_{hours}h"] = lag(hours)
    # At t-24h the bucket beginning at t-24h is still open. Latest usable bucket is t-25h.
    frame["last_day_mean"] = pd.DataFrame({h: lag(h) for h in range(25, 49)}).mean(axis=1).to_numpy()
    frame["same_hour_mean"] = pd.DataFrame({d: lag(24 * d) for d in range(2, 9)}).mean(axis=1).to_numpy()
    return frame
