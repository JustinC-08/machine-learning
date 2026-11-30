"""Test-set diagnostics. Realized weather appears only after forecasts are fixed."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import ROOT
from .features import SURGE


def summarize(result):
    folder = ROOT / "reports"
    masks = {
        "all hours": np.ones(len(result), dtype=bool),
        "working day": result.workingday == 1, "weekend or holiday": result.workingday == 0,
        "clear weather": result.weather_code == 1, "mist or cloud": result.weather_code == 2,
        "rain or snow (codes 3-4)": result.weather_code >= 3,
        "actual surge": result.actual >= SURGE, "actual below surge": result.actual < SURGE,
    }
    rows = []
    for label, mask in masks.items():
        group = result.loc[mask]
        error = group.expected_rentals - group.actual
        positive = group.actual >= SURGE
        tp = (group.alert & positive).sum()
        rows.append(dict(slice=label, hours=len(group), surges=int(positive.sum()),
                         mae=error.abs().mean(), bias=error.mean(),
                         baseline_mae=(group.last_week - group.actual).abs().mean(),
                         false_alarms=int((group.alert & ~positive).sum()),
                         missed=int((~group.alert & positive).sum()),
                         precision=tp / group.alert.sum() if group.alert.any() else np.nan,
                         recall=tp / positive.sum() if positive.any() else np.nan))
    pd.DataFrame(rows).to_csv(folder / "error_slices.csv", index=False)

    first_week = pd.date_range(result.index[0], periods=168, freq="h")
    week = result.reindex(first_week)
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.plot(week.index, week.last_week, color="#9a6b30", linestyle="--", alpha=.8, label="Same hour last week")
    ax.plot(week.index, week.actual, color="#203349", linewidth=2, label="Observed")
    ax.plot(week.index, week.expected_rentals, color="#008374", linewidth=1.7, label="24-hour forecast")
    ax.set(title="One week of hourly rental forecasts", ylabel="Rentals per hour", xlabel="October 2012 · local time")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=3, frameon=False)
    ax.grid(axis="y", alpha=.15)
    fig.savefig(folder / "first_test_week.png", dpi=150)
    plt.close(fig)
