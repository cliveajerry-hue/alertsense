"""Summarise and plot the 10 NAB CPU series with their anomaly windows shaded.

Run from the project root:  python src/explore.py
Writes results/data_summary.csv and results/plots/cpu_series.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from nab import cpu_series_names, load_series, load_windows, short_name

RESULTS = Path("results")
LINE, WINDOW = "#257de0", "#f47230"  # blue for CPU, orange for labelled anomaly windows
TEXT, MUTED = "#191919", "#666666"


def summarise() -> pd.DataFrame:
    rows = []
    for name in cpu_series_names():
        df = load_series(name)
        rows.append({
            "series": short_name(name),
            "points": len(df),
            "start": df["timestamp"].min(),
            "end": df["timestamp"].max(),
            "cpu_min": round(df["value"].min(), 2),
            "cpu_mean": round(df["value"].mean(), 2),
            "cpu_max": round(df["value"].max(), 2),
            "anomaly_windows": len(load_windows(name)),
            "pct_points_in_window": round(100 * df["in_window"].mean(), 1),
        })
    return pd.DataFrame(rows)


def plot_all(path: Path) -> None:
    names = cpu_series_names()
    fig, axes = plt.subplots(5, 2, figsize=(14, 14), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        df = load_series(name)
        for start, end in load_windows(name):
            ax.axvspan(start, end, color=WINDOW, alpha=0.2, linewidth=0)
        ax.plot(df["timestamp"], df["value"], color=LINE, linewidth=1)
        ax.set_title(short_name(name), color=TEXT, fontsize=11, loc="left")
        ax.set_ylabel("CPU %", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
    handles = [plt.Line2D([], [], color=LINE, linewidth=2), plt.Rectangle((0, 0), 1, 1, color=WINDOW, alpha=0.2)]
    fig.legend(handles, ["CPU utilization", "NAB anomaly window"], loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("NAB AWS CloudWatch CPU series (5-minute points, 14 days each)", color=TEXT, fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    summary = summarise()
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "data_summary.csv", index=False)
    print(summary.to_string(index=False))
    plot_all(RESULTS / "plots" / "cpu_series.png")
    print("saved results/data_summary.csv and results/plots/cpu_series.png")
