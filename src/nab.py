"""Load NAB CPU series and their labelled anomaly windows from data/nab/."""
import json
from pathlib import Path

import pandas as pd

DATA = Path("data/nab")


def _all_windows() -> dict:
    return json.loads((DATA / "combined_windows.json").read_text())


def cpu_series_names() -> list[str]:
    """Names like 'realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv'."""
    return sorted(k for k in _all_windows() if k.startswith("realAWSCloudwatch/") and "cpu_utilization" in k)


def tuning_series_names() -> list[str]:
    """The 7 non-CPU AWS series (network, disk, requests). Used only to tune settings, never scored."""
    return sorted(k for k in _all_windows() if k.startswith("realAWSCloudwatch/") and "cpu_utilization" not in k)


def load_windows(name: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """NAB's anomaly windows for one series, as (start, end) timestamps."""
    return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in _all_windows()[name]]


def load_series(name: str) -> pd.DataFrame:
    """Columns: timestamp, value, in_window (True if the point is inside a labelled anomaly window)."""
    df = pd.read_csv(DATA / name, parse_dates=["timestamp"])
    df["in_window"] = False
    for start, end in load_windows(name):
        df.loc[df["timestamp"].between(start, end), "in_window"] = True
    return df


def short_name(name: str) -> str:
    """'realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv' -> 'ec2_24ae8d'."""
    stem = Path(name).stem
    return stem.replace("_cpu_utilization", "")
