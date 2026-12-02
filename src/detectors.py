"""Baseline anomaly detectors. Each takes a Series of CPU values and returns a bool Series (True = anomalous)."""
import pandas as pd
from sklearn.ensemble import IsolationForest


def zscore_flags(values: pd.Series, window: int = 288, threshold: float = 3.0) -> pd.Series:
    """Flag points more than `threshold` std devs from the rolling mean of the previous `window` points.

    288 points = 1 day at 5-minute intervals. shift(1) means a point is never part of its own
    baseline, so this only uses the past and would work on a live stream.
    """
    past = values.rolling(window, min_periods=window // 4)
    z = (values - past.mean().shift(1)) / past.std().shift(1)
    return z.abs() > threshold  # NaN (not enough history yet) compares as False


def _features(values: pd.Series) -> pd.DataFrame:
    # Level and short-term change: how high is CPU, and how far is it from the last hour's average?
    last_hour = values.rolling(12, min_periods=1).mean().shift(1)
    return pd.DataFrame({"value": values, "change": values - last_hour}).fillna(0.0)


def iforest_flags(values: pd.Series, contamination: float = 0.01, seed: int = 0) -> pd.Series:
    """Fit an Isolation Forest on the whole series and flag the most unusual 1% of points.

    shortcut: it sees the whole series (including the future), so it is an offline baseline only.
    Fitting on the warm-up alone does not work: trees only split inside the training range, so any
    value above the training max gets the same score as that max (a CPU jump to 100% looks "normal").
    Week 2's model must handle this properly for live use.
    """
    feats = _features(values)
    model = IsolationForest(contamination=contamination, random_state=seed)
    return pd.Series(model.fit_predict(feats) == -1, index=values.index)
