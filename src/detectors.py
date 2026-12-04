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

    It sees the whole series (including the future), so it is an offline baseline only.
    iforest_past_flags below is the fair, live-usable version.
    """
    feats = _features(values)
    model = IsolationForest(contamination=contamination, random_state=seed)
    return pd.Series(model.fit_predict(feats) == -1, index=values.index)


def iforest_past_flags(values: pd.Series, contamination: float = 0.01, refit_every: int = 288, seed: int = 0) -> pd.Series:
    """Past-only Isolation Forest: once a day, refit on every point seen so far, then score the next day.

    A point is flagged if it looks as unusual as the most unusual 1% of the past. Trees cannot see
    beyond the training range, but the past max is itself in that top 1%, so higher values still flag.
    The first day has no history, so it is never flagged (it is inside the unscored warm-up anyway).
    """
    feats = _features(values)
    flags = pd.Series(False, index=values.index)
    for start in range(refit_every, len(values), refit_every):
        model = IsolationForest(contamination=contamination, random_state=seed).fit(feats.iloc[:start])
        block = slice(start, start + refit_every)
        flags.iloc[block] = model.predict(feats.iloc[block]) == -1
    return flags
