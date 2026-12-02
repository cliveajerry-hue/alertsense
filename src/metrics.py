"""Alert-level precision, recall and F1 against NAB anomaly windows."""
import pandas as pd

PROBATION = 0.15  # NAB's rule: the first 15% of each series is warm-up and is not scored


def alert_times(timestamps: pd.Series, flags: pd.Series) -> list[pd.Timestamp]:
    """A run of consecutive flagged points is one alert. Return the time each alert starts."""
    starts = flags & ~flags.shift(1, fill_value=False)
    return list(timestamps[starts.to_numpy()])


def count_hits(timestamps: pd.Series, flags: pd.Series, windows: list, probation: float = PROBATION) -> dict:
    """Count alerts, alerts inside a window, scored windows and windows with at least one alert."""
    start = timestamps.iloc[int(len(timestamps) * probation)]
    alerts = [t for t in alert_times(timestamps, flags) if t >= start]
    scored = [(s, e) for s, e in windows if e >= start]

    def inside(t):
        return any(s <= t <= e for s, e in scored)

    return {
        "alerts": len(alerts),
        "true_alerts": sum(inside(t) for t in alerts),
        "windows": len(scored),
        "caught": sum(any(s <= t <= e for t in alerts) for s, e in scored),
    }


def prf(counts: dict) -> dict:
    """Precision = true alerts / alerts. Recall = caught windows / windows. Undefined values become 0."""
    p = counts["true_alerts"] / counts["alerts"] if counts["alerts"] else 0.0
    r = counts["caught"] / counts["windows"] if counts["windows"] else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}
