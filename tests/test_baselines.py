"""Small checks on made-up data so we know the scoring and detectors behave as intended."""
import numpy as np
import pandas as pd

from detectors import iforest_flags, zscore_flags
from metrics import alert_times, count_hits, prf

TS = pd.Series(pd.date_range("2026-01-01", periods=10, freq="5min"))


def test_consecutive_flags_are_one_alert():
    flags = pd.Series([False, True, True, False, True, False, False, False, False, False])
    assert alert_times(TS, flags) == [TS[1], TS[4]]


def test_precision_recall_f1():
    # Two alerts (at points 1 and 7). One window covers point 1, another covers points 4-5 (missed).
    flags = pd.Series([False, True, False, False, False, False, False, True, False, False])
    windows = [(TS[0], TS[2]), (TS[4], TS[5])]
    counts = count_hits(TS, flags, windows, probation=0.0)
    assert counts == {"alerts": 2, "true_alerts": 1, "windows": 2, "caught": 1}
    assert prf(counts) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_probation_alerts_are_ignored():
    flags = pd.Series([True] + [False] * 9)
    counts = count_hits(TS, flags, [(TS[0], TS[1])], probation=0.5)
    assert counts["alerts"] == 0 and counts["windows"] == 0
    assert prf(counts) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def _noisy_with_spike():
    values = pd.Series(np.random.default_rng(0).normal(10, 0.5, 600))
    values[500] = 40  # one obvious spike
    return values


def test_zscore_flags_spike_only():
    flags = zscore_flags(_noisy_with_spike(), window=100)
    assert flags[500]
    assert flags.sum() < 10  # quiet noise should rarely trip a 3-sigma rule


def test_iforest_flags_spike():
    assert iforest_flags(_noisy_with_spike())[500]
