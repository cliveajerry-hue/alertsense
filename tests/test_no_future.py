"""Live detectors must not use the future: changing later values must not change earlier flags."""
import numpy as np
import pandas as pd

from detectors import iforest_past_flags, zscore_flags
from forecaster import DAY, STEPS, lstm_flags, make_windows, train_forecaster

CUT = 700  # past the warm-up (15%) of a 1200-point series


def _series(seed=0, n=1200):
    rng = np.random.default_rng(seed)
    return pd.Series(10 + np.sin(np.arange(n) * 2 * np.pi / DAY) + rng.normal(0, 0.3, n))


def _changed_future(values):
    later = values.copy()
    later[CUT:] = 90.0  # wild change from CUT onwards
    return later


def test_windows_only_use_points_before_target():
    x = np.arange(DAY * 2, dtype=np.float32)  # value = its own index, so we can read positions back
    inputs, targets, t = make_windows(x)
    assert (inputs.max(axis=(1, 2)) < t).all()
    assert (targets == t).all()
    assert inputs.shape == (len(t), STEPS, 2)


def test_zscore_ignores_future():
    v = _series()
    assert zscore_flags(v)[:CUT].equals(zscore_flags(_changed_future(v))[:CUT])


def test_iforest_past_ignores_future():
    v = _series()
    assert iforest_past_flags(v)[:CUT].equals(iforest_past_flags(_changed_future(v))[:CUT])


def test_lstm_ignores_future():
    model = train_forecaster([_series(1), _series(2)], epochs=1)
    v = _series()
    assert lstm_flags(v, model)[:CUT].equals(lstm_flags(_changed_future(v), model)[:CUT])
