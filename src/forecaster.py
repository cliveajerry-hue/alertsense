"""LSTM forecaster: predict the next CPU point from the last 2 hours and the same 2 hours yesterday.

Points the model cannot predict (big forecast errors) become alerts. Because it sees yesterday,
it can learn that a spike which happens every day at the same time is expected.
"""
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from detectors import zscore_flags

DAY = 288     # points per day at 5-minute intervals
STEPS = 24    # 2 hours of history per input
WARMUP = 0.15  # same warm-up share as the scoring (NAB's probation period)


def scale(values: np.ndarray) -> np.ndarray:
    """Put series on a common scale using only warm-up stats, so no future data leaks in."""
    warm = values[: int(len(values) * WARMUP)]
    return (values - warm.mean()) / max(warm.std(), 1e-3)


def make_windows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs for each target point t: shape (n, STEPS, 2).

    Feature 0 at step i is x[t-STEPS+i] (the last 2 hours).
    Feature 1 at step i is x[t-STEPS+i+1-DAY] (yesterday, one step ahead), so the last step holds x[t-DAY],
    the value at this exact time yesterday. Nothing at or after t is used.
    """
    t = np.arange(DAY + STEPS, len(x))
    win = sliding_window_view(x, STEPS)  # win[k] = x[k : k+STEPS]
    inputs = np.stack([win[t - STEPS], win[t - STEPS + 1 - DAY]], axis=-1)
    return inputs, x[t], t


class Forecaster(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.lstm(inputs)
        return self.out(hidden_states[:, -1]).squeeze(-1)  # use the state after the last step


def train_forecaster(train_series: list[pd.Series], epochs: int = 5, seed: int = 0) -> Forecaster:
    """Train on whole other series (leave-one-series-out). Settings are fixed, not tuned on labels."""
    torch.manual_seed(seed)
    parts = [make_windows(scale(s.to_numpy(dtype=np.float32))) for s in train_series]
    inputs = torch.tensor(np.concatenate([p[0] for p in parts]))
    targets = torch.tensor(np.concatenate([p[1] for p in parts]))

    model = Forecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.HuberLoss()  # less pulled around by the rare anomalies in the training series
    for _ in range(epochs):
        for idx in torch.randperm(len(inputs)).split(256):
            opt.zero_grad()
            loss_fn(model(inputs[idx]), targets[idx]).backward()
            opt.step()
    return model.eval()


def forecast_errors(values: pd.Series, model: Forecaster) -> pd.Series:
    """Actual minus predicted, in scaled units. NaN for the first day (no 'yesterday' yet)."""
    inputs, targets, t = make_windows(scale(values.to_numpy(dtype=np.float32)))
    with torch.no_grad():
        pred = model(torch.from_numpy(inputs)).numpy()
    errors = pd.Series(np.nan, index=values.index)
    errors.iloc[t] = targets - pred
    return errors


def lstm_flags(values: pd.Series, model: Forecaster) -> pd.Series:
    """Same rule as the z-score baseline (1-day window, 3 sigma), applied to forecast errors."""
    return zscore_flags(forecast_errors(values, model))
