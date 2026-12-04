"""LSTM range forecaster: predict the normal range of the next CPU point, alert when a point is far outside it.

Inputs are the last 2 hours and yesterday from 1 hour before to 1 hour after this time of day.
The model predicts the 1st and 99th percentile of the next point instead of one exact value.
Why: a daily spike that lands a few minutes earlier or later each day cannot be predicted exactly,
but a model that saw a spike around this time yesterday can raise its 99th percentile to cover it.
"""
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

DAY = 288      # points per day at 5-minute intervals
STEPS = 24     # 2 hours per input sequence
WARMUP = 0.15  # same warm-up share as the scoring (NAB's probation period)
QUANTILES = torch.tensor([0.01, 0.99])
MARGIN = 5.0   # picked by src/tune.py on the 7 non-CPU tuning series, never on CPU labels


def scale(values: np.ndarray) -> np.ndarray:
    """Put series on a common scale using only warm-up stats, so no future data leaks in."""
    warm = values[: int(len(values) * WARMUP)]
    return (values - warm.mean()) / max(warm.std(), 1e-3)


def make_windows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inputs for each target point t: shape (n, STEPS, 3).

    Feature 0 is x[t-24 .. t-1], the last 2 hours.
    Feature 1 is x[t-DAY-12 .. t-DAY+11], yesterday centred on this time of day. t-DAY+11 is still
    almost a day before t, so nothing at or after t is used.
    Feature 2 is the max of feature 1, repeated at every step. The LSTM can learn this on its own,
    but only slowly from the few daily spikes in the data, so we hand it over directly.
    """
    t = np.arange(DAY + STEPS, len(x))
    win = sliding_window_view(x, STEPS)  # win[k] = x[k : k+STEPS]
    recent, yesterday = win[t - STEPS], win[t - DAY - STEPS // 2]
    yesterday_max = np.repeat(yesterday.max(axis=1, keepdims=True), STEPS, axis=1)
    return np.stack([recent, yesterday, yesterday_max], axis=-1), x[t], t


class RangeForecaster(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, batch_first=True)
        # Output sees the LSTM summary plus the last step's raw features (a linear skip connection).
        self.out = nn.Linear(hidden + 3, len(QUANTILES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # LSTM states are capped between -1 and 1, so big values get squashed. Two fixes:
        # 1. Work relative to the last value, so a level shift does not matter.
        # 2. The skip connection lets a big "yesterday max" pass straight to the output.
        last = inputs[:, -1:, :1]  # (n, 1, 1)
        relative = inputs - last
        hidden_states, _ = self.lstm(relative)
        summary = torch.cat([hidden_states[:, -1], relative[:, -1]], dim=1)
        return last[:, 0] + self.out(summary)  # (n, 2): low and high edge of the normal range


def pinball_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard quantile loss: trains column j to be the QUANTILES[j] percentile of the target."""
    diff = target.unsqueeze(1) - pred
    return torch.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).mean()


def train_forecaster(train_series: list[pd.Series], epochs: int = 30, seed: int = 0) -> RangeForecaster:
    """Train on whole other series (leave-one-series-out). Labels are never used."""
    torch.manual_seed(seed)
    parts = [make_windows(scale(s.to_numpy(dtype=np.float32))) for s in train_series]
    inputs = torch.tensor(np.concatenate([p[0] for p in parts]))
    targets = torch.tensor(np.concatenate([p[1] for p in parts]))

    model = RangeForecaster()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(inputs)).split(256):
            opt.zero_grad()
            pinball_loss(model(inputs[idx]), targets[idx]).backward()
            opt.step()
    return model.eval()


def predict_range(values: pd.Series, model: RangeForecaster) -> pd.DataFrame:
    """Columns: actual, low, high (scaled units). NaN for the first day (no 'yesterday' yet)."""
    inputs, targets, t = make_windows(scale(values.to_numpy(dtype=np.float32)))
    with torch.no_grad():
        pred = model(torch.from_numpy(inputs)).numpy()
    out = pd.DataFrame(np.nan, index=values.index, columns=["actual", "low", "high"])
    out.iloc[t] = np.column_stack([targets, pred])
    return out


def lstm_flags(values: pd.Series, model: RangeForecaster, margin: float = MARGIN) -> pd.Series:
    """Flag points more than `margin` (in warm-up std units) outside the predicted normal range."""
    r = predict_range(values, model)
    return (r["actual"] > r["high"] + margin) | (r["actual"] < r["low"] - margin)  # NaN compares False
