"""Pick one setting per live detector on the 7 non-CPU AWS series (separate data, never the CPU labels).

Run from the project root:  python src/tune.py
Writes results/tuning.csv. Copy the best values into the detectors' defaults / run_detectors.py.
"""
from pathlib import Path

import pandas as pd

from detectors import iforest_past_flags, zscore_flags
from forecaster import lstm_flags, train_forecaster
from metrics import count_hits, prf
from nab import cpu_series_names, load_series, load_windows, tuning_series_names


def main() -> None:
    # The LSTM learns from CPU values only (no labels), then is scored on the tuning series.
    model = train_forecaster([load_series(n)["value"] for n in cpu_series_names()])
    grid = (
        [("rolling_zscore", "threshold", k, lambda v, k=k: zscore_flags(v, threshold=k)) for k in [3, 4, 5, 6, 8]]
        + [("isolation_forest_past_only", "contamination", c, lambda v, c=c: iforest_past_flags(v, contamination=c))
           for c in [0.01, 0.005, 0.002, 0.001]]
        + [("lstm_range", "margin", m, lambda v, m=m: lstm_flags(v, model, margin=m)) for m in [0, 0.5, 1, 2, 3, 5, 8]]
    )
    tuning = {n: load_series(n) for n in tuning_series_names()}
    rows = []
    for detector, setting, value, detect in grid:
        totals = {"alerts": 0, "true_alerts": 0, "windows": 0, "caught": 0}
        for name, df in tuning.items():
            for key, c in count_hits(df["timestamp"], detect(df["value"]), load_windows(name)).items():
                totals[key] += c
        rows.append({"detector": detector, "setting": setting, "value": value, **totals, **prf(totals)})
    table = pd.DataFrame(rows)
    table.to_csv(Path("results") / "tuning.csv", index=False)
    print(table.to_string(index=False), "\n")
    print("best by F1:")
    print(table.loc[table.groupby("detector", sort=False)["f1"].idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()
