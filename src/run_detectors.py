"""Run all detectors on the 10 CPU series and score them against NAB labels.

"tuned" settings were picked by src/tune.py on the 7 non-CPU series, never on these labels.

Run from the project root:  python src/run_detectors.py
Writes results/detectors_per_series.csv and results/detectors_summary.csv
"""
from pathlib import Path

import pandas as pd

from detectors import iforest_flags, iforest_past_flags, zscore_flags
from forecaster import lstm_flags, train_forecaster
from metrics import count_hits, prf
from nab import cpu_series_names, load_series, load_windows, short_name

RESULTS = Path("results")


def main() -> None:
    data = {name: load_series(name) for name in cpu_series_names()}
    rows = []
    for name, df in data.items():
        values = df["value"]
        # Leave-one-series-out: the LSTM never sees the series it is scoring.
        model = train_forecaster([d["value"] for other, d in data.items() if other != name])
        flags = {
            "rolling_zscore": zscore_flags(values),
            "isolation_forest_offline": iforest_flags(values),
            "isolation_forest_past_only": iforest_past_flags(values),
            "rolling_zscore_tuned": zscore_flags(values, threshold=6.0),
            "isolation_forest_past_only_tuned": iforest_past_flags(values, contamination=0.001),
            "lstm_range_tuned": lstm_flags(values, model),  # margin 5.0, see forecaster.MARGIN
        }
        for det_name, det_flags in flags.items():
            counts = count_hits(df["timestamp"], det_flags, load_windows(name))
            rows.append({"detector": det_name, "series": short_name(name), **counts, **prf(counts)})
        print(f"done {short_name(name)}")
    per_series = pd.DataFrame(rows)

    # Overall score: add up the counts across all series, then compute P/R/F1 once (micro-average).
    totals = per_series.groupby("detector", sort=False)[["alerts", "true_alerts", "windows", "caught"]].sum()
    summary = pd.DataFrame([{"detector": d, **c, **prf(c)} for d, c in totals.to_dict("index").items()])

    RESULTS.mkdir(exist_ok=True)
    per_series.to_csv(RESULTS / "detectors_per_series.csv", index=False)
    summary.to_csv(RESULTS / "detectors_summary.csv", index=False)
    print(per_series.to_string(index=False), "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
