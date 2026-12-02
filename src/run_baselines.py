"""Run both baseline detectors on all 10 CPU series and score them against NAB labels.

Run from the project root:  python src/run_baselines.py
Writes results/baseline_per_series.csv and results/baseline_summary.csv
"""
from pathlib import Path

import pandas as pd

from detectors import iforest_flags, zscore_flags
from metrics import count_hits, prf
from nab import cpu_series_names, load_series, load_windows, short_name

DETECTORS = {"rolling_zscore": zscore_flags, "isolation_forest": iforest_flags}
RESULTS = Path("results")


def main() -> None:
    rows = []
    for name in cpu_series_names():
        df = load_series(name)
        for det_name, detect in DETECTORS.items():
            counts = count_hits(df["timestamp"], detect(df["value"]), load_windows(name))
            rows.append({"detector": det_name, "series": short_name(name), **counts, **prf(counts)})
    per_series = pd.DataFrame(rows)

    # Overall score: add up the counts across all series, then compute P/R/F1 once (micro-average).
    totals = per_series.groupby("detector", sort=False)[["alerts", "true_alerts", "windows", "caught"]].sum()
    summary = pd.DataFrame([{"detector": d, **c, **prf(c)} for d, c in totals.to_dict("index").items()])

    RESULTS.mkdir(exist_ok=True)
    per_series.to_csv(RESULTS / "baseline_per_series.csv", index=False)
    summary.to_csv(RESULTS / "baseline_summary.csv", index=False)
    print(per_series.to_string(index=False), "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
