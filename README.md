# AlertSense

AI alert triage for cloud infrastructure. AlertSense watches server metrics, flags unusual behaviour, and gives each alert a first-pass verdict (real problem or false alarm) with a likely cause and next steps.

Status: work in progress (Week 1: data and baseline detectors).

## Project layout

- `src/` Python code
- `tests/` tests (run with `python -m pytest`)
- `data/` downloaded data (not in git)
- `results/` saved metrics and plots

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Data

Server metrics come from the public [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), using the 10 `realAWSCloudwatch` CPU utilization series and NAB's anomaly windows as ground truth.

## How to run

```powershell
python src/download_data.py
python src/explore.py
python src/run_baselines.py
python -m pytest
```

## Results: baseline detectors (Week 1)

Scored on all 10 NAB AWS CPU series. A run of consecutive flagged points counts as one alert. Precision is the share of alerts inside a labelled anomaly window. Recall is the share of windows with at least one alert. The first 15% of each series is warm-up and not scored (NAB's rule). Settings were fixed in advance, not tuned on the labels.

| Detector | Alerts | True alerts | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Rolling z-score (1-day window, 3 sigma) | 327 | 72 | 0.220 | 0.938 | 0.357 |
| Isolation Forest (1% contamination) | 264 | 76 | 0.288 | 0.938 | 0.440 |

Both catch 15 of 16 anomaly windows, but most alerts are false alarms. Per-series numbers are in `results/baseline_per_series.csv`. Note: the Isolation Forest is fitted on the whole series, so it is an offline baseline and not usable live as is.

Plain-language notes on what was built and why: [docs/week-1-notes.md](docs/week-1-notes.md).
