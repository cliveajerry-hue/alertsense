# AlertSense

AI alert triage for cloud infrastructure. AlertSense watches server metrics, flags unusual behaviour, and gives each alert a first-pass verdict (real problem or false alarm) with a likely cause and next steps.

Status: work in progress (Week 2: PyTorch model and live service).

## Project layout

- `src/` Python code
- `tests/` tests (run with `python -m pytest`)
- `data/` downloaded data (not in git)
- `results/` saved metrics and plots
- `src/service.py` and `src/dashboard.html` live replay service and dashboard

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Data

Server metrics come from the public [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), using the 10 `realAWSCloudwatch` CPU utilization series and NAB's anomaly windows as ground truth. The 7 other `realAWSCloudwatch` series (network, disk, request count) are a separate tuning set: settings are picked on them, never on the CPU labels.

## How to run

```powershell
python src/download_data.py
python src/explore.py
python src/tune.py
python src/run_detectors.py
python -m pytest
```

## Live dashboard

Replays one CPU series as a live stream over a WebSocket (14 days in about 80 seconds) and flags alerts with the tuned past-only Isolation Forest. Each alert shows whether it falls inside a NAB anomaly window.

```powershell
python -m uvicorn service:app --app-dir src
```

Then open http://127.0.0.1:8000, pick a series and press Start.

## Results: all detectors (Week 2)

Scored on all 10 NAB AWS CPU series. A run of consecutive flagged points counts as one alert. Precision is the share of alerts inside a labelled anomaly window. Recall is the share of windows with at least one alert. The first 15% of each series is warm-up and not scored (NAB's rule).

| Detector | Live-usable? | Alerts | True alerts | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Rolling z-score (3 sigma, Week 1) | yes | 327 | 72 | 0.220 | 0.938 | 0.357 |
| Isolation Forest, whole series (1%, Week 1) | no, sees the future | 264 | 76 | 0.288 | 0.938 | 0.440 |
| Isolation Forest, past only (1%) | yes | 408 | 100 | 0.245 | 0.938 | 0.389 |
| Rolling z-score, tuned (6 sigma) | yes | 75 | 23 | 0.307 | 0.688 | 0.424 |
| Isolation Forest, past only, tuned (0.1%) | yes | 55 | 22 | **0.400** | 0.688 | **0.506** |
| LSTM range forecaster, tuned (margin 5) | yes | 58 | 16 | 0.276 | 0.500 | 0.356 |

- **Past only**: the past-only Isolation Forest refits once a day on everything seen so far and scores the next day. Tests in `tests/test_no_future.py` check that changing future values never changes earlier flags.
- **Tuned**: each live detector has one setting, picked by best F1 on the 7 non-CPU tuning series (`src/tune.py`, all options in `results/tuning.csv`).
- **LSTM range forecaster** (`src/forecaster.py`): it sees the last 2 hours plus yesterday from 1 hour before to 1 hour after this time of day, and predicts the 1st and 99th percentile of the next point. A point more than the margin outside that range is flagged. It is trained leave-one-series-out: on the other 9 CPU series, never the one being scored. No labels are used in training.
- Per-series numbers: `results/detectors_per_series.csv`.

**What this shows.** The biggest precision gain came from tuning the alert threshold on separate data, not from the deep model. The tuned past-only Isolation Forest cuts alerts from 264 to 55 and raises precision from 0.288 to 0.400, but catches 11 of 16 windows instead of 15. The LSTM did not beat it.

**Daily scheduled spikes** (ec2_24ae8d and ec2_c6585a spike once a day around 3 AM). Alerts on those two series: z-score 13 and 12, tuned past-only Isolation Forest 5 and 4, LSTM 14 and 11. The LSTM still flags most of these spikes. Each spike is a single 5-minute point that moves by a few minutes each day, and the training series hold only about 15 examples of this pattern, so the model only learned to raise its upper edge to about 60% of the spike height.

**Honest history of the LSTM.** Three versions were scored on the CPU labels. Each change was made after diagnosing a problem from values and alert counts, not labels, but I saw the CPU scores between versions, so the final LSTM numbers are not fully blind.

| Version | What changed | Alerts | Precision | Recall | F1 |
|---|---|---|---|---|---|
| v1 (commit 2c9546c) | predicts the next point, 3-sigma rule on its errors | 315 | 0.175 | 0.812 | 0.287 |
| v2 (commit 396ce86) | predicts a range, sees yesterday centred on now | 365 | 0.115 | 0.562 | 0.191 |
| v3 (final) | works relative to the last value plus a skip connection | 58 | 0.276 | 0.500 | 0.356 |

v1 could not predict the exact minute of a daily spike. v2 fixed the daily spikes (2 alerts each on ec2_24ae8d and ec2_c6585a) but its output was capped, so it could not follow a level shift and flooded rds_e47b3b with 298 alerts. v3 follows level shifts but lost most of v2's daily-spike gain.

Plain-language notes on what was built and why: [docs/week-1-notes.md](docs/week-1-notes.md).
