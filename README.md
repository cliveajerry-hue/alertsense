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

Server metrics come from the public [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), using the `realAWSCloudwatch` series and NAB's anomaly labels.
