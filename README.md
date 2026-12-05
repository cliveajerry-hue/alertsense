# AlertSense

AI alert triage for cloud infrastructure. AlertSense watches server metrics, flags unusual behaviour, and gives each alert a first-pass verdict (real problem or false alarm) with a likely cause and next steps.

Status: work in progress (Week 3: LLM triage with RAG).

## Project layout

- `src/` Python code
- `tests/` tests (run with `python -m pytest`)
- `data/` downloaded data (not in git)
- `results/` saved metrics and plots
- `src/service.py` and `src/dashboard.html` live replay service and dashboard
- `src/rag.py`, `src/triage.py`, `src/llm.py` doc search, triage agent, swappable LLM clients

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
python src/fetch_docs.py
python src/rag.py
python src/run_triage.py tuning
python src/run_triage.py cpu
python -m pytest
```

The triage steps need an LLM key in a `.env` file (never committed). See the top of `src/llm.py`. For Claude: `LLM_PROVIDER=claude` and `ANTHROPIC_API_KEY=...`.

## Live dashboard

Replays one CPU series as a live stream over a WebSocket (14 days in about 80 seconds) and flags alerts with the tuned past-only Isolation Forest. Each alert gets an LLM triage verdict (sent to on-call or dismissed), a likely cause, next steps and links to the docs it used. The NAB label is shown next to it for the demo only. If the server is not running, the page says so and shows the command to start it.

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

## Results: LLM triage (Week 3)

Every alert from the tuned past-only Isolation Forest goes to an LLM triage agent. Dismissed alerts are removed, then the same alert-level scoring as above is run again.

**Final result: 10 NAB AWS CPU series, run once with the frozen setup** (`results/triage/cpu_claude-sonnet-5-5_v2*.csv`)

| Stage | Alerts | True alerts | Windows caught (of 16) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Before triage | 55 | 22 | 11 | 0.400 | 0.688 | 0.506 |
| After triage | 9 | 8 | 7 | **0.889** | 0.438 | **0.586** |

- **Kept vs dismissed:** 9 alerts kept, 46 dismissed. 14 of the dismissed alerts were inside a labelled window.
- **Windows lost:** 4 windows that the detector caught had every alert dismissed (11 caught before, 7 after).
- **Cost and time per alert:** $0.0083 and 4.3 seconds on average (median 4.0 s, max 6.7 s), about 2,900 input and 260 output tokens. The whole 55-alert run cost $0.46. Times are with 8 alerts triaged at once.
- **Errors:** 0 failed calls and 0 made-up source ids.
- **Daily scheduled spikes:** all 5 alerts on ec2_24ae8d and all 4 on ec2_c6585a were dismissed (the LSTM still flagged most of these). One of the 5 on ec2_24ae8d was inside a labelled window.

**How triage works** (`src/triage.py`)
- **Input:** only what a live system knows when the alert fires: the metric name, the last 2 hours of points, stats for the past 24 hours and 7 days, and the max value near this time of day on each earlier day. NAB labels are never passed in (tests check this).
- **Docs:** 38 public troubleshooting docs (Linux performance, CPU, alerting, AWS and Azure monitoring, list in `docs/rag_sources.csv`). They are split into 913 chunks, embedded locally with `all-MiniLM-L6-v2` and searched with FAISS. The 4 best chunks for each alert go into the prompt.
- **Output:** JSON with verdict, confidence, likely cause, next steps and cited chunk ids. Ids not in the 4 given chunks are dropped and counted.
- **Decision rule:** the alert goes to a human only if the verdict is real_problem with medium or high confidence. Any error keeps the alert.
- **LLM clients:** swappable (Claude, Azure OpenAI, and a fake one for tests) in `src/llm.py`.

**How the setup was chosen (tuning series only, never the CPU labels)**

The prompt, decision rule and model were picked on the 7 non-CPU AWS series (73 alerts, 14 windows). F1 with no triage there is 0.437.

| Run | Model | Prompt | F1, dismiss false_alarm only | F1, keep only medium/high real_problem |
|---|---|---|---|---|
| 1 | Haiku 5.5 | v1 | 0.430 | 0.456 |
| 2 | Haiku 5.5 | v2 | 0.434 | 0.471 |
| 3 | Haiku 5.5 | v2 | 0.439 | 0.433 |
| 4 | Sonnet 5.5 | v2 | 0.512 | 0.558 |
| 5 | Sonnet 5.5 | v2 | 0.524 | 0.578 |

- **v1 to v2:** the v1 misses showed three problems. The "points at or above" count made no sense for drops, the model claimed spikes "went back to normal" when it could not see past the alert, and it called a spike routine even when it was bigger than every earlier same-time value. v2 fixes these.
- **Decision rule:** picked after runs 1 and 2 as the best of 4 rules tried. Run 3 (same prompt and model as run 2) showed Haiku's F1 moves by about 0.04 between identical runs, so the rule's gain for Haiku was within noise. For Sonnet the rule helped in both runs.
- **Model:** Sonnet 5.5 beat Haiku 5.5 by about 0.1 F1 on the tuning set, much more than the noise, so cost was not needed as a tiebreaker. Haiku costs $0.0007 per alert, Sonnet $0.0083.
- **Honest caveat:** I tried several prompts, rules and models on the tuning set and picked the best, so tuning scores are optimistic. The CPU run is the real test and was run once after the choice was frozen (commit 8b3a52b).
- **Total API spend for Week 3:** $1.79 (`results/api_spend.csv`).

**What this shows.** Triage more than doubles precision (0.400 to 0.889): 8 of the 9 alerts it keeps are real. The trade-off is recall: it loses 4 of the 11 windows the detector found. That suits a team drowning in false alarms. A team that cannot miss anything should use the "dismiss false_alarm only" rule or keep every alert.
