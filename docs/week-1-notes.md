# Week 1 notes: data and baseline detectors

## What was built

1. **Project setup.** A Python virtual environment, a `.gitignore` (keeps out the venv, `.env` secrets and downloaded data), `requirements.txt` and a README.
2. **Data download** (`src/download_data.py`). Downloads the 10 AWS CloudWatch CPU series from the Numenta Anomaly Benchmark (NAB) plus NAB's label file. Each series is 4,032 points, one every 5 minutes, so 14 days.
3. **Loader** (`src/nab.py`). Turns a CSV plus its labels into one table with `timestamp`, `value` and `in_window` (True if the point is inside a labelled anomaly window).
4. **Exploration** (`src/explore.py`). Prints a summary table (`results/data_summary.csv`) and plots all 10 series with the anomaly windows shaded (`results/plots/cpu_series.png`).
5. **Two baseline detectors** (`src/detectors.py`). Rolling z-score and Isolation Forest.
6. **Scoring** (`src/metrics.py`, `src/run_baselines.py`). Alert-level precision, recall and F1 against NAB's labels.
7. **Tests** (`tests/test_baselines.py`). Five small tests on made-up data. Run with `python -m pytest`.

## Why each choice was made

**NAB data.** It is public, real AWS CloudWatch data, and comes with labels made by people. That means we can measure the detectors honestly instead of guessing. No employer data is used.

**pandas pinned to 2.2.3.** Windows Smart App Control blocked a compiled file inside pandas 3.1.2 (it was too new to have a reputation with Windows). 2.2.3 loads fine. We also always run tools as `python -m pip`, `python -m pytest` for the same reason.

**Rolling z-score.** The simplest "is this point unusual?" rule. For each point, look at the previous day (288 points), work out the average and standard deviation, and flag the point if it is more than 3 standard deviations away. It only uses the past, so it could run live. It is the kind of static-threshold rule many monitoring tools use, which makes it a fair "before" picture.

**Isolation Forest.** A classic machine learning anomaly detector from scikit-learn. It builds many random trees that keep splitting the data. Unusual points get separated (isolated) in fewer splits. It looks at two features: the CPU value and how far it is from the last hour's average. It flags the most unusual 1% of points.

**Why the Isolation Forest is fitted on the whole series.** First we fitted it only on the warm-up period, like a real live system would. A test failed, and we found out why: the trees can only split inside the range of values they were trained on. So a value of 40, or even 1000, got exactly the same score (-0.664) as the highest training value. A CPU jump to 100% would look "normal". Fitting on the whole series fixes this, but it means the model sees the future. That makes it an **offline** baseline only. The Week 2 model needs to deal with this properly.

**One alert per run of flagged points.** If a detector flags 10 points in a row, an on-call engineer gets one page, not ten. So we group consecutive flags into a single alert. That matches how alerting really works.

**Alert-level precision and recall.**
- Precision = alerts that land inside a labelled anomaly window / all alerts. It answers "when it pages me, how often is it real?"
- Recall = anomaly windows with at least one alert / all anomaly windows. It answers "how many real incidents did it catch?"
- F1 combines both into one number (their harmonic mean, which stays low if either one is low).
- We add up the counts across all 10 series and compute the scores once (called a micro-average). This avoids dividing by zero on `ec2_c6585a`, which has no anomalies at all.

**15% warm-up not scored.** This is NAB's own rule. A detector needs some history before it can judge anything. It also explains a big unlabelled dip in `ec2_ac20cd` around April 4: it falls in the warm-up.

**Settings fixed in advance.** 1-day window, 3 sigma, 1% contamination. We did not tune them on the labels, because tuning on the same labels you score with makes the results look better than they really are.

## What the data looks like

From `results/data_summary.csv` and the plot:
- 10 series, 16 labelled anomaly windows in total. About 10% of the points sit inside a window (8.5% for `ec2_825cc2`, 0% for `ec2_c6585a`).
- `ec2_24ae8d` and `ec2_c6585a` have a spike at the same time every day. These are normal scheduled jobs, exactly the kind of false alarm a human would close.
- The real anomalies are mostly **level shifts** (CPU moves to a new normal and stays there), for example `ec2_ac20cd`, `ec2_825cc2` and both `rds` series.

## Results (real run)

| Detector | Alerts | True alerts | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Rolling z-score | 327 | 72 | 0.220 | 0.938 | 0.357 |
| Isolation Forest | 264 | 76 | 0.288 | 0.938 | 0.440 |

What this means in plain words:
- Both detectors caught 15 of the 16 anomaly windows. Recall is not the problem.
- Precision is the problem. About 78% of z-score alerts and 71% of Isolation Forest alerts were false alarms.
- On `ec2_c6585a`, which has no anomalies at all, the z-score raised 12 alerts and the Isolation Forest raised 34. All false.
- Isolation Forest wins overall (F1 0.440 vs 0.357), mostly because it raised fewer alerts.
- Recall is high partly because NAB's windows are wide (each is more than a day long), so one lucky alert anywhere inside counts as a catch.

This is the motivation for the rest of the project: a better detector (Week 2) and an LLM triage step that can dismiss false alarms (Week 3).

## Likely interview questions

**Q: Why not just use a fixed threshold like "CPU above 90%"?**
A: Normal CPU is very different per server. One of our series normally sits around 90% CPU, another around 0.1%. A fixed threshold would fire constantly on the first and never on the second. A rolling z-score adapts to each server's own normal.

**Q: Why measure precision and recall instead of accuracy?**
A: Anomalies are rare (about 10% of points here). A detector that never fires would be about 90% "accurate" and completely useless. Precision and recall focus on the alerts and the incidents, which is what on-call engineers care about.

**Q: Why count alerts instead of individual points?**
A: An on-call engineer gets paged once for an incident, not once per 5-minute point. Point-level scoring would reward a detector for flagging the same incident many times.

**Q: Your recall is 0.938. Isn't that great?**
A: It is good but a bit flattering. NAB's anomaly windows are long, so any alert inside a window counts. The real weakness is precision. Most alerts are false alarms, which is exactly the problem the project is trying to solve.

**Q: What is an Isolation Forest and why does it work?**
A: It builds random trees that keep splitting the data on random features at random values. Normal points sit in crowded areas and take many splits to isolate. Anomalies sit alone and get isolated in few splits. The average number of splits becomes the anomaly score.

**Q: What limitation of Isolation Forest did you find?**
A: When trained only on early data, it gives every value above the training maximum the same score as that maximum, because the trees never split beyond the range they saw. I showed this with a test: values of 40 and 1000 scored exactly the same. So I fitted it on the whole series and labelled it an offline baseline.

**Q: Is your Isolation Forest result fair compared to the z-score?**
A: Not completely. The Isolation Forest sees the whole series, including the future, while the z-score only uses the past. So the Isolation Forest has a small advantage. I state this openly in the README.

**Q: How did you avoid overfitting to the labels?**
A: I picked all settings (1-day window, 3 sigma, 1% contamination) before looking at the scores and did not tune them. If I tune later, I need to split the series so the tuning data and scoring data are different.

**Q: Why skip the first 15% of each series?**
A: It is NAB's standard rule. Detectors need history before they can judge what is normal, so early alerts are not fair to score.

**Q: How did you make sure your scoring code is correct?**
A: Unit tests on tiny made-up examples where I can work out the right answer by hand. For example, two alerts with one inside a window and one window missed must give precision 0.5, recall 0.5 and F1 0.5.

**Q: What would you do next to improve precision?**
A: Use a model that learns each server's normal patterns, including daily cycles (Week 2, PyTorch). Then add an LLM triage step that looks at the alert in context and can dismiss known patterns like scheduled daily spikes (Week 3).
