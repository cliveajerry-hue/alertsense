"""Triage every alert from the tuned past-only Isolation Forest, then score before and after triage.

Run from the project root (needs an LLM set up in .env, see src/llm.py):
  python src/run_triage.py tuning [model]   the 7 non-CPU series: used to build the prompt and pick the model
  python src/run_triage.py cpu [model]      the 10 CPU series: final evaluation, run once with the frozen setup
Writes results/triage/<set>_<model>_<prompt version>.csv (one row per alert) and ..._summary.csv.
Every run's spend is added to results/api_spend.csv. A run stops before total spend passes BUDGET_USD.
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from detectors import iforest_past_flags
from llm import make_client
from metrics import PROBATION, alert_times, count_hits, prf
from nab import cpu_series_names, load_series, load_windows, short_name, tuning_series_names
from rag import DocIndex
from triage import PROMPT_VERSION, triage_alert

RESULTS = Path("results")
SPEND = RESULTS / "api_spend.csv"
BUDGET_USD = 5.0
WORKERS = 8  # alerts triaged at the same time. Each alert still times its own call.
COUNT_KEYS = ["alerts", "true_alerts", "windows", "caught"]


def spent_so_far() -> float:
    return float(pd.read_csv(SPEND)["cost_usd"].sum()) if SPEND.exists() else 0.0


def log_spend(what: str, model: str, calls: int, cost: float) -> None:
    row = pd.DataFrame([{"time": datetime.now().isoformat(timespec="seconds"), "what": what, "model": model,
                         "calls": calls, "cost_usd": round(cost, 5)}])
    row.to_csv(SPEND, mode="a", header=not SPEND.exists(), index=False)


def main(which: str, model: str | None = None, client=None, index=None) -> pd.DataFrame:
    names = {"tuning": tuning_series_names, "cpu": cpu_series_names}[which]()
    client, index = client or make_client(model), index or DocIndex.load()
    index.search("warm up")  # load the embedding model now, so its start-up time is not counted per alert

    # 1. Find the alerts. Warm-up alerts are never scored, so they are not triaged either.
    data, jobs = {}, []
    for name in names:
        df = load_series(name)
        flags = iforest_past_flags(df["value"], contamination=0.001)
        data[name] = (df, flags)
        scored_from = df["timestamp"].iloc[int(len(df) * PROBATION)]
        jobs += [(name, df.index[df["timestamp"] == t][0]) for t in alert_times(df["timestamp"], flags) if t >= scored_from]

    # 2. Triage them, stopping before the budget would be passed.
    budget_left = BUDGET_USD - spent_so_far()
    costs, lock = [], threading.Lock()

    def run(job):
        name, i = job
        with lock:
            if sum(costs) >= budget_left - 0.05:  # margin for calls already in flight
                return None
        df = data[name][0]
        out = triage_alert(df.loc[:i, ["timestamp", "value"]], Path(name).stem, client, index)
        with lock:
            costs.append(out["cost_usd"] or 0.0)
        print(f"{short_name(name)} {df.at[i, 'timestamp']} -> {out['verdict']} ({out['confidence']}) {out['error']}")
        return out

    with ThreadPoolExecutor(WORKERS) as pool:
        outs = list(pool.map(run, jobs))
    model_name = next((o["model"] for o in outs if o and o["model"]), "unknown")
    log_spend(f"{which} prompt {PROMPT_VERSION}", model_name, sum(o is not None for o in outs), sum(costs))
    if any(o is None for o in outs):
        sys.exit(f"STOPPED: total API spend would pass ${BUDGET_USD}. Spent so far: ${spent_so_far():.2f}")

    # 3. Score before and after. After triage, only alerts not dismissed count.
    rows, before, after = [], dict.fromkeys(COUNT_KEYS, 0), dict.fromkeys(COUNT_KEYS, 0)
    kept = {name: pd.Series(False, index=df.index) for name, (df, _) in data.items()}
    for (name, i), out in zip(jobs, outs):
        df = data[name][0]
        kept[name].iloc[i] = out["keep"]  # start point of an alert that survives triage
        rows.append({
            "series": short_name(name), "timestamp": df.at[i, "timestamp"], "value": df.at[i, "value"], **out,
            "next_steps": " | ".join(out["next_steps"]),
            "sources": " ".join(s["id"] for s in out["sources"]),
            "in_labelled_window": bool(df.at[i, "in_window"]),  # added after triage, for scoring only
        })
    for name, (df, flags) in data.items():
        for totals, f in [(before, flags), (after, kept[name])]:
            for key, c in count_hits(df["timestamp"], f, load_windows(name)).items():
                totals[key] += c

    alerts = pd.DataFrame(rows)
    dismissed = ~alerts["keep"]
    cost = alerts["cost_usd"].dropna()
    summary = pd.DataFrame([
        {"stage": "before triage", **before, **prf(before)},
        {"stage": "after triage", **after, **prf(after)},
    ])
    stats = {
        "model": model_name,
        "prompt_version": PROMPT_VERSION,
        "alerts_triaged": len(alerts),
        "kept": int((~dismissed).sum()),
        "dismissed": int(dismissed.sum()),
        "dismissed_but_in_window": int((dismissed & alerts["in_labelled_window"]).sum()),
        "windows_lost": before["caught"] - after["caught"],
        "errors": int((alerts["error"] != "").sum()),
        "invalid_sources": int(alerts["invalid_sources"].sum()),
        "mean_seconds": round(alerts["seconds"].mean(), 2),
        "median_seconds": round(alerts["seconds"].median(), 2),
        "max_seconds": round(alerts["seconds"].max(), 2),
        "mean_input_tokens": round(alerts["input_tokens"].mean()),
        "mean_output_tokens": round(alerts["output_tokens"].mean()),
        "mean_cost_usd": round(cost.mean(), 5) if len(cost) else None,
        "total_cost_usd": round(cost.sum(), 4) if len(cost) else None,
    }
    out_dir = RESULTS / "triage"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{which}_{model_name}_{PROMPT_VERSION}"
    alerts.to_csv(out_dir / f"{stem}.csv", index=False)
    summary.assign(**stats).to_csv(out_dir / f"{stem}_summary.csv", index=False)
    print("\n" + summary.to_string(index=False))
    print("\n" + "\n".join(f"{k}: {v}" for k, v in stats.items()))
    print(f"total API spend so far: ${spent_so_far():.4f}")
    return summary


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tuning", sys.argv[2] if len(sys.argv) > 2 else None)
