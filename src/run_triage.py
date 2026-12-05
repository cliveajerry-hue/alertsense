"""Triage every alert from the tuned past-only Isolation Forest, then score before and after triage.

Run from the project root (needs an LLM set up in .env, see src/llm.py):
  python src/run_triage.py tuning   the 7 non-CPU series: used to build the prompt and rules
  python src/run_triage.py cpu      the 10 CPU series: final evaluation, run once the prompt is frozen
Writes results/triage_<set>.csv (one row per alert) and results/triage_summary_<set>.csv
"""
import sys
from pathlib import Path

import pandas as pd

from detectors import iforest_past_flags
from llm import make_client
from metrics import PROBATION, alert_times, count_hits, prf
from nab import cpu_series_names, load_series, load_windows, short_name, tuning_series_names
from rag import DocIndex
from triage import triage_alert

RESULTS = Path("results")
COUNT_KEYS = ["alerts", "true_alerts", "windows", "caught"]


def main(which: str, client=None, index=None) -> pd.DataFrame:
    names = {"tuning": tuning_series_names, "cpu": cpu_series_names}[which]()
    client, index = client or make_client(), index or DocIndex.load()
    index.search("warm up")  # load the embedding model now, so its start-up time is not counted per alert
    rows, before, after = [], dict.fromkeys(COUNT_KEYS, 0), dict.fromkeys(COUNT_KEYS, 0)
    for name in names:
        df = load_series(name)
        flags = iforest_past_flags(df["value"], contamination=0.001)
        scored_from = df["timestamp"].iloc[int(len(df) * PROBATION)]
        kept = pd.Series(False, index=df.index)  # start point of each alert that survives triage
        for t in alert_times(df["timestamp"], flags):
            if t < scored_from:
                continue  # warm-up alerts are never scored, so they are not triaged either
            i = df.index[df["timestamp"] == t][0]
            out = triage_alert(df.loc[:i, ["timestamp", "value"]], Path(name).stem, client, index)
            kept.iloc[i] = out["verdict"] != "false_alarm"
            rows.append({
                "series": short_name(name), "timestamp": t, "value": df.at[i, "value"], **out,
                "next_steps": " | ".join(out["next_steps"]),
                "sources": " ".join(s["id"] for s in out["sources"]),
                "in_labelled_window": bool(df.at[i, "in_window"]),  # added after triage, for scoring only
            })
            print(f"{short_name(name)} {t} -> {out['verdict']} ({out['confidence']}) {out['error']}")
        for totals, f in [(before, flags), (after, kept)]:
            for key, c in count_hits(df["timestamp"], f, load_windows(name)).items():
                totals[key] += c

    alerts = pd.DataFrame(rows)
    dismissed = alerts["verdict"] == "false_alarm"
    cost = alerts["cost_usd"].dropna()
    summary = pd.DataFrame([
        {"stage": "before triage", **before, **prf(before)},
        {"stage": "after triage", **after, **prf(after)},
    ])
    stats = {
        "alerts_triaged": len(alerts),
        "dismissed": int(dismissed.sum()),
        "dismissed_but_in_window": int((dismissed & alerts["in_labelled_window"]).sum()),
        "errors": int((alerts["error"] != "").sum()),
        "invalid_sources": int(alerts["invalid_sources"].sum()),
        "mean_seconds": round(alerts["seconds"].mean(), 2),
        "max_seconds": round(alerts["seconds"].max(), 2),
        "mean_input_tokens": round(alerts["input_tokens"].mean()),
        "mean_output_tokens": round(alerts["output_tokens"].mean()),
        "mean_cost_usd": round(cost.mean(), 5) if len(cost) else None,
        "total_cost_usd": round(cost.sum(), 4) if len(cost) else None,
        "model": alerts["model"].iloc[0] if len(alerts) else "",
        "prompt_version": alerts["prompt_version"].iloc[0] if len(alerts) else "",
    }
    RESULTS.mkdir(exist_ok=True)
    alerts.to_csv(RESULTS / f"triage_{which}.csv", index=False)
    summary.assign(**stats).to_csv(RESULTS / f"triage_summary_{which}.csv", index=False)
    print("\n" + summary.to_string(index=False))
    print("\n" + "\n".join(f"{k}: {v}" for k, v in stats.items()))
    return summary


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tuning")
