"""Live replay service: streams a CPU series point by point over a WebSocket, with alerts.

Run from the project root:  python -m uvicorn service:app --app-dir src
Then open http://127.0.0.1:8000

Public demo mode (ALERTSENSE_DEMO=1, set in the Dockerfile): no LLM is called and no key is needed.
Each alert shows the verdict saved by the final run (python src/run_triage.py cpu).
"""
import asyncio
import os
from functools import cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse

from detectors import iforest_past_flags
from fetch_docs import read_sources
from llm import make_client
from metrics import alert_times
from nab import cpu_series_names, load_series, short_name
from triage import triage_alert

DETECTOR = "isolation_forest_past_only_tuned"  # best live detector in results/detectors_summary.csv
DEMO = os.environ.get("ALERTSENSE_DEMO") == "1"
SAVED_TRIAGE = Path("results/triage/cpu_claude-sonnet-5-5_v2.csv")  # final run, frozen setup
NOT_TRIAGED = {"verdict": None, "note": "Not triaged: alerts in the warm-up period (first 15% of the series) "
                                        "are not scored, so the saved run skipped them."}
app = FastAPI(title="AlertSense")


def series_names() -> dict[str, str]:
    """Short name (like 'ec2_24ae8d') -> NAB file name."""
    return {short_name(n): n for n in cpu_series_names()}


def stream_messages(df: pd.DataFrame):
    """Yield one 'point' message per row, plus an 'alert' message when a new alert starts.

    The flags are worked out up front for speed. That gives the same flags as computing them live,
    because the detector only uses the past (checked in tests/test_no_future.py).
    """
    flags = iforest_past_flags(df["value"], contamination=0.001)
    alert_starts = set(alert_times(df["timestamp"], flags))
    for ts, value, in_window in zip(df["timestamp"], df["value"], df["in_window"]):
        point = {"timestamp": ts.isoformat(), "value": float(value)}
        yield {"type": "point", **point}
        if ts in alert_starts:
            # in_labelled_window is NAB's ground truth, shown so the demo can tell real from false alarms.
            yield {"type": "alert", **point, "detector": DETECTOR, "in_labelled_window": bool(in_window)}


@cache
def _triager():
    """LLM client and doc index, made once. Not cached if it fails, so fixing .env works without a restart."""
    from rag import DocIndex  # needs faiss, which the demo container does not install
    return make_client(), DocIndex.load()


@cache
def saved_triage() -> dict:
    """(short series name, timestamp text) -> the triage result saved by the final run, in the live format."""
    docs = {s["id"]: s for s in read_sources()}
    saved = {}
    for row in pd.read_csv(SAVED_TRIAGE, keep_default_na=False).to_dict("records"):
        sources = [{"id": c, "title": docs[c.split("#")[0]]["title"], "url": docs[c.split("#")[0]]["url"]}
                   for c in row["sources"].split()]
        saved[(row["series"], row["timestamp"])] = {
            "verdict": row["verdict"] or None, "confidence": row["confidence"], "likely_cause": row["likely_cause"],
            "next_steps": row["next_steps"].split(" | ") if row["next_steps"] else [], "sources": sources,
            "error": row["error"], "keep": str(row["keep"]) == "True", "model": row["model"], "saved": True,
        }
    return saved


def triage(history: pd.DataFrame, series: str) -> dict:
    """Triage one alert. If no LLM is set up, say so instead of crashing the replay."""
    if DEMO:
        return saved_triage().get((short_name(series), str(history["timestamp"].iloc[-1])), NOT_TRIAGED)
    try:
        client, index = _triager()
    except Exception as e:
        return {"verdict": None, "error": f"triage unavailable: {e}"}
    return triage_alert(history, series, client, index)


async def _triage_message(history: pd.DataFrame, series: str, timestamp: str) -> dict:
    result = await asyncio.to_thread(triage, history, series)  # in a thread so the replay keeps streaming
    return {"type": "triage", "timestamp": timestamp, **result}


@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).parent / "dashboard.html")


@app.get("/mode")
def mode() -> dict:
    return {"demo": DEMO}


@app.get("/series")
def list_series() -> list[str]:
    return sorted(series_names())


@app.websocket("/ws/{series}")
async def replay(ws: WebSocket, series: str, delay: float = 0.02):
    """Replay one series. `delay` is seconds between points (0.02 plays 14 days in about 80 seconds)."""
    await ws.accept()
    names = series_names()
    if series not in names:
        await ws.close(code=1008, reason=f"unknown series: {series}")
        return
    df = load_series(names[series])
    pending = []  # triage still running, one task per alert

    async def send_finished(wait: bool = False):
        for task in [t for t in pending if wait or t.done()]:
            pending.remove(task)
            await ws.send_json(await task)

    for message in stream_messages(df):
        await ws.send_json(message)
        if message["type"] == "alert":
            # The agent gets only timestamp and value up to the alert point: no future, no labels.
            history = df.loc[df["timestamp"] <= pd.Timestamp(message["timestamp"]), ["timestamp", "value"]]
            pending.append(asyncio.create_task(_triage_message(history, Path(names[series]).stem, message["timestamp"])))
        else:
            await send_finished()
            await asyncio.sleep(delay)
    await send_finished(wait=True)
    await ws.send_json({"type": "end"})  # lets the page tell "replay finished" from "server stopped"
    await ws.close()
