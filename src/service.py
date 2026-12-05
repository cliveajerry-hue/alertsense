"""Live replay service: streams a CPU series point by point over a WebSocket, with alerts.

Run from the project root:  python -m uvicorn service:app --app-dir src
Then open http://127.0.0.1:8000
"""
import asyncio
from functools import cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse

from detectors import iforest_past_flags
from llm import make_client
from metrics import alert_times
from nab import cpu_series_names, load_series, short_name
from rag import DocIndex
from triage import triage_alert

DETECTOR = "isolation_forest_past_only_tuned"  # best live detector in results/detectors_summary.csv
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
    return make_client(), DocIndex.load()


def triage(history: pd.DataFrame, series: str) -> dict:
    """Triage one alert. If no LLM is set up, say so instead of crashing the replay."""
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
