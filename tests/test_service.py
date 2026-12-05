"""Service tests on fake data, so they run without the downloaded NAB files."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import service


def _fake_df():
    values = np.random.default_rng(0).normal(10, 0.5, 600)
    values[500] = 40  # one obvious spike
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=600, freq="5min"), "value": values})
    df["in_window"] = df.index.isin(range(495, 505))
    return df


SEEN = []  # what the fake triage was given


def _fake_triage(history, series):
    SEEN.append(history)
    return {"verdict": "false_alarm", "confidence": "high", "likely_cause": "test", "next_steps": [],
            "sources": [], "error": "", "keep": False}


@pytest.fixture
def client(monkeypatch):
    SEEN.clear()
    monkeypatch.setattr(service, "series_names", lambda: {"fake": "fake.csv"})
    monkeypatch.setattr(service, "load_series", lambda name: _fake_df())
    monkeypatch.setattr(service, "triage", _fake_triage)
    return TestClient(service.app)


def _replay(client):
    with client.websocket_connect("/ws/fake?delay=0") as ws:
        messages = []
        with pytest.raises(WebSocketDisconnect):  # server closes when the replay ends
            while True:
                messages.append(ws.receive_json())
    return messages


def test_stream_has_every_point_and_flags_the_spike():
    messages = list(service.stream_messages(_fake_df()))
    assert sum(m["type"] == "point" for m in messages) == 600
    alerts = [m for m in messages if m["type"] == "alert"]
    spike_time = _fake_df()["timestamp"][500].isoformat()
    assert any(a["timestamp"] == spike_time and a["in_labelled_window"] for a in alerts)


def test_alert_comes_right_after_its_point():
    messages = list(service.stream_messages(_fake_df()))
    for i, m in enumerate(messages):
        if m["type"] == "alert":
            assert messages[i - 1] == {"type": "point", "timestamp": m["timestamp"], "value": m["value"]}


def test_websocket_replays_series(client):
    messages = _replay(client)
    assert messages[0]["type"] == "point"
    assert sum(m["type"] == "point" for m in messages) == 600
    assert any(m["type"] == "alert" for m in messages)


def test_every_alert_gets_one_triage_and_end_comes_last(client):
    messages = _replay(client)
    alerts = [m["timestamp"] for m in messages if m["type"] == "alert"]
    triaged = [m["timestamp"] for m in messages if m["type"] == "triage"]
    assert sorted(triaged) == sorted(alerts)
    for t in triaged:  # a verdict never arrives before its alert
        first = lambda kind: next(i for i, m in enumerate(messages) if m["type"] == kind and m["timestamp"] == t)
        assert first("alert") < first("triage")
    assert messages[-1] == {"type": "end"}


def test_triage_gets_only_the_past_and_no_labels(client):
    messages = _replay(client)
    alert = next(m for m in messages if m["type"] == "alert")
    history = SEEN[0]
    assert list(history.columns) == ["timestamp", "value"]
    assert history["timestamp"].iloc[-1].isoformat() == alert["timestamp"]


def test_missing_llm_gives_a_clear_message(monkeypatch):
    def no_llm():
        raise RuntimeError("No LLM set up")
    monkeypatch.setattr(service, "make_client", no_llm)
    out = service.triage(_fake_df()[["timestamp", "value"]], "fake")
    assert out["verdict"] is None and "triage unavailable: No LLM set up" in out["error"]


def test_unknown_series_is_rejected(client):
    with client.websocket_connect("/ws/nope") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 1008


def test_dashboard_and_series_list(client):
    page = client.get("/").text
    assert "AlertSense live replay" in page
    # Dashboard change: a clear message when the server is down, "replay finished" only after the end message.
    assert "Cannot reach the AlertSense server. Is it running?" in page
    assert 'msg.type === "end"' in page and "if (finished)" in page
    show_triage = page.split("function showTriage")[1].split("function draw")[0]
    assert "innerHTML" not in show_triage  # LLM text is only set with textContent
    assert client.get("/series").json() == ["fake"]


def test_demo_mode_uses_saved_verdicts_and_never_calls_an_llm(monkeypatch):
    def no_llm():
        raise AssertionError("demo mode must not call an LLM")
    monkeypatch.setattr(service, "DEMO", True)
    monkeypatch.setattr(service, "make_client", no_llm)
    saved = pd.read_csv(service.SAVED_TRIAGE, keep_default_na=False)
    assert len(service.saved_triage()) == len(saved) == 55  # every alert of the final run
    assert sum(t["keep"] for t in service.saved_triage().values()) == 9  # 9 kept, 46 dismissed (README)
    row = saved.iloc[0]  # ec2_24ae8d at 2014-02-18 03:20, dismissed, cites aws_ec2_metrics#2
    history = pd.DataFrame({"timestamp": [pd.Timestamp(row["timestamp"])], "value": [row["value"]]})
    out = service.triage(history, "ec2_cpu_utilization_24ae8d")
    assert out["verdict"] == row["verdict"] and out["keep"] is False and out["saved"]
    assert out["next_steps"] == row["next_steps"].split(" | ")
    assert [s["id"] for s in out["sources"]] == row["sources"].split()
    assert all(s["url"].startswith("https://") for s in out["sources"])
    # An alert the saved run did not triage (warm-up period) gets a note, not a made-up verdict.
    warmup = pd.DataFrame({"timestamp": [pd.Timestamp("2014-02-14 00:00")], "value": [1.0]})
    assert service.triage(warmup, "ec2_cpu_utilization_24ae8d") == service.NOT_TRIAGED


def test_mode_endpoint_and_https_websocket(client):
    assert client.get("/mode").json() == {"demo": service.DEMO}
    assert '"wss" : "ws"' in client.get("/").text  # the deployed site is HTTPS, so it needs wss://
