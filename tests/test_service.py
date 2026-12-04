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


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "series_names", lambda: {"fake": "fake.csv"})
    monkeypatch.setattr(service, "load_series", lambda name: _fake_df())
    return TestClient(service.app)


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
    with client.websocket_connect("/ws/fake?delay=0") as ws:
        messages = []
        with pytest.raises(WebSocketDisconnect):  # server closes when the replay ends
            while True:
                messages.append(ws.receive_json())
    assert messages[0]["type"] == "point"
    assert sum(m["type"] == "point" for m in messages) == 600
    assert any(m["type"] == "alert" for m in messages)


def test_unknown_series_is_rejected(client):
    with client.websocket_connect("/ws/nope") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 1008


def test_dashboard_and_series_list(client):
    assert "AlertSense live replay" in client.get("/").text
    assert client.get("/series").json() == ["fake"]
