"""Triage agent tests with the fake LLM client, so they run offline and free."""
import numpy as np
import pandas as pd

from llm import FakeClient
from triage import alert_context, search_query, triage_alert

DOCS = [{"id": "cron#1", "title": "crontab", "url": "u1", "text": "cron jobs run on a schedule"},
        {"id": "use#0", "title": "USE method", "url": "u2", "text": "check utilization, saturation, errors"}]


class FakeIndex:
    def __init__(self):
        self.queries = []

    def search(self, query, k=4):
        self.queries.append(query)
        return DOCS[:k]


def daily_spike_history(days=3):
    """CPU around 5% with a spike to 60% at 03:00 every day. Ends on the third day's spike."""
    ts = pd.date_range("2026-01-01", periods=days * 288, freq="5min")
    values = 5 + np.random.default_rng(0).normal(0, 0.2, len(ts))
    values[(ts.hour == 3) & (ts.minute == 0)] = 60
    df = pd.DataFrame({"timestamp": ts, "value": values})
    return df[df["timestamp"] <= pd.Timestamp("2026-01-03 03:00")].reset_index(drop=True)


GOOD = {"verdict": "false_alarm", "confidence": "high", "likely_cause": "Daily scheduled job.",
        "next_steps": ["Check crontab"], "sources": ["cron#1", "made_up#9"]}


def test_valid_answer_is_parsed_and_made_up_sources_dropped():
    out = triage_alert(daily_spike_history(), "ec2_cpu_utilization_x", FakeClient(GOOD), FakeIndex())
    assert out["error"] == ""
    assert out["verdict"] == "false_alarm"
    assert out["sources"] == [{"id": "cron#1", "title": "crontab", "url": "u1"}]
    assert out["invalid_sources"] == 1
    assert out["input_tokens"] > 0 and out["seconds"] >= 0
    assert out["keep"] is False


def test_broken_reply_keeps_the_alert():
    for bad in ["not json", {"verdict": "maybe"}]:
        out = triage_alert(daily_spike_history(), "ec2_cpu_utilization_x", FakeClient(bad), FakeIndex())
        assert out["verdict"] == "real_problem" and out["error"]
        assert out["keep"] is True  # an error never dismisses an alert


def test_agent_never_sees_labels():
    history = daily_spike_history()
    plain, labelled = FakeClient(GOOD), FakeClient(GOOD)
    triage_alert(history, "s", plain, FakeIndex())
    triage_alert(history.assign(in_window=True), "s", labelled, FakeIndex())
    assert plain.prompts == labelled.prompts
    assert "window" not in plain.prompts[0].lower()


def test_context_uses_same_time_on_earlier_days():
    history = daily_spike_history()
    c = alert_context(history)
    assert c["value"] == 60
    assert c["same_time_earlier_days"] == [60, 60]  # yesterday and the day before, both spiked at 03:00
    assert c["week_as_extreme"] == 2 and c["direction"] == "rise"
    assert "same time every day" in search_query("ec2_cpu_utilization_x", c)


def test_prompt_has_the_numbers_and_the_docs():
    client, index = FakeClient(GOOD), FakeIndex()
    triage_alert(daily_spike_history(), "rds_cpu_utilization_x", client, index)
    prompt = client.prompts[0]
    assert "CPU utilization (%) on an RDS database instance" in prompt
    assert "Value at alert: 60 (a rise" in prompt
    assert "[cron#1] crontab" in prompt


def test_drop_counts_points_at_or_below():
    history = daily_spike_history()
    history.loc[history.index[-1], "value"] = 1  # the alert point is now a drop from about 5
    c = alert_context(history)
    assert c["direction"] == "drop" and c["week_as_extreme"] == 0


def test_only_fairly_sure_real_problems_are_kept():
    for verdict, confidence, keep in [("real_problem", "high", True), ("real_problem", "medium", True),
                                      ("real_problem", "low", False), ("false_alarm", "high", False)]:
        answer = {**GOOD, "verdict": verdict, "confidence": confidence}
        out = triage_alert(daily_spike_history(), "s", FakeClient(answer), FakeIndex())
        assert out["keep"] is keep, (verdict, confidence)
