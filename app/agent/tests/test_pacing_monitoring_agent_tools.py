"""Regression tests for the N11 benchmark's additive orchestrator tools
(agents.run_pacing / detect_monitoring_anomalies / recommend_monitoring_
actions) and their persistence layer (specialists/pacing_monitoring_
store.py) — "ingest once, tools read the DB after", isolated per test via
the isolated_db fixture (conftest.py) so this never touches real data.
"""
from datetime import date

import pandas as pd
import pytest

from specialists import pacing_monitoring_store


def test_save_and_load_input_round_trips_dataframes_and_manual_rows():
    setup_df = pd.DataFrame([
        {"account": "Acme", "platform": "DV360", "start_date": "2026-01-01",
         "end_date": "2026-01-10", "total_budget": 1000.0},
    ])
    manual_rows = [{"account": "Manual Co", "start_date": date(2026, 1, 1),
                     "end_date": date(2026, 1, 10), "total_budget": 500.0}]
    pacing_monitoring_store.save_input("run-x", setup_df, None, date(2026, 1, 6), manual_rows)

    loaded = pacing_monitoring_store.load_input("run-x")
    assert loaded["setup_df"] is not None
    assert loaded["setup_df"].iloc[0]["account"] == "Acme"
    assert loaded["as_of"] == date(2026, 1, 6)
    assert loaded["manual_rows"][0]["account"] == "Manual Co"
    assert loaded["manual_rows"][0]["start_date"] == date(2026, 1, 1)


def test_load_input_returns_none_when_nothing_saved():
    assert pacing_monitoring_store.load_input("never-saved-run") is None


def test_save_and_load_output_round_trips():
    pacing_monitoring_store.save_output("run-y", "incidents", [{"account": "Acme", "severity": "High"}])
    assert pacing_monitoring_store.load_output("run-y", "incidents") == [{"account": "Acme", "severity": "High"}]
    assert pacing_monitoring_store.load_output("run-y", "pacing") is None


def test_run_pacing_tool_returns_a_clear_message_when_nothing_saved():
    from agents import run_pacing

    result = run_pacing("no-such-run")
    assert result["status"] == "no_data"


def test_run_pacing_tool_recomputes_from_saved_input():
    from agents import run_pacing

    setup_df = pd.DataFrame([
        {"account": "Acme", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    spend_df = pd.DataFrame([
        {"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    pacing_monitoring_store.save_input("run-z", setup_df, spend_df, date(2026, 1, 6), [])
    result = run_pacing("run-z")
    assert result["rows"][0]["account"] == "Acme"
    assert result["rows"][0]["status"] == "On Track"
    assert pacing_monitoring_store.load_output("run-z", "pacing") is not None


def test_detect_monitoring_anomalies_tool_returns_empty_when_nothing_saved():
    from agents import detect_monitoring_anomalies

    assert detect_monitoring_anomalies("no-such-run") == []


def test_detect_and_recommend_tools_work_together_from_saved_input():
    from agents import detect_monitoring_anomalies, recommend_monitoring_actions

    setup_df = pd.DataFrame([
        {"account": "Acme", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 31), "total_budget": 3100.0},
    ])
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    spend_df = pd.DataFrame(rows)
    pacing_monitoring_store.save_input("run-w", setup_df, spend_df, date(2026, 1, 20), [])

    incidents = detect_monitoring_anomalies("run-w")
    assert len(incidents) == 1
    assert incidents[0]["anomaly_type"] == "spend_spike"

    recs = recommend_monitoring_actions("run-w")
    assert len(recs) == 1
    assert "Acme" in recs[0]["proposed_change"]


def test_grounded_chat_context_includes_pacing_and_monitoring_when_saved():
    from specialists import grounded_chat

    setup_df = pd.DataFrame([
        {"account": "Acme", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    spend_df = pd.DataFrame([
        {"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    pacing_monitoring_store.save_input("pacing-agent", setup_df, spend_df, date(2026, 1, 6), [])
    from agents import run_pacing
    run_pacing("pacing-agent")

    context = grounded_chat.build_grounding_context()
    assert "PACING ROWS" in context
    assert "pacing::Acme::DV360" in context
