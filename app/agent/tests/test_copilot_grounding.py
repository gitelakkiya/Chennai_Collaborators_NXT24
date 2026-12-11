"""Regression tests for the Copilot grounding fix: a compact, run-scoped
context built on the caller's side (specialists/grounded_chat.py), sent to
both AgentCore and the local fallback so neither answers from an empty
remote DuckDB; a deterministic-first "summarise today" with a time-capped
Haiku polish; and main.py's context-carrying short-circuit that bypasses
the general tool-calling orchestrator (and so can never leak an internal
tool name) for a Copilot chat request.
"""
import time
from datetime import date

import pandas as pd
import pytest

from specialists import grounded_chat, pacing_monitoring_store


def _insert_qa_finding(run_id="provided-files", status="fail", rule_id=1, mp_row_id="MP-1"):
    from db import get_conn

    conn = get_conn()
    conn.execute(
        "INSERT INTO provided_qa_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [rule_id, "line", f"rule {rule_id} description", status, "expected-x", "actual-y",
         "evidence-z", "Agreed rule", "high", "fix-it", "unlocked by nothing", mp_row_id,
         "IO-1", 0.9, run_id],
    )
    conn.close()


def _save_pacing_and_incidents(run_id="pacing-agent"):
    """Setup + a 9-day spend history with a spike on days 8-9 — the same
    fixture shape test_pacing_monitoring_agent_tools.py uses — so pacing
    rows AND a monitoring incident (with money_at_risk) both exist."""
    from agents import detect_monitoring_anomalies, run_pacing

    setup_df = pd.DataFrame([
        {"account": "Acme", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 31), "total_budget": 3100.0},
    ])
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    spend_df = pd.DataFrame(rows)
    pacing_monitoring_store.save_input(run_id, setup_df, spend_df, date(2026, 1, 20), [])
    run_pacing(run_id)
    return detect_monitoring_anomalies(run_id)


# ---- has_any_loaded_data / NO_DATA_MESSAGE --------------------------------

def test_has_any_loaded_data_false_when_nothing_loaded(fake_dynamo):
    assert grounded_chat.has_any_loaded_data("provided-files") is False


def test_has_any_loaded_data_true_once_a_qa_fail_exists(fake_dynamo):
    _insert_qa_finding()
    assert grounded_chat.has_any_loaded_data("provided-files") is True


def test_has_any_loaded_data_true_once_pacing_and_incidents_exist(fake_dynamo):
    _save_pacing_and_incidents()
    assert grounded_chat.has_any_loaded_data("provided-files") is True


# ---- build_active_context -------------------------------------------------

def test_active_context_includes_qa_fails_with_ids_and_excludes_passes(fake_dynamo):
    _insert_qa_finding(status="fail", rule_id=1, mp_row_id="MP-1")
    _insert_qa_finding(status="pass", rule_id=2, mp_row_id="MP-2")
    context = grounded_chat.build_active_context("provided-files")
    assert "qa::1::MP-1" in context
    assert "QA FAILS" in context
    # The pass-only rule's own row must not appear as a fail line.
    assert "qa::2::MP-2" not in context


def test_active_context_summarizes_data_gaps_not_a_full_per_line_list(fake_dynamo):
    _insert_qa_finding(status="cant_check", rule_id=5, mp_row_id="MP-10")
    _insert_qa_finding(status="cant_check", rule_id=5, mp_row_id="MP-11")
    context = grounded_chat.build_active_context("provided-files")
    assert "QA DATA GAPS" in context
    assert "rule 5" in context
    assert "2 line(s) can't be checked" in context
    # A summary, not one line per mp_row_id.
    assert "MP-10" not in context and "MP-11" not in context


def test_active_context_says_none_loaded_when_qa_run_is_empty(fake_dynamo):
    context = grounded_chat.build_active_context("provided-files")
    assert "no fails or data gaps loaded" in context
    assert "PACING & MONITORING: none loaded" in context


def test_active_context_includes_pacing_rows_and_incidents_with_ids(fake_dynamo):
    _save_pacing_and_incidents()
    context = grounded_chat.build_active_context("provided-files")
    assert "pacing::Acme::DV360" in context
    assert "monagent::spend_spike::Acme::DV360::2026-01-08" in context
    assert "money_at_risk=" in context


def test_active_context_includes_queue_and_last_audit_entries(fake_dynamo):
    from specialists import real_governance

    _save_pacing_and_incidents()
    recs = [{"account": "Acme", "platform": "DV360", "anomaly_type": "spend_spike",
             "finding": "spend spike detected", "evidence": [{"date": "2026-01-08"}],
             "expected": "~100/day", "actual": "400/day",
             "proposed_change": "Cap spend for Acme", "expected_impact": "money at risk 600"}]
    real_governance.submit_monitoring_agent_proposals("pacing-agent", recs)
    queue = real_governance.list_queue(run_id="pacing-agent")
    real_governance.decide(queue[0]["queue_id"], True, "confirmed")

    context = grounded_chat.build_active_context("provided-files")
    assert "APPROVAL QUEUE" in context
    assert f"queue_id: {queue[0]['queue_id']}" in context
    assert "AUDIT LOG (last 20" in context
    assert "audit_id:" in context


def test_active_context_is_capped_in_size(monkeypatch, fake_dynamo):
    monkeypatch.setattr(grounded_chat, "MAX_CONTEXT_CHARS", 200)
    for i in range(50):
        _insert_qa_finding(status="fail", rule_id=i, mp_row_id=f"MP-{i}")
    context = grounded_chat.build_active_context("provided-files")
    assert len(context) <= 200 + len("\n...(truncated)")
    assert context.endswith("...(truncated)")


# ---- grounded_lookup / grounded_reasoning use a given context verbatim ---

class _CapturingAgent:
    last_prompt = None

    def __init__(self, *a, **k):
        pass

    def __call__(self, prompt, *a, **k):
        _CapturingAgent.last_prompt = prompt
        return "stubbed answer"


def test_grounded_reasoning_uses_the_given_context_without_rebuilding_it(monkeypatch):
    import strands

    monkeypatch.setattr(strands, "Agent", _CapturingAgent)
    grounded_chat.grounded_reasoning("Which campaigns are overpacing?", context="MARKER-CONTEXT-XYZ")
    assert "MARKER-CONTEXT-XYZ" in _CapturingAgent.last_prompt
    assert "Which campaigns are overpacing?" in _CapturingAgent.last_prompt


def test_grounded_lookup_uses_the_given_context_without_rebuilding_it(monkeypatch):
    import strands

    monkeypatch.setattr(strands, "Agent", _CapturingAgent)
    grounded_chat.grounded_lookup("What needs my approval?", context="MARKER-CONTEXT-ABC")
    assert "MARKER-CONTEXT-ABC" in _CapturingAgent.last_prompt


# ---- _money_at_risk never raises on malformed expected_impact -------------

@pytest.mark.parametrize("expected_impact", ["", ",", ".", "abc", None])
def test_money_at_risk_returns_zero_instead_of_raising(expected_impact):
    assert grounded_chat._money_at_risk({"expected_impact": expected_impact}) == 0.0


def test_money_at_risk_parses_a_well_formed_amount():
    assert grounded_chat._money_at_risk({"expected_impact": "€1,234.50"}) == 1234.50


def test_money_at_risk_handles_a_missing_item_without_raising():
    assert grounded_chat._money_at_risk(None) == 0.0
    assert grounded_chat._money_at_risk({}) == 0.0


# ---- deterministic summary + time-capped Haiku polish ---------------------

def test_deterministic_summary_has_counts_and_top_issue_by_money_at_risk(fake_dynamo):
    _save_pacing_and_incidents()
    summary = grounded_chat.build_deterministic_summary("provided-files")
    assert "1 incident(s)" in summary
    assert "High 1" in summary
    assert "Acme" in summary
    assert "monagent::spend_spike::Acme::DV360::2026-01-08" in summary


def test_summarize_for_manager_falls_back_to_deterministic_when_model_fails(monkeypatch, fake_dynamo):
    import strands

    class _RaisingAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            raise RuntimeError("Bedrock throttled")

    monkeypatch.setattr(strands, "Agent", _RaisingAgent)
    _save_pacing_and_incidents()
    deterministic = grounded_chat.build_deterministic_summary("provided-files")

    text, path = grounded_chat.summarize_for_manager("provided-files", timeout_s=5)
    assert text == deterministic
    assert "polish unavailable" in path


def test_summarize_for_manager_returns_promptly_on_timeout_instead_of_hanging(monkeypatch, fake_dynamo):
    import strands

    class _SlowAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            time.sleep(5)
            return "too slow"

    monkeypatch.setattr(strands, "Agent", _SlowAgent)
    started = time.monotonic()
    text, path = grounded_chat.summarize_for_manager("provided-files", timeout_s=0.3)
    elapsed = time.monotonic() - started
    assert elapsed < 3, "summarize_for_manager must honor its own timeout, not the slow call's duration"
    assert "polish unavailable" in path
    assert text == grounded_chat.build_deterministic_summary("provided-files")


def test_summarize_for_manager_uses_the_polished_text_on_success(monkeypatch, fake_dynamo):
    import strands

    monkeypatch.setattr(strands, "Agent", _CapturingAgent)
    text, path = grounded_chat.summarize_for_manager("provided-files", timeout_s=5)
    assert text == "stubbed answer"
    assert path == "deterministic summary, Haiku-polished"


# ---- main.py's context-carrying short-circuit ------------------------------

def test_grounded_chat_response_returns_none_without_a_context_field():
    from main import grounded_chat_response

    assert grounded_chat_response({"prompt": "hello"}, "hello") is None
    assert grounded_chat_response({"messages": []}, []) is None


def test_grounded_chat_response_bypasses_the_orchestrator_when_context_given(monkeypatch):
    from main import grounded_chat_response

    captured = {}

    def _fake_reasoning(question, context):
        captured["question"] = question
        captured["context"] = context
        return "grounded answer citing (qa::1::MP-1)"

    monkeypatch.setattr(grounded_chat, "grounded_reasoning", _fake_reasoning)
    result = grounded_chat_response({"prompt": "What failed?", "context": "CTX-123"}, "What failed?")
    assert result == "grounded answer citing (qa::1::MP-1)"
    assert captured == {"question": "What failed?", "context": "CTX-123"}


def test_grounded_chat_response_routes_lookup_mode_to_grounded_lookup(monkeypatch):
    from main import grounded_chat_response

    monkeypatch.setattr(grounded_chat, "grounded_lookup", lambda q, context: f"lookup:{q}:{context}")
    monkeypatch.setattr(grounded_chat, "grounded_reasoning", lambda q, context: f"reasoning:{q}:{context}")
    result = grounded_chat_response({"prompt": "status?", "context": "CTX", "mode": "lookup"}, "status?")
    assert result == "lookup:status?:CTX"


# ---- agentcore_client wiring: context forwarded, clean fallback contract --

def test_invoke_orchestrator_falls_back_to_local_callable_on_agentcore_failure(monkeypatch):
    import agentcore_client

    def _raise(*a, **k):
        raise RuntimeError("no deployed runtime in this test env")

    monkeypatch.setattr(agentcore_client, "invoke_agentcore", _raise)
    text, path = agentcore_client.invoke_orchestrator(
        "a question", lambda: "local grounded answer", context="some-context")
    assert text == "local grounded answer"
    assert path == agentcore_client.PATH_LOCAL


def test_invoke_orchestrator_forwards_context_and_mode_to_agentcore(monkeypatch):
    import agentcore_client

    captured = {}

    def _fake_invoke_agentcore(prompt, session_id=None, context=None, mode=None):
        captured.update(prompt=prompt, session_id=session_id, context=context, mode=mode)
        return "remote grounded answer"

    monkeypatch.setattr(agentcore_client, "invoke_agentcore", _fake_invoke_agentcore)
    text, path = agentcore_client.invoke_orchestrator(
        "a question", lambda: pytest.fail("local fallback must not run when AgentCore succeeds"),
        session_id="sess-1", context="the-context", mode="reasoning")
    assert text == "remote grounded answer"
    assert path == agentcore_client.PATH_AGENTCORE
    assert captured == {"prompt": "a question", "session_id": "sess-1",
                         "context": "the-context", "mode": "reasoning"}


def test_invoke_agentcore_payload_includes_context_and_mode(monkeypatch):
    import json

    import agentcore_client

    monkeypatch.setattr(agentcore_client, "get_agent_runtime_arn", lambda: "arn:fake:runtime")

    captured = {}

    class _FakeStream:
        def read(self):
            return json.dumps({"result": "ok"}).encode("utf-8")

    class _FakeBedrockAgentCoreClient:
        def invoke_agent_runtime(self, **kwargs):
            captured["payload"] = json.loads(kwargs["payload"])
            return {"response": _FakeStream()}

    monkeypatch.setattr(agentcore_client.boto3, "client", lambda *a, **k: _FakeBedrockAgentCoreClient())

    agentcore_client.invoke_agentcore("a question", session_id="s" * 40, context="the-context", mode="lookup")
    assert captured["payload"] == {"prompt": "a question", "context": "the-context", "mode": "lookup"}
