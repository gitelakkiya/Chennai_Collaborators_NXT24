"""Regression tests for idempotency (item 4) and the LLM-never-decides
guardrail (item 3): re-running the same ingestion/submission must never
duplicate queue items or audit entries, must never overwrite a human
decision, and the LLM must never be able to flip a pass/fail or change a
number anywhere in the approval queue / audit trail.
"""
import pytest

from specialists import provided_data, real_governance


# ---- Idempotency: approval queue ------------------------------------------

def test_resubmitting_same_proposal_does_not_duplicate_queue_item(fake_dynamo):
    proposal = {
        "queue_id": "qa::22::MP-row35", "run_id": "provided-files", "source": "QA",
        "line_item": "MP MP-row35", "finding": "Rule 22 fails", "evidence": "ev",
        "expected": "x", "actual": "y", "proposed_change": "fix it",
        "expected_impact": "impact", "risk_tier": "Standard", "risk_reason": "r",
    }
    first = real_governance.submit_for_approval(proposal)
    second = real_governance.submit_for_approval(proposal)

    assert first["status"] == "queued"
    assert second["status"] == "already_queued"
    assert len(fake_dynamo.Table(real_governance.APPROVAL_TABLE).items) == 1


def test_resubmitting_after_ingestion_rerun_does_not_duplicate(fake_dynamo):
    provided_data.ingest_provided_files()
    first = real_governance.submit_all_proposals(actor="copilot")

    # Re-run ingestion + submission exactly as a human re-clicking "Run full
    # review" would — must not add duplicate queue items.
    provided_data.ingest_provided_files()
    second = real_governance.submit_all_proposals(actor="copilot")

    assert first["newly_queued"] == 1  # the 1 known QA fail (rule 48, MP-row35)
    assert second["newly_queued"] == 0
    assert second["already_queued"] == first["total"]
    assert len(real_governance.list_queue()) == first["total"]


# ---- Idempotency: human decisions are never overwritten --------------------

def test_human_decision_survives_a_resubmit(fake_dynamo):
    provided_data.ingest_provided_files()
    real_governance.submit_all_proposals(actor="copilot")
    queue = real_governance.list_queue()
    target = queue[0]["queue_id"]

    decided = real_governance.decide(target, approve=True, reason="Looks fine, approving.")
    assert decided["status"] == "ok"

    # Re-run submission: must not touch the already-decided item.
    real_governance.submit_all_proposals(actor="copilot")
    item = real_governance.list_queue()
    decided_item = next(i for i in item if i["queue_id"] == target)
    assert decided_item["status"] == real_governance.STATUS_APPROVED
    assert decided_item["reason"] == "Looks fine, approving."


def test_decide_requires_a_reason():
    result = real_governance.decide("some::id", approve=True, reason="   ")
    assert result["status"] == "error"


# ---- Idempotency: audit log is append-only ---------------------------------

def test_every_decision_appends_a_new_audit_entry_never_mutates(fake_dynamo):
    provided_data.ingest_provided_files()
    real_governance.submit_all_proposals(actor="copilot")
    queue_id = real_governance.list_queue()[0]["queue_id"]

    before = len(real_governance.list_audit_log())
    real_governance.decide(queue_id, approve=True, reason="first decision")
    after_first = len(real_governance.list_audit_log())
    # A second decide() call on the same item (e.g. a reviewer changing their
    # mind) must append another entry, not edit the first one away.
    real_governance.decide(queue_id, approve=False, reason="changed my mind")
    after_second = len(real_governance.list_audit_log())

    assert after_first == before + 1
    assert after_second == before + 2
    reasons = [e["reason"] for e in real_governance.list_audit_log() if e["finding_id"] == queue_id]
    assert "first decision" in reasons
    assert "changed my mind" in reasons


# ---- Guardrail: LLM never decides pass/fail or changes a number ------------

def test_recommend_action_only_returns_text_fields_never_numbers_or_status(monkeypatch):
    from specialists import synthetic_monitoring

    class _FakeAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return '{"likely_cause": "a fake cause", "recommended_action": "a fake action"}'

    monkeypatch.setattr("strands.Agent", _FakeAgent)
    finding = {
        "io_id": "123", "anomaly_type": "spend_spike", "description": "desc",
        "count": 2, "first_seen": "2026-01-01", "last_seen": "2026-01-02",
        "evidence_days": [{"date": "2026-01-01", "spend": 100.0}],
    }
    result = synthetic_monitoring.recommend_action(finding)
    # Only likely_cause/recommended_action/generated_by may come from the
    # model — nothing that represents a pass/fail decision or a number.
    assert set(result.keys()) <= {"likely_cause", "recommended_action", "generated_by"}
    for forbidden in ("status", "pacing_ratio", "planned_budget", "spend", "pass", "fail"):
        assert forbidden not in result


def test_recommend_action_falls_back_deterministically_when_model_raises(monkeypatch):
    from specialists import synthetic_monitoring

    class _BoomAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            raise RuntimeError("simulated throttle")

    monkeypatch.setattr("strands.Agent", _BoomAgent)
    finding = {
        "io_id": "123", "anomaly_type": "spend_spike", "description": "desc",
        "count": 2, "first_seen": "2026-01-01", "last_seen": "2026-01-02",
        "evidence_days": [{"date": "2026-01-01", "spend": 100.0}],
    }
    result = synthetic_monitoring.recommend_action(finding)
    assert result["likely_cause"]
    assert result["recommended_action"]


def test_recommend_action_rejects_malformed_model_output(monkeypatch):
    """If the model returns non-JSON or an unexpected shape, the deterministic
    fallback must be used instead of propagating garbage into the queue."""
    from specialists import synthetic_monitoring

    class _GarbageAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return "not json at all, just prose explaining things"

    monkeypatch.setattr("strands.Agent", _GarbageAgent)
    finding = {
        "io_id": "123", "anomaly_type": "underdelivery", "description": "desc",
        "count": 2, "first_seen": "2026-01-01", "last_seen": "2026-01-02",
        "evidence_days": [{"date": "2026-01-01", "spend": 100.0}],
    }
    result = synthetic_monitoring.recommend_action(finding)
    assert result["likely_cause"]
    assert result["recommended_action"]
    assert "not json at all" not in result["likely_cause"]
