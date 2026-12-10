"""Regression tests for item 2 (failure handling) and item 5 (reset demo):
DynamoDB outages must queue writes locally and warn (never crash/lose data),
and the reset-demo button must clear state while recording the reset itself.
"""
import pytest

from specialists import real_governance


class _BrokenDynamoTable:
    """Table-level operations always raise — ensure_tables() itself (listing/
    creating tables) still works, matching a real outage where the control
    plane is fine but reads/writes to existing tables time out/throttle."""

    def get_item(self, Key):
        raise RuntimeError("simulated DynamoDB outage")

    def put_item(self, Item):
        raise RuntimeError("simulated DynamoDB outage")

    def update_item(self, **kwargs):
        raise RuntimeError("simulated DynamoDB outage")

    def scan(self):
        raise RuntimeError("simulated DynamoDB outage")

    def delete_item(self, Key):
        raise RuntimeError("simulated DynamoDB outage")


class _BrokenDynamoResource:
    def __init__(self):
        self._table_names = {real_governance.APPROVAL_TABLE, real_governance.AUDIT_TABLE}
        self.tables = self._TablesProxy(self)
        self.meta = self._MetaProxy()

    def Table(self, name):
        return _BrokenDynamoTable()

    class _TablesProxy:
        def __init__(self, parent):
            self._parent = parent

        def all(self):
            return [type("T", (), {"name": n})() for n in self._parent._table_names]

    class _MetaProxy:
        def __init__(self):
            self.client = self._Client()

        class _Client:
            def create_table(self, **kwargs):
                pass

            def get_waiter(self, name):
                return type("W", (), {"wait": lambda self, **kw: None})()


@pytest.fixture
def broken_dynamo(monkeypatch):
    monkeypatch.setattr(real_governance, "_dynamodb", lambda: _BrokenDynamoResource())


def test_submit_for_approval_queues_locally_when_dynamo_down(broken_dynamo):
    proposal = {
        "queue_id": "qa::1::MP-row1", "run_id": "provided-files", "source": "QA",
        "line_item": "MP MP-row1", "finding": "Rule 1 fails", "evidence": "ev",
        "expected": "x", "actual": "y", "proposed_change": "fix it",
        "expected_impact": "impact", "risk_tier": "Standard", "risk_reason": "r",
    }
    result = real_governance.submit_for_approval(proposal)
    assert result["status"] == "queued_locally"
    assert "warning" in result

    pending = real_governance.list_pending_writes()
    assert len(pending) == 1
    assert pending[0]["table_name"] == real_governance.APPROVAL_TABLE


def test_decide_queues_locally_when_dynamo_down_and_never_loses_the_decision(broken_dynamo):
    result = real_governance.decide("qa::1::MP-row1", approve=True, reason="approving despite outage")
    assert result["status"] == "queued_locally"
    assert "NOT been lost" in result["warning"]

    pending = real_governance.list_pending_writes()
    assert len(pending) == 1
    assert pending[0]["operation"] == "update_item"


def test_flush_pending_writes_syncs_once_dynamo_recovers(fake_dynamo, monkeypatch):
    """Simulate: outage happens (queue locally) -> DynamoDB recovers -> flush."""
    real_dynamo = lambda: fake_dynamo
    monkeypatch.setattr(real_governance, "_dynamodb", lambda: _BrokenDynamoResource())
    proposal = {
        "queue_id": "qa::1::MP-row1", "run_id": "provided-files", "source": "QA",
        "line_item": "MP MP-row1", "finding": "Rule 1 fails", "evidence": "ev",
        "expected": "x", "actual": "y", "proposed_change": "fix it",
        "expected_impact": "impact", "risk_tier": "Standard", "risk_reason": "r",
    }
    real_governance.submit_for_approval(proposal)
    assert len(real_governance.list_pending_writes()) == 1

    # DynamoDB is back.
    monkeypatch.setattr(real_governance, "_dynamodb", real_dynamo)
    flush_result = real_governance.flush_pending_writes()
    assert flush_result["flushed"] == 1
    assert flush_result["still_pending"] == 0
    assert real_governance.list_pending_writes() == []
    assert len(fake_dynamo.Table(real_governance.APPROVAL_TABLE).items) == 1


def test_log_audit_never_raises_when_dynamo_down(broken_dynamo):
    # _log_audit is called internally by submit_for_approval/decide, but call
    # it directly too to confirm it never propagates a DynamoDB exception.
    real_governance._log_audit("tester", "n/a", "x", "ev", "action", "decision")
    pending = real_governance.list_pending_writes()
    assert any(p["table_name"] == real_governance.AUDIT_TABLE for p in pending)


# ---- Reset demo (item 5) ---------------------------------------------------

def test_reset_demo_clears_queue_and_audit_and_records_itself(fake_dynamo):
    from specialists import provided_data

    provided_data.ingest_provided_files()
    real_governance.submit_all_proposals(actor="copilot")
    assert len(real_governance.list_queue()) > 0
    assert len(real_governance.list_audit_log()) > 0

    result = real_governance.reset_demo(actor="demo host")
    assert result["status"] == "ok"
    assert result["cleared_queue_items"] > 0

    assert real_governance.list_queue() == []
    audit = real_governance.list_audit_log()
    assert len(audit) == 1  # only the reset's own entry survives
    assert audit[0]["decision"] == "reset_demo"
    assert audit[0]["actor"] == "demo host"


def test_reset_demo_on_empty_state_still_records_the_reset(fake_dynamo):
    result = real_governance.reset_demo(actor="demo host")
    assert result["status"] == "ok"
    assert result["cleared_queue_items"] == 0
    audit = real_governance.list_audit_log()
    assert len(audit) == 1
    assert audit[0]["decision"] == "reset_demo"
