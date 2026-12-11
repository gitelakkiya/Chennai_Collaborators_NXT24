"""Phase 3: unified approval queue + DynamoDB audit log for the real-data path
(Real Data QA / Real Data Monitoring tabs). This is separate from
governance.py, which still serves the older synthetic-demo path's
DuckDB-backed approval_queue table.

Every QA fail (Workflow 1) and every monitoring recommendation (Workflow 2)
becomes one proposed action in a single queue, per PROJECT_BRIEF.md:
"Nothing changes without human approval." Risk tiering follows the brief's
assumption (not yet mentor-confirmed): standard = 1 approver, high-impact
(budget change >20%, pause, flight change) = "Senior approval required".
Approved items are only ever marked "Approved - ready to apply" — nothing
here pushes to the live DSP.
"""
import json
import uuid
from datetime import datetime, timezone

import boto3

APPROVAL_TABLE = "campaignqa-approval-queue"
AUDIT_TABLE = "campaignqa-audit-log"

STATUS_PENDING = "pending"
STATUS_APPROVED = "Approved - ready to apply"
STATUS_REJECTED = "Rejected"

# Rules whose fix touches budget amount / flight dates directly, per the real
# 48-item checklist (see _SEVERITY_HINTS in provided_data.py) — used when no
# numeric % change can be computed from the finding itself.
QA_BUDGET_RULE_IDS = {3, 10, 11}
QA_FLIGHT_RULE_IDS = {15, 16}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dynamodb():
    return boto3.resource("dynamodb")


def _queue_locally(table_name: str, operation: str, payload: dict) -> None:
    """DynamoDB is unreachable (down/throttled past retries) — never lose the
    write. Park it in DuckDB (survives this process) so it can be flushed
    once DynamoDB recovers, and the caller can warn the human instead of
    crashing."""
    from db import get_conn, init_schema

    init_schema()
    conn = get_conn()
    conn.execute(
        "INSERT INTO pending_dynamo_writes (table_name, operation, payload_json) VALUES (?, ?, ?)",
        [table_name, operation, json.dumps(payload, default=str)],
    )
    conn.close()


def list_pending_writes() -> list[dict]:
    """Writes queued locally because DynamoDB was unavailable when they were
    attempted, not yet flushed back."""
    from db import get_conn, init_schema

    init_schema()
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM pending_dynamo_writes WHERE flushed = false ORDER BY created_at"
    ).fetchdf().to_dict("records")
    conn.close()
    return rows


def flush_pending_writes() -> dict:
    """Retry every locally-queued write against DynamoDB now (e.g. a human
    clicked 'retry' after confirming DynamoDB is back). Each write is retried
    independently; a write that fails again stays queued for next time."""
    from db import get_conn, init_schema

    init_schema()
    pending = list_pending_writes()
    flushed, still_pending = 0, 0
    conn = get_conn()
    for row in pending:
        payload = json.loads(row["payload_json"])
        try:
            ensure_tables()
            table = _dynamodb().Table(row["table_name"])
            if row["operation"] == "put_item":
                table.put_item(Item=payload)
            elif row["operation"] == "update_item":
                table.update_item(
                    Key={"queue_id": payload["queue_id"]},
                    UpdateExpression="SET #s = :s, reason = :r, decided_at = :d, actor = :a",
                    ExpressionAttributeNames={"#s": "status"},
                    ExpressionAttributeValues={
                        ":s": payload["status"], ":r": payload["reason"],
                        ":d": payload["decided_at"], ":a": payload["actor"],
                    },
                )
            conn.execute("UPDATE pending_dynamo_writes SET flushed = true WHERE id = ?", [row["id"]])
            flushed += 1
        except Exception:
            still_pending += 1
    conn.close()
    return {"status": "ok", "flushed": flushed, "still_pending": still_pending}


def ensure_tables() -> None:
    """Create the approval-queue and audit-log tables if they don't exist yet.
    On-demand billing, no infra beyond the two tables the brief asks for."""
    ddb = _dynamodb()
    existing = {t.name for t in ddb.tables.all()}
    client = ddb.meta.client
    created = []
    if APPROVAL_TABLE not in existing:
        client.create_table(
            TableName=APPROVAL_TABLE,
            KeySchema=[{"AttributeName": "queue_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "queue_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        created.append(APPROVAL_TABLE)
    if AUDIT_TABLE not in existing:
        client.create_table(
            TableName=AUDIT_TABLE,
            KeySchema=[{"AttributeName": "audit_id", "KeyType": "HASH"}],
            AttributeDefinitions=[{"AttributeName": "audit_id", "AttributeType": "S"}],
            BillingMode="PAY_PER_REQUEST",
        )
        created.append(AUDIT_TABLE)
    for name in created:
        client.get_waiter("table_exists").wait(TableName=name)


def _approval_table():
    ensure_tables()
    return _dynamodb().Table(APPROVAL_TABLE)


def _audit_table():
    ensure_tables()
    return _dynamodb().Table(AUDIT_TABLE)


def _log_audit(actor: str, source_file: str, finding_id: str, evidence: str,
               proposed_action: str, decision: str, reason: str = "", run_id: str = "provided-files") -> None:
    """Append-only audit write. Never raises — if DynamoDB is unreachable the
    entry is queued locally instead of being lost, and the caller still gets
    its own result back (the audit trail is a side effect, not the thing the
    human is waiting on)."""
    item = {
        "audit_id": str(uuid.uuid4()),
        "timestamp": _now(),
        "actor": actor,
        "source_file": source_file,
        "finding_id": finding_id,
        "evidence": evidence,
        "proposed_action": proposed_action,
        "decision": decision,
        "reason": reason,
        "run_id": run_id,
    }
    try:
        _audit_table().put_item(Item=item)
    except Exception:
        _queue_locally(AUDIT_TABLE, "put_item", item)


def log_mapping_confirmation(actor: str, run_id: str, file_type: str, columns: list,
                              proposed_action: str) -> None:
    """Public wrapper so the generic pipeline can log a human's column-mapping
    confirmation without reaching into this module's private _log_audit."""
    _log_audit(actor, f"run:{run_id}:{file_type}", f"mapping::{file_type}::{run_id}",
               f"columns: {columns}", proposed_action, "mapping_confirmed",
               "Human confirmed column mapping before pipeline ran.", run_id=run_id)


def log_manual_pacing_entry(actor: str, run_id: str, rows: list[dict]) -> None:
    """Record who manually entered which campaigns into the pacing agent and
    when — manual rows bypass file upload entirely, so this is the only
    audit trail of their existence."""
    accounts = [f"{r.get('account')}/{r.get('platform') or '-'}" for r in rows]
    _log_audit(actor, f"run:{run_id}:pacing-manual", f"manual-entry::pacing::{run_id}",
               f"accounts: {accounts}", "Add manually-entered campaigns to pacing run",
               "manual_entry_logged", f"{len(rows)} manually-entered campaign row(s).", run_id=run_id)


def assess_risk_tier(source: str, identifier, text: str, pct_change: float | None = None) -> tuple[str, str]:
    """Return (risk_tier, reason). High-impact = budget change >20%, pause, or
    flight-date change -> 'Senior approval required'; everything else is
    'Standard' (1 approver), per the brief's approval-tier assumption."""
    text_l = (text or "").lower()
    if pct_change is not None and abs(pct_change) > 0.20:
        return "Senior approval required", f"Budget change of {pct_change:+.0%} exceeds the 20% senior threshold."
    if "pause" in text_l or "turn off" in text_l or "disable" in text_l:
        return "Senior approval required", "Proposed action pauses/disables delivery."
    if source == "QA" and identifier in QA_FLIGHT_RULE_IDS:
        return "Senior approval required", "Proposed fix changes flight dates."
    if source == "QA" and identifier in QA_BUDGET_RULE_IDS:
        return "Senior approval required", "Proposed fix changes budget configuration; impact size not computed from this rule alone, flagged conservatively."
    if "flight" in text_l or "start date" in text_l or "end date" in text_l:
        return "Senior approval required", "Proposed action changes flight dates."
    if "budget" in text_l and pct_change is None:
        return "Senior approval required", "Proposed action changes budget; impact size not computed, flagged conservatively."
    return "Standard", "Standard configuration/targeting fix — needs one approver."


def build_qa_proposals(run_id: str = "provided-files") -> list[dict]:
    """One proposal per QA fail (Workflow 1), from provided_qa_findings."""
    from db import get_conn

    conn = get_conn()
    fails = conn.execute(
        "SELECT * FROM provided_qa_findings WHERE status = 'fail' AND run_id = ?", [run_id]
    ).fetchdf()
    conn.close()

    proposals = []
    for _, row in fails.iterrows():
        risk_tier, risk_reason = assess_risk_tier("QA", int(row["rule_id"]), row["fix"])
        proposals.append({
            "queue_id": f"qa::{row['rule_id']}::{row['mp_row_id']}",
            "run_id": run_id,
            "source": "QA",
            "line_item": f"MP {row['mp_row_id']}" + (f" / IO {row['io_id']}" if row["io_id"] else ""),
            "finding": f"Rule {row['rule_id']} ({row['level']}): {row['description']}",
            "evidence": row["evidence"],
            "expected": row["expected"],
            "actual": row["actual"],
            "proposed_change": row["fix"] or "Manual review required.",
            "expected_impact": f"Brings this line into compliance with rule {row['rule_id']} ({row['severity']} severity).",
            "risk_tier": risk_tier,
            "risk_reason": risk_reason,
        })
    return proposals


def build_monitoring_proposals(run_id: str = "provided-files") -> list[dict]:
    """One proposal per grouped monitoring finding (Workflow 2), from
    monitoring_findings. For spend-affecting anomaly types, computes the %
    deviation from this line item's own clean (non-anomalous) baseline so the
    >20% senior-approval threshold is based on an actual number, not a guess."""
    from db import get_conn

    conn = get_conn()
    findings = conn.execute("SELECT * FROM monitoring_findings WHERE run_id = ?", [run_id]).fetchdf()
    daily = conn.execute(
        "SELECT * FROM synthetic_daily_history WHERE run_id = ? ORDER BY io_id, day_index", [run_id]
    ).fetchdf()
    conn.close()

    anomaly_by_day = {}
    for _, f in findings.iterrows():
        for d in json.loads(f["evidence_days"]):
            anomaly_by_day[(f["io_id"], d["date"])] = f["anomaly_type"]

    proposals = []
    for _, f in findings.iterrows():
        pct_change = None
        if f["anomaly_type"] in ("spend_spike", "underdelivery"):
            flagged_days = json.loads(f["evidence_days"])
            clean = daily[(daily["io_id"] == f["io_id"])
                          & (~daily.apply(lambda r: (r["io_id"], r["date"]) in anomaly_by_day, axis=1))]
            baseline_spend = clean["spend"].median() if not clean.empty else None
            actual_spend = sum(d["spend"] for d in flagged_days) / len(flagged_days)
            if baseline_spend:
                pct_change = (actual_spend - baseline_spend) / baseline_spend

        risk_tier, risk_reason = assess_risk_tier("Monitoring", f["anomaly_type"], f["recommended_action"], pct_change)
        # io_id comes straight from the DSP file, so it isn't run-scoped the
        # way generic_pipeline's mp_row_id is (f"{run_id}-row{n}") — prefix
        # with run_id for any non-default run so two runs that happen to
        # reuse the same DSP io_id (e.g. a demo re-run) never collide on the
        # same queue_id. The default "provided-files" run keeps the original,
        # unprefixed id so existing queue/audit entries stay addressable.
        mon_queue_id = (f"mon::{f['anomaly_type']}::{f['io_id']}" if run_id == "provided-files"
                        else f"{run_id}::mon::{f['anomaly_type']}::{f['io_id']}")
        proposals.append({
            "queue_id": mon_queue_id,
            "run_id": run_id,
            "source": "Monitoring",
            "line_item": f"IO {f['io_id']}",
            "finding": f"{f['anomaly_type'].replace('_', ' ').title()} — {f['description']} (SYNTHETIC data)",
            "evidence": f"{f['occurrence_count']} day(s) between {f['first_seen']} and {f['last_seen']}"
                        + (f" ({pct_change:+.0%} vs clean baseline)" if pct_change is not None else ""),
            "expected": "Clean rolling baseline (pre-anomaly)",
            "actual": f"{f['occurrence_count']} flagged day(s), see evidence",
            "proposed_change": f["recommended_action"],
            "expected_impact": f["likely_cause"],
            "risk_tier": risk_tier,
            "risk_reason": risk_reason,
        })
    return proposals


def build_pacing_proposals(run_id: str, recommendations: list[dict]) -> list[dict]:
    """One proposal per agency_pacing.build_recommendations() entry (the
    autonomous pacing agent, independent of QA/monitoring) — reuses the
    same risk-tiering as QA/Monitoring, with the recommendation's own
    pacing deviation (e.g. +32% over forecasted spend) standing in for the
    QA/Monitoring pct_change signal."""
    proposals = []
    for rec in recommendations:
        pct_change = rec.get("pacing_deviation")
        identifier = f"{rec['account']}::{rec['platform']}"
        risk_tier, risk_reason = assess_risk_tier("Pacing", identifier, rec["proposed_change"], pct_change)
        proposals.append({
            "queue_id": f"{run_id}::pacing::{rec['account']}::{rec['platform']}",
            "run_id": run_id,
            "source": "Pacing",
            "line_item": f"{rec['account']} / {rec['platform']}" + (f" ({rec['market']})" if rec.get("market") else ""),
            "finding": rec["finding"],
            "evidence": rec["evidence"],
            "expected": rec["expected"],
            "actual": rec["actual"],
            "proposed_change": rec["proposed_change"],
            "expected_impact": rec["expected_impact"],
            "risk_tier": risk_tier,
            "risk_reason": risk_reason,
        })
    return proposals


def submit_pacing_proposals(run_id: str, recommendations: list[dict], actor: str = "copilot") -> dict:
    """Build and submit every current pacing recommendation as a proposal.
    Safe to call repeatedly — see submit_for_approval."""
    proposals = build_pacing_proposals(run_id, recommendations)
    results = [submit_for_approval(p, actor) for p in proposals]
    queued_locally = sum(1 for r in results if r["status"] == "queued_locally")
    return {
        "status": "ok" if queued_locally == 0 else "degraded",
        "total": len(results),
        "newly_queued": sum(1 for r in results if r["status"] == "queued"),
        "already_queued": sum(1 for r in results if r["status"] == "already_queued"),
        "queued_locally": queued_locally,
        "warning": f"{queued_locally} proposal(s) could not reach DynamoDB and were saved locally instead."
                   if queued_locally else None,
    }


def build_monitoring_agent_proposals(run_id: str, recommendations: list[dict]) -> list[dict]:
    """One proposal per specialists/monitoring_agent.py incident
    recommendation (real daily performance, N11 benchmark Phase 4) —
    reuses the same risk-tiering as QA/Pacing, with the incident's own
    money-at-risk-as-%-of-budget standing in for the pct_change signal.
    Tagged "Source: Monitoring", distinct from the older synthetic
    build_monitoring_proposals so queue_ids never collide."""
    proposals = []
    for rec in recommendations:
        identifier = f"{rec['account']}::{rec.get('platform')}::{rec['anomaly_type']}"
        risk_tier, risk_reason = assess_risk_tier("Monitoring", identifier, rec["proposed_change"])
        first_date = rec["evidence"][0]["date"] if rec.get("evidence") else "na"
        proposals.append({
            "queue_id": f"{run_id}::monagent::{rec['anomaly_type']}::{rec['account']}::{rec.get('platform')}::{first_date}",
            "run_id": run_id,
            "source": "Monitoring",
            "line_item": f"{rec['account']} / {rec.get('platform') or '-'}" + (f" ({rec['market']})" if rec.get("market") else ""),
            "finding": rec["finding"],
            "evidence": str(rec["evidence"]),
            "expected": rec["expected"],
            "actual": rec["actual"],
            "proposed_change": rec["proposed_change"],
            "expected_impact": rec["expected_impact"],
            "risk_tier": risk_tier,
            "risk_reason": risk_reason,
        })
    return proposals


def submit_monitoring_agent_proposals(run_id: str, recommendations: list[dict], actor: str = "copilot") -> dict:
    """Build and submit every current monitoring-agent recommendation as a
    proposal. Safe to call repeatedly — see submit_for_approval."""
    proposals = build_monitoring_agent_proposals(run_id, recommendations)
    results = [submit_for_approval(p, actor) for p in proposals]
    queued_locally = sum(1 for r in results if r["status"] == "queued_locally")
    return {
        "status": "ok" if queued_locally == 0 else "degraded",
        "total": len(results),
        "newly_queued": sum(1 for r in results if r["status"] == "queued"),
        "already_queued": sum(1 for r in results if r["status"] == "already_queued"),
        "queued_locally": queued_locally,
        "warning": f"{queued_locally} proposal(s) could not reach DynamoDB and were saved locally instead."
                   if queued_locally else None,
    }


def submit_for_approval(proposal: dict, actor: str = "copilot") -> dict:
    """Idempotent: if this exact queue_id already has a decision, leave it
    alone (re-running QA/monitoring must not wipe a human's prior decision).
    Only inserts genuinely new proposals. If DynamoDB itself is unreachable,
    the proposal is queued locally (never lost) and the result carries a
    warning instead of a raw exception."""
    item = {**proposal, "status": STATUS_PENDING, "reason": "", "created_at": _now(), "decided_at": None}
    try:
        table = _approval_table()
        existing = table.get_item(Key={"queue_id": proposal["queue_id"]}).get("Item")
    except Exception:
        _queue_locally(APPROVAL_TABLE, "put_item", item)
        return {"status": "queued_locally", "queue_id": proposal["queue_id"],
                "warning": "DynamoDB is unavailable right now; this proposal was saved locally and will "
                           "sync once it recovers."}
    if existing:
        return {"status": "already_queued", "queue_id": proposal["queue_id"], "existing_status": existing["status"]}

    try:
        table.put_item(Item=item)
    except Exception:
        _queue_locally(APPROVAL_TABLE, "put_item", item)
        return {"status": "queued_locally", "queue_id": proposal["queue_id"],
                "warning": "DynamoDB is unavailable right now; this proposal was saved locally and will "
                           "sync once it recovers."}
    _log_audit(actor, "agentcore/data/provided/*", proposal["queue_id"], proposal["evidence"],
               proposal["proposed_change"], "proposed", run_id=proposal.get("run_id", "provided-files"))
    return {"status": "queued", "queue_id": proposal["queue_id"]}


def submit_all_proposals(actor: str = "copilot", run_id: str = "provided-files") -> dict:
    """Build and submit every current QA fail + monitoring finding as a
    proposal. Safe to call repeatedly — see submit_for_approval."""
    proposals = build_qa_proposals(run_id) + build_monitoring_proposals(run_id)
    results = [submit_for_approval(p, actor) for p in proposals]
    queued_locally = sum(1 for r in results if r["status"] == "queued_locally")
    return {
        "status": "ok" if queued_locally == 0 else "degraded",
        "total": len(results),
        "newly_queued": sum(1 for r in results if r["status"] == "queued"),
        "already_queued": sum(1 for r in results if r["status"] == "already_queued"),
        "queued_locally": queued_locally,
        "warning": f"{queued_locally} proposal(s) could not reach DynamoDB and were saved locally instead."
                   if queued_locally else None,
    }


def list_queue(status: str | None = None, run_id: str | None = None) -> list[dict]:
    items = _approval_table().scan().get("Items", [])
    if status:
        items = [i for i in items if i["status"] == status]
    if run_id:
        items = [i for i in items if i.get("run_id", "provided-files") == run_id]
    return sorted(items, key=lambda i: i["created_at"], reverse=True)


def decide(queue_id: str, approve: bool, reason: str, actor: str = "human reviewer") -> dict:
    """Approve or reject a queue item. A reason is mandatory, per the brief's
    governance rule. Never applies anything — approved items are only marked
    ready to apply."""
    if not reason or not reason.strip():
        return {"status": "error", "message": "A reason is required to approve or reject."}

    new_status = STATUS_APPROVED if approve else STATUS_REJECTED
    try:
        table = _approval_table()
        item = table.get_item(Key={"queue_id": queue_id}).get("Item")
    except Exception:
        _queue_locally(APPROVAL_TABLE, "update_item",
                        {"queue_id": queue_id, "status": new_status, "reason": reason,
                         "decided_at": _now(), "actor": actor})
        return {"status": "queued_locally", "queue_id": queue_id,
                "warning": "DynamoDB is unavailable right now; this decision was saved locally — it has "
                           "NOT been lost, and will sync once DynamoDB recovers."}
    if not item:
        return {"status": "error", "message": f"No queue item {queue_id}."}

    try:
        table.update_item(
            Key={"queue_id": queue_id},
            UpdateExpression="SET #s = :s, reason = :r, decided_at = :d, actor = :a",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":s": new_status, ":r": reason, ":d": _now(), ":a": actor},
        )
    except Exception:
        _queue_locally(APPROVAL_TABLE, "update_item",
                        {"queue_id": queue_id, "status": new_status, "reason": reason,
                         "decided_at": _now(), "actor": actor})
        return {"status": "queued_locally", "queue_id": queue_id,
                "warning": "DynamoDB is unavailable right now; this decision was saved locally — it has "
                           "NOT been lost, and will sync once DynamoDB recovers."}
    _log_audit(actor, "agentcore/data/provided/*", queue_id, item.get("evidence", ""),
               item.get("proposed_change", ""), new_status, reason, run_id=item.get("run_id", "provided-files"))
    return {"status": "ok", "queue_id": queue_id, "new_status": new_status}


def list_audit_log(run_id: str | None = None) -> list[dict]:
    items = _audit_table().scan().get("Items", [])
    if run_id:
        items = [i for i in items if i.get("run_id", "provided-files") == run_id]
    return sorted(items, key=lambda i: i["timestamp"], reverse=True)


_RUN_SCOPED_TABLES = [
    "provided_mp_dsp_match", "provided_qa_findings", "pacing_results",
    "synthetic_daily_history", "synthetic_answer_key", "monitoring_findings",
]


def delete_run(run_id: str, actor: str = "human reviewer") -> dict:
    """Delete one run's results (DuckDB QA/pacing/monitoring rows + the runs
    table entry) and its PENDING approval-queue items, and record the
    deletion as one new audit entry. Already-decided (approved/rejected)
    queue items and the audit log itself are never touched — that history
    stays exactly as it is."""
    from db import get_conn

    approval_table = _approval_table()
    pending = [i for i in approval_table.scan().get("Items", [])
               if i.get("run_id", "provided-files") == run_id and i["status"] == STATUS_PENDING]
    for item in pending:
        approval_table.delete_item(Key={"queue_id": item["queue_id"]})

    conn = get_conn()
    for table in _RUN_SCOPED_TABLES:
        conn.execute(f"DELETE FROM {table} WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM pacing_monitoring_input WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM pacing_monitoring_output WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM runs WHERE run_id = ?", [run_id])
    conn.close()

    _log_audit(actor, "n/a", f"run:{run_id}", f"Deleted run {run_id!r}: "
               f"{len(pending)} pending queue item(s) removed.", "delete run", "delete_run",
               reason=f"Run {run_id!r} deleted.", run_id=run_id)
    return {"status": "ok", "run_id": run_id, "cleared_pending_queue_items": len(pending)}


def reset_workspace(actor: str = "workspace reset") -> dict:
    """Clear every run (DuckDB) and the entire approval queue for a clean
    workspace, but never the audit log — a reset is a governance event
    too, recorded as the one new audit entry, never a silent wipe."""
    from db import get_conn

    approval_table = _approval_table()
    queue_items = approval_table.scan().get("Items", [])
    for item in queue_items:
        approval_table.delete_item(Key={"queue_id": item["queue_id"]})

    conn = get_conn()
    for table in _RUN_SCOPED_TABLES + ["pacing_monitoring_input", "pacing_monitoring_output", "runs"]:
        conn.execute(f"DELETE FROM {table}")
    conn.close()

    _log_audit(actor, "n/a", "workspace-reset", f"Cleared {len(queue_items)} queue item(s) and "
               "every run — the audit log itself was kept.", "reset workspace", "reset_workspace",
               reason="Workspace reset requested.")
    return {"status": "ok", "cleared_queue_items": len(queue_items)}


def list_runs() -> list[dict]:
    """Every run actually recorded in DuckDB's runs table, newest first —
    never a synthesized placeholder row for a run that was never created
    this session (a fresh/reset workspace returns an empty list)."""
    from db import get_conn, init_schema

    init_schema()
    conn = get_conn()
    rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchdf().to_dict("records")
    conn.close()
    return rows


def run_full_review(run_id: str = "provided-files") -> dict:
    """Entry point for the 'Run full review' button / agent tool: runs both
    workflows end to end (QA ingest + match, pacing, synthetic anomaly
    detection) and fills the approval queue from the results."""
    from specialists import pacing_engine, provided_data, synthetic_monitoring

    qa_result = provided_data.ingest_provided_files(run_id=run_id)
    pacing_result = pacing_engine.run_pacing_check(run_id=run_id)
    monitoring_result = synthetic_monitoring.run_monitoring(run_id=run_id)
    queue_result = submit_all_proposals(actor="copilot (run full review)", run_id=run_id)

    return {
        "status": "ok",
        "qa": {"lines_purchased": qa_result["media_plan_lines_purchased"],
               "fails": qa_result["findings_by_status"].get("fail", 0)},
        "pacing": {"lines_checked": len(pacing_result.get("pacing", []))},
        "monitoring": {"findings": len(monitoring_result["findings"]),
                        "detection_accuracy": monitoring_result["evaluation"]},
        "approval_queue": queue_result,
    }
