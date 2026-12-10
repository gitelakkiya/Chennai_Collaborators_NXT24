from db import get_conn

ACTION_BY_ERROR_TYPE = {
    "budget_pacing": "Pause delivery and cap daily spend until pacing is corrected",
    "targeting_mismatch": "Pause line item and realign live targeting config to the plan",
    "tracking_gap": "Flag to ad ops to verify and re-fire conversion pixel",
}


def propose_change(finding_id: int) -> dict:
    """Propose a governance action for a detected finding and add it to the
    approval queue, pending human sign-off.
    """
    conn = get_conn()
    finding = conn.execute(
        "SELECT * FROM findings WHERE finding_id = ?", [finding_id]
    ).fetchdf()
    if finding.empty:
        conn.close()
        return {"status": "not_found", "finding_id": finding_id}
    finding = finding.iloc[0]

    action = ACTION_BY_ERROR_TYPE.get(finding["error_type"], "Review manually")
    conn.execute(
        "INSERT INTO approval_queue (finding_id, proposed_action) VALUES (?, ?)",
        [finding_id, action],
    )
    queue_id = conn.execute("SELECT MAX(queue_id) AS id FROM approval_queue").fetchdf().iloc[0]["id"]
    conn.close()
    return {
        "status": "queued", "queue_id": int(queue_id), "finding_id": finding_id,
        "line_item_id": finding["line_item_id"], "proposed_action": action,
    }


def decide(queue_id: int, approve: bool) -> dict:
    """Approve or reject a pending governance action."""
    conn = get_conn()
    status = "approved" if approve else "rejected"
    conn.execute(
        "UPDATE approval_queue SET status = ?, decided_at = current_timestamp WHERE queue_id = ?",
        [status, queue_id],
    )
    conn.close()
    return {"status": status, "queue_id": queue_id}


def list_queue(status: str | None = None) -> list[dict]:
    conn = get_conn()
    if status:
        rows = conn.execute("SELECT * FROM approval_queue WHERE status = ? ORDER BY queue_id", [status]).fetchdf()
    else:
        rows = conn.execute("SELECT * FROM approval_queue ORDER BY queue_id").fetchdf()
    conn.close()
    return rows.to_dict(orient="records")
