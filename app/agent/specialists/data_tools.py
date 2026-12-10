from db import get_conn, init_schema
import synthetic_data


def generate_campaign_data(num_line_items: int = 6) -> dict:
    init_schema()
    return synthetic_data.generate(num_line_items=num_line_items)


def get_dashboard_snapshot() -> dict:
    conn = get_conn()
    plan = conn.execute("SELECT * FROM media_plan").fetchdf()
    findings = conn.execute(
        "SELECT * FROM findings ORDER BY date, finding_id"
    ).fetchdf()
    queue = conn.execute("SELECT * FROM approval_queue ORDER BY queue_id").fetchdf()
    conn.close()

    return {
        "line_items": len(plan),
        "campaign": plan.iloc[0]["campaign"] if not plan.empty else None,
        "findings_total": len(findings),
        "findings_by_type": findings["error_type"].value_counts().to_dict() if not findings.empty else {},
        "queue_pending": int((queue["status"] == "pending").sum()) if not queue.empty else 0,
        "queue_approved": int((queue["status"] == "approved").sum()) if not queue.empty else 0,
        "queue_rejected": int((queue["status"] == "rejected").sum()) if not queue.empty else 0,
    }
