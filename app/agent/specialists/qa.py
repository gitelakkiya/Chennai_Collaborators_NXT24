from db import get_conn

ALLOWED_GEOS = {"US-National", "US-NE", "US-SE", "US-West", "US-Midwest"}


def run_pre_launch_qa() -> dict:
    """Validate the currently loaded media plan for structural setup errors
    before the campaign goes live. Returns a list of issues found per line item.
    """
    conn = get_conn()
    rows = conn.execute("SELECT * FROM media_plan").fetchdf()
    conn.close()

    if rows.empty:
        return {"status": "no_plan", "issues": []}

    issues = []
    for _, r in rows.iterrows():
        li = r["line_item_id"]
        if r["planned_budget"] is None or r["planned_budget"] <= 0:
            issues.append({"line_item_id": li, "issue": "invalid_budget",
                            "detail": f"planned_budget={r['planned_budget']}"})
        if r["start_date"] >= r["end_date"]:
            issues.append({"line_item_id": li, "issue": "invalid_dates",
                            "detail": f"start_date={r['start_date']} end_date={r['end_date']}"})
        if r["planned_geo"] not in ALLOWED_GEOS:
            issues.append({"line_item_id": li, "issue": "unknown_geo",
                            "detail": f"planned_geo={r['planned_geo']}"})
        if not r["creative_id"]:
            issues.append({"line_item_id": li, "issue": "missing_creative",
                            "detail": "no creative_id set"})

    return {
        "status": "ok" if not issues else "issues_found",
        "line_items_checked": len(rows),
        "issues": issues,
    }
