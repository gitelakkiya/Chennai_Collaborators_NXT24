from datetime import date, timedelta

from db import get_conn

# Fallback thresholds used only when no pacing doc has been uploaded.
DEFAULT_BUDGET_PACE_THRESHOLD = 1.3  # flag if cumulative spend exceeds pace by 30%+
DEFAULT_TRACKING_CLICK_THRESHOLD = 50  # min clicks before "zero conversions" is suspicious


def _pacing_thresholds(conn) -> dict:
    """Read thresholds from the uploaded pacing doc, falling back to Copilot
    defaults for any metric that wasn't specified.
    """
    rules = conn.execute("SELECT * FROM pacing_rules").fetchdf().to_dict("records")
    by_metric = {r["applies_to"]: r for r in rules}

    budget_rule = by_metric.get("budget_pace")
    tracking_rule = by_metric.get("tracking_gap")
    return {
        "budget_pace_threshold": budget_rule["threshold"] if budget_rule else DEFAULT_BUDGET_PACE_THRESHOLD,
        "budget_pace_source": "Agreed rule" if budget_rule else "Copilot default",
        "tracking_click_threshold": tracking_rule["threshold"] if tracking_rule else DEFAULT_TRACKING_CLICK_THRESHOLD,
        "tracking_gap_source": "Agreed rule" if tracking_rule else "Copilot default",
    }


def replay_day(day_offset: int) -> dict:
    """Replay one day of campaign performance (day_offset = 0 is campaign start day)
    against the media plan, detect setup errors, and persist findings.
    """
    conn = get_conn()
    plan = conn.execute("SELECT * FROM media_plan").fetchdf()
    if plan.empty:
        conn.close()
        return {"status": "no_plan"}

    start_date = plan["start_date"].min()
    target_date = start_date + timedelta(days=day_offset)
    thresholds = _pacing_thresholds(conn)

    findings = []
    for _, li in plan.iterrows():
        line_item_id = li["line_item_id"]

        day_row = conn.execute(
            "SELECT * FROM daily_performance WHERE line_item_id = ? AND date = ?",
            [line_item_id, target_date],
        ).fetchdf()
        if day_row.empty:
            continue
        day_row = day_row.iloc[0]

        cumulative = conn.execute(
            "SELECT SUM(spend) AS total FROM daily_performance WHERE line_item_id = ? AND date <= ?",
            [line_item_id, target_date],
        ).fetchdf().iloc[0]["total"] or 0.0

        elapsed_days = day_offset + 1
        campaign_days = (li["end_date"] - li["start_date"]).days + 1
        expected_pace = li["planned_budget"] * (elapsed_days / campaign_days)

        if expected_pace > 0 and cumulative > expected_pace * thresholds["budget_pace_threshold"]:
            findings.append({
                "line_item_id": line_item_id, "date": target_date,
                "error_type": "budget_pacing", "severity": "high",
                "source": thresholds["budget_pace_source"],
                "description": (f"Cumulative spend ${cumulative:,.0f} is "
                                 f"{cumulative / expected_pace:.1f}x expected pace "
                                 f"(${expected_pace:,.0f}) through day {elapsed_days}, "
                                 f"exceeding the {thresholds['budget_pace_threshold']}x threshold"),
            })

        if day_row["actual_geo"] != li["planned_geo"]:
            findings.append({
                "line_item_id": line_item_id, "date": target_date,
                "error_type": "targeting_mismatch", "severity": "high",
                "source": "Direct MP vs DSP export match (stable ID)",
                "description": (f"Live targeting geo '{day_row['actual_geo']}' does not match "
                                 f"planned geo '{li['planned_geo']}'"),
            })

        if day_row["clicks"] >= thresholds["tracking_click_threshold"] and day_row["conversions"] == 0:
            findings.append({
                "line_item_id": line_item_id, "date": target_date,
                "error_type": "tracking_gap", "severity": "medium",
                "source": thresholds["tracking_gap_source"],
                "description": (f"{day_row['clicks']} clicks recorded with 0 conversions — "
                                 f"conversion tracking likely not firing "
                                 f"(threshold: {thresholds['tracking_click_threshold']} clicks)"),
            })

    for f in findings:
        conn.execute(
            "INSERT INTO findings (line_item_id, date, error_type, severity, source, description) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [f["line_item_id"], f["date"], f["error_type"], f["severity"], f["source"], f["description"]],
        )
    conn.close()

    return {
        "status": "ok",
        "date": str(target_date),
        "day_offset": day_offset,
        "findings_count": len(findings),
        "findings": findings,
    }


def replay_all_days(num_days: int) -> dict:
    """Replay a full range of days sequentially, returning findings per day."""
    results = [replay_day(d) for d in range(num_days)]
    total_findings = sum(r.get("findings_count", 0) for r in results)
    return {"status": "ok", "days_replayed": num_days, "total_findings": total_findings, "by_day": results}
