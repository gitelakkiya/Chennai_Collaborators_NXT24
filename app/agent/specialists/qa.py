from db import get_conn

ALLOWED_GEOS = {"US-National", "US-NE", "US-SE", "US-West", "US-Midwest"}

# Fallback rules used only when no QA checklist has been uploaded — these are
# Copilot-suggested checks, not agreed rules, and are labeled as such below.
_FALLBACK_RULES = [
    {"rule_id": "COPILOT-budget", "field": "planned_budget", "compare_field": None,
     "check_type": "positive_number", "param": None, "severity": "high",
     "description": "Planned budget must be a positive number"},
    {"rule_id": "COPILOT-dates", "field": "start_date", "compare_field": "end_date",
     "check_type": "date_order", "param": None, "severity": "high",
     "description": "Start date must be before end date"},
    {"rule_id": "COPILOT-geo", "field": "planned_geo", "compare_field": None,
     "check_type": "in_set", "param": "|".join(sorted(ALLOWED_GEOS)), "severity": "medium",
     "description": "Planned geo must be a recognized targeting value"},
    {"rule_id": "COPILOT-creative", "field": "creative_id", "compare_field": None,
     "check_type": "not_null", "param": None, "severity": "medium",
     "description": "Creative ID must be set before launch"},
]

_DSP_FIELD_MAP = {"planned_geo": "actual_geo", "creative_id": "live_creative_id"}


def _evaluate_rule(rule: dict, li_row, dsp_row) -> dict:
    """Apply one checklist rule to one line item. Returns pass/fail/cant_check
    with expected/actual/evidence, or None if the rule's check_type isn't understood.
    """
    field = rule["field"]
    check_type = rule["check_type"]
    expected = li_row.get(field)
    evidence = f"media_plan.{field} for {li_row['line_item_id']}"

    if check_type == "not_null":
        ok = expected is not None and str(expected) != ""
        return {"status": "pass" if ok else "fail", "expected": "set",
                "actual": expected, "evidence": evidence}

    if check_type == "positive_number":
        ok = expected is not None and expected > 0
        return {"status": "pass" if ok else "fail", "expected": "> 0",
                "actual": expected, "evidence": evidence}

    if check_type == "in_set":
        allowed = set((rule["param"] or "").split("|")) if rule["param"] else ALLOWED_GEOS
        ok = expected in allowed
        return {"status": "pass" if ok else "fail", "expected": f"one of {sorted(allowed)}",
                "actual": expected, "evidence": evidence}

    if check_type == "date_order":
        compare_field = rule["compare_field"] or "end_date"
        other = li_row.get(compare_field)
        ok = expected is not None and other is not None and expected < other
        return {"status": "pass" if ok else "fail",
                "expected": f"{field} < {compare_field}",
                "actual": f"{field}={expected}, {compare_field}={other}",
                "evidence": f"media_plan.{field}/{compare_field} for {li_row['line_item_id']}"}

    if check_type == "matches_dsp":
        compare_field = rule["compare_field"] or _DSP_FIELD_MAP.get(field)
        if dsp_row is None or compare_field is None:
            return {"status": "cant_check", "expected": expected, "actual": None,
                    "evidence": "no DSP export row found for this line item's first day"}
        actual = dsp_row.get(compare_field)
        ok = expected == actual
        return {"status": "pass" if ok else "fail", "expected": expected, "actual": actual,
                "evidence": f"media_plan.{field} vs dsp_export.{compare_field} "
                             f"for {li_row['line_item_id']}"}

    return None


def run_pre_launch_qa() -> dict:
    """Validate the currently loaded media plan + DSP export against every QA
    checklist rule, matched on line_item_id. Falls back to a small set of
    Copilot-suggested structural checks if no checklist has been uploaded.
    """
    conn = get_conn()
    plan = conn.execute("SELECT * FROM media_plan").fetchdf()
    checklist = conn.execute("SELECT * FROM qa_checklist").fetchdf()
    dsp_first_day = conn.execute("""
        SELECT dp.* FROM daily_performance dp
        INNER JOIN (
            SELECT line_item_id, MIN(date) AS first_date FROM daily_performance GROUP BY line_item_id
        ) f ON dp.line_item_id = f.line_item_id AND dp.date = f.first_date
    """).fetchdf()
    conn.close()

    if plan.empty:
        return {"status": "no_plan", "issues": []}

    if checklist.empty:
        rules = _FALLBACK_RULES
        source_label = "Copilot-suggested check"
    else:
        rules = checklist.to_dict("records")
        source_label = "Agreed rule"

    dsp_by_li = {r["line_item_id"]: r for r in dsp_first_day.to_dict("records")}

    issues = []
    for _, li_row in plan.iterrows():
        li_dict = li_row.to_dict()
        dsp_row = dsp_by_li.get(li_dict["line_item_id"])
        for rule in rules:
            result = _evaluate_rule(rule, li_dict, dsp_row)
            if result is None:
                continue
            if result["status"] == "pass":
                continue  # only report non-passing / can't-check rows
            issues.append({
                "line_item_id": li_dict["line_item_id"],
                "rule_id": rule["rule_id"],
                "source": source_label,
                "status": result["status"],
                "expected": result["expected"],
                "actual": result["actual"],
                "evidence": result["evidence"],
                "severity": rule["severity"],
                "description": rule["description"],
            })

    return {
        "status": "ok" if not issues else "issues_found",
        "line_items_checked": len(plan),
        "rules_applied": len(rules),
        "rule_source": source_label,
        "issues": issues,
    }
