"""Validate and load user-uploaded media plan / daily performance CSVs.

This is a file-shape check that runs before anything touches the database —
distinct from qa.run_pre_launch_qa, which checks business-rule issues
(bad budgets, bad dates) on data that's already loaded.
"""
import pandas as pd

from db import get_conn, init_schema

MEDIA_PLAN_COLUMNS = {
    "line_item_id": "string",
    "campaign": "string",
    "channel": "string",
    "planned_budget": "numeric",
    "planned_geo": "string",
    "start_date": "date",
    "end_date": "date",
    "creative_id": "string",
}

DAILY_PERFORMANCE_COLUMNS = {
    "line_item_id": "string",
    "date": "date",
    "spend": "numeric",
    "clicks": "numeric",
    "conversions": "numeric",
    "actual_geo": "string",
    "live_creative_id": "string",
}

# QA checklist: one row per agreed rule. check_type is one of:
#   not_null, positive_number, in_set (param = "|"-separated allowed values),
#   date_order (field=start_date, compare_field=end_date),
#   matches_dsp (field=media_plan column, compare_field=matching daily_performance
#   column; compared on the stable line_item_id for the campaign's first day)
QA_CHECKLIST_COLUMNS = {
    "rule_id": "string",
    "field": "string",
    "check_type": "string",
    "severity": "string",
    "description": "string",
}

# Pacing doc: one row per monitored metric. applies_to is one of:
#   budget_pace (threshold = multiple of expected pace that triggers a finding),
#   tracking_gap (threshold = min clicks before zero conversions is suspicious)
PACING_RULES_COLUMNS = {
    "metric_id": "string",
    "metric_name": "string",
    "applies_to": "string",
    "threshold": "numeric",
    "severity": "string",
    "description": "string",
}


def _check_columns(df: pd.DataFrame, expected: dict) -> list[dict]:
    issues = []
    missing = [c for c in expected if c not in df.columns]
    if missing:
        issues.append({
            "issue": "missing_columns",
            "detail": f"Missing required column(s): {', '.join(missing)}",
        })
        return issues  # can't check further without the columns

    if df.empty:
        issues.append({"issue": "empty_file", "detail": "File has no data rows"})
        return issues

    for col, kind in expected.items():
        null_rows = df.index[df[col].isna()].tolist()
        if null_rows:
            issues.append({
                "issue": "missing_values", "column": col,
                "detail": f"{len(null_rows)} row(s) missing a value, e.g. row {null_rows[0] + 1}",
            })
        if kind == "numeric":
            bad = pd.to_numeric(df[col], errors="coerce").isna() & df[col].notna()
            if bad.any():
                issues.append({
                    "issue": "bad_type", "column": col,
                    "detail": f"{int(bad.sum())} row(s) have a non-numeric value in '{col}'",
                })
        elif kind == "date":
            bad = pd.to_datetime(df[col], errors="coerce").isna() & df[col].notna()
            if bad.any():
                issues.append({
                    "issue": "bad_type", "column": col,
                    "detail": f"{int(bad.sum())} row(s) have an unparseable date in '{col}'",
                })
    return issues


def validate_media_plan_csv(df: pd.DataFrame) -> dict:
    """Check an uploaded media plan CSV's shape before loading it."""
    issues = _check_columns(df, MEDIA_PLAN_COLUMNS)
    if not issues and "line_item_id" in df.columns:
        dupes = df["line_item_id"][df["line_item_id"].duplicated()].unique().tolist()
        if dupes:
            issues.append({
                "issue": "duplicate_line_item_id",
                "detail": f"Duplicate line_item_id value(s): {', '.join(map(str, dupes))}",
            })
    return {"status": "ok" if not issues else "issues_found", "rows": len(df), "issues": issues}


def validate_daily_performance_csv(df: pd.DataFrame) -> dict:
    """Check an uploaded daily performance CSV's shape before loading it."""
    issues = _check_columns(df, DAILY_PERFORMANCE_COLUMNS)
    return {"status": "ok" if not issues else "issues_found", "rows": len(df), "issues": issues}


def load_media_plan_csv(df: pd.DataFrame) -> dict:
    """Validate, then load an uploaded media plan CSV, replacing any existing plan."""
    result = validate_media_plan_csv(df)
    if result["status"] != "ok":
        return result

    init_schema()
    conn = get_conn()
    conn.execute("DELETE FROM media_plan")
    conn.execute("DELETE FROM daily_performance")
    conn.execute("DELETE FROM findings")
    conn.execute("DELETE FROM approval_queue")
    conn.execute("DELETE FROM ground_truth_errors")

    clean = df.copy()
    clean["start_date"] = pd.to_datetime(clean["start_date"]).dt.date
    clean["end_date"] = pd.to_datetime(clean["end_date"]).dt.date
    for _, r in clean.iterrows():
        conn.execute(
            "INSERT INTO media_plan VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [r["line_item_id"], r["campaign"], r["channel"], float(r["planned_budget"]),
             r["planned_geo"], r["start_date"], r["end_date"], r["creative_id"]],
        )
    conn.close()
    return {"status": "loaded", "rows": len(clean)}


def load_daily_performance_csv(df: pd.DataFrame) -> dict:
    """Validate, then load an uploaded daily performance CSV (appends to existing rows)."""
    result = validate_daily_performance_csv(df)
    if result["status"] != "ok":
        return result

    conn = get_conn()
    valid_line_items = set(conn.execute("SELECT line_item_id FROM media_plan").fetchdf()["line_item_id"])
    clean = df.copy()
    clean["date"] = pd.to_datetime(clean["date"]).dt.date

    unknown = set(clean["line_item_id"]) - valid_line_items
    if unknown:
        conn.close()
        return {
            "status": "issues_found", "rows": len(df),
            "issues": [{"issue": "unknown_line_item_id",
                        "detail": f"line_item_id(s) not in media plan: {', '.join(map(str, unknown))}"}],
        }

    for _, r in clean.iterrows():
        conn.execute(
            "INSERT INTO daily_performance VALUES (?, ?, ?, ?, ?, ?, ?)",
            [r["line_item_id"], r["date"], float(r["spend"]), int(r["clicks"]), int(r["conversions"]),
             r["actual_geo"], r["live_creative_id"]],
        )
    conn.close()
    return {"status": "loaded", "rows": len(clean)}


def validate_qa_checklist_csv(df: pd.DataFrame) -> dict:
    """Check an uploaded QA checklist CSV's shape before loading it."""
    issues = _check_columns(df, QA_CHECKLIST_COLUMNS)
    if not issues and "rule_id" in df.columns:
        dupes = df["rule_id"][df["rule_id"].duplicated()].unique().tolist()
        if dupes:
            issues.append({
                "issue": "duplicate_rule_id",
                "detail": f"Duplicate rule_id value(s): {', '.join(map(str, dupes))}",
            })
    return {"status": "ok" if not issues else "issues_found", "rows": len(df), "issues": issues}


def load_qa_checklist_csv(df: pd.DataFrame) -> dict:
    """Validate, then load an uploaded QA checklist CSV, replacing any existing checklist."""
    result = validate_qa_checklist_csv(df)
    if result["status"] != "ok":
        return result

    conn = get_conn()
    conn.execute("DELETE FROM qa_checklist")
    for _, r in df.iterrows():
        conn.execute(
            "INSERT INTO qa_checklist VALUES (?, ?, ?, ?, ?, ?, ?)",
            [r["rule_id"], r["field"], r.get("compare_field") or None, r["check_type"],
             r.get("param") or None, r["severity"], r["description"]],
        )
    conn.close()
    return {"status": "loaded", "rows": len(df)}


def validate_pacing_doc_csv(df: pd.DataFrame) -> dict:
    """Check an uploaded pacing doc CSV's shape before loading it."""
    issues = _check_columns(df, PACING_RULES_COLUMNS)
    if not issues and "metric_id" in df.columns:
        dupes = df["metric_id"][df["metric_id"].duplicated()].unique().tolist()
        if dupes:
            issues.append({
                "issue": "duplicate_metric_id",
                "detail": f"Duplicate metric_id value(s): {', '.join(map(str, dupes))}",
            })
    return {"status": "ok" if not issues else "issues_found", "rows": len(df), "issues": issues}


def load_pacing_doc_csv(df: pd.DataFrame) -> dict:
    """Validate, then load an uploaded pacing doc CSV, replacing any existing pacing rules."""
    result = validate_pacing_doc_csv(df)
    if result["status"] != "ok":
        return result

    conn = get_conn()
    conn.execute("DELETE FROM pacing_rules")
    for _, r in df.iterrows():
        conn.execute(
            "INSERT INTO pacing_rules VALUES (?, ?, ?, ?, ?, ?, ?)",
            [r["metric_id"], r["metric_name"], r["applies_to"], float(r["threshold"]),
             r.get("comparison") or None, r["severity"], r["description"]],
        )
    conn.close()
    return {"status": "loaded", "rows": len(df)}
