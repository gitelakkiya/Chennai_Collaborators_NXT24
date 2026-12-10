"""Generic pipeline: run the QA/pacing/monitoring workflows against ANY media
plan + DSP export, not just the one client file set provided_data.py
hardcodes. Ties together generic_ingestion (load + detect header),
column_mapping (map to canonical fields, confidence, confirm step),
mapping_profiles (remember a confirmed mapping by file fingerprint), and
normalization (currency/date/percentage) — then feeds the result through
the SAME matcher/pacing/monitoring engines the real-files path uses, by
translating the public canonical field names (line_name, budget, ...) into
the exact internal column names those engines already expect.

Scope note, stated honestly: the client's 48-item QA checklist checks DV360
SDF-specific settings (brand safety, bid strategy, floodlight, ...) that
don't exist in an arbitrary DSP export. This module runs a smaller, genuinely
generic QA check set instead (GENERIC_QA_CHECKS below) — labeled "Generic QA
(canonical fields)" everywhere, never passed off as the 48-item checklist.
"""
import uuid
from datetime import date, datetime, timezone

import pandas as pd

from specialists import column_mapping, generic_ingestion, mapping_profiles, normalization

GENERIC_QA_SOURCE = "Generic QA (canonical fields) — not the client's DV360-specific 48-item checklist"

GENERIC_QA_CHECKS = [
    {"rule_id": 101, "level": "LineItem", "description": "Does the DSP budget match the media plan budget?"},
    {"rule_id": 102, "level": "LineItem", "description": "Do the DSP flight dates match the media plan?"},
    {"rule_id": 103, "level": "LineItem", "description": "Is the DSP line item active (not paused/inactive)?"},
    {"rule_id": 104, "level": "LineItem", "description": "Does the DSP currency match the media plan currency?"},
    {"rule_id": 105, "level": "LineItem", "description": "Is a creative format set on the DSP line item?"},
    {"rule_id": 106, "level": "LineItem", "description": "Is targeting set on the DSP line item?"},
]


def new_run_id(file_type: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"run-{file_type}-{ts}-{uuid.uuid4().hex[:6]}"


def create_run(run_id: str, file_type: str, mp_filename: str, dsp_filename: str) -> None:
    from db import get_conn, init_schema

    init_schema()
    conn = get_conn()
    conn.execute("DELETE FROM runs WHERE run_id = ?", [run_id])
    conn.execute(
        "INSERT INTO runs (run_id, file_type, mp_filename, dsp_filename, status) VALUES (?, ?, ?, ?, ?)",
        [run_id, file_type, mp_filename, dsp_filename, "mapping"],
    )
    conn.close()


def set_run_status(run_id: str, status: str) -> None:
    from db import get_conn

    conn = get_conn()
    conn.execute("UPDATE runs SET status = ? WHERE run_id = ?", [status, run_id])
    conn.close()


def ingest_and_map(file_bytes: bytes, filename: str, file_type: str) -> dict:
    """Load the file, auto-detect its header, and map its columns to the
    canonical schema — reusing a saved profile if this exact column set has
    been confirmed before, so a recurring upload never re-asks."""
    loaded = generic_ingestion.load_uploaded_bytes(file_bytes, filename)
    df = loaded["dataframe"]

    profile = mapping_profiles.load_profile(loaded["columns"], file_type)
    if profile is not None:
        mapping = profile
        from_profile = True
    else:
        mapping = column_mapping.map_columns(df, file_type)
        from_profile = False

    needs_confirmation = (not from_profile) and any(m["needs_confirmation"] for m in mapping)
    return {
        "dataframe": df,
        "sheet_used": loaded["sheet_used"],
        "sheets_available": loaded["sheets_available"],
        "header_row": loaded["header_row"],
        "columns": loaded["columns"],
        "row_count": loaded["row_count"],
        "filename": filename,
        "file_type": file_type,
        "mapping": mapping,
        "from_saved_profile": from_profile,
        "needs_confirmation": needs_confirmation,
    }


def confirm_mapping(run_id: str, file_type: str, columns: list[str], mapping: list[dict],
                     confirmed_by: str, save_as_profile: bool = True) -> dict:
    """Human confirms (or corrects) a mapping. Saves it as a reusable profile
    and logs the confirmation to the audit log, per the brief's governance
    rule that every human decision is recorded."""
    from specialists import real_governance

    if save_as_profile:
        mapping_profiles.save_profile(columns, file_type, mapping, confirmed_by)

    mapped_summary = ", ".join(f"{m['canonical_field']}={m['matched_column']}" for m in mapping if m["matched_column"])
    real_governance.log_mapping_confirmation(
        confirmed_by, run_id, file_type, columns, f"Confirmed column mapping: {mapped_summary}",
    )
    return {"status": "ok", "run_id": run_id, "file_type": file_type}


def _build_canonical_mp(df: pd.DataFrame, run_id: str) -> tuple[pd.DataFrame, list[dict]]:
    """Translate the mapped media-plan dataframe (public canonical columns:
    line_name, budget, currency, start_date, end_date, format, targeting,
    net_cpm) into the internal columns provided_data's matcher/engines
    expect (mp_row_id, media, format, start_date, end_date, planned_budget,
    net_cpm), normalizing values and collecting human-readable warnings."""
    warnings = []
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        budget_parsed = normalization.parse_currency(r.get("budget"))
        start_parsed = normalization.parse_date_ambiguous(r.get("start_date"))
        end_parsed = normalization.parse_date_ambiguous(r.get("end_date"))
        if start_parsed["ambiguous"] or end_parsed["ambiguous"]:
            warnings.append({
                "row": i, "issue": "ambiguous_date",
                "detail": f"Row {i}: date could be DD/MM or MM/DD ({r.get('start_date')!r} / {r.get('end_date')!r}); assumed MM/DD.",
            })
        if budget_parsed["amount"] is None:
            warnings.append({"row": i, "issue": "unparseable_budget", "detail": f"Row {i}: budget {r.get('budget')!r} could not be parsed."})

        rows.append({
            "mp_row_id": f"{run_id}-row{i + 1}",
            "media": str(r.get("line_name") or "").strip(),
            "format": str(r.get("format") or "").strip(),
            "start_date": start_parsed["date"],
            "end_date": end_parsed["date"],
            "planned_budget": budget_parsed["amount"] or 0.0,
            "net_cpm": None,
            "currency": budget_parsed["currency"] or r.get("currency"),
        })
    return pd.DataFrame(rows), warnings


def _build_canonical_dsp(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Same translation for the DSP export: public canonical columns
    (line_name, io_id, budget, currency, start_date, end_date, status,
    spend_to_date, format, targeting) -> internal columns ("Io Id", "Name",
    "budget", "flight_start", "flight_end", plus extras kept for the generic
    QA checks)."""
    warnings = []
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        budget_parsed = normalization.parse_currency(r.get("budget"))
        start_parsed = normalization.parse_date_ambiguous(r.get("start_date"))
        end_parsed = normalization.parse_date_ambiguous(r.get("end_date"))
        spend_parsed = normalization.parse_currency(r.get("spend_to_date")) if r.get("spend_to_date") is not None else {"amount": None, "currency": None}
        if start_parsed["ambiguous"] or end_parsed["ambiguous"]:
            warnings.append({
                "row": i, "issue": "ambiguous_date",
                "detail": f"DSP row {i}: date could be DD/MM or MM/DD; assumed MM/DD.",
            })
        io_id = r.get("io_id")
        rows.append({
            "Io Id": str(io_id).strip() if io_id is not None and str(io_id).strip() not in ("", "nan") else None,
            "Name": str(r.get("line_name") or "").strip(),
            "budget": budget_parsed["amount"] or 0.0,
            "flight_start": start_parsed["date"],
            "flight_end": end_parsed["date"],
            "status": r.get("status"),
            "spend_to_date": spend_parsed["amount"],
            "format": r.get("format"),
            "targeting": r.get("targeting"),
            "currency": budget_parsed["currency"] or r.get("currency"),
        })
    out = pd.DataFrame(rows)
    out = out[out["Io Id"].notna()].reset_index(drop=True)
    return out, warnings


def _evaluate_generic_checklist(mp_row: dict, io_row) -> list[dict]:
    findings = []
    has_dsp = io_row is not None

    def add(rule_id, level, description, status, expected, actual, evidence, fix=None):
        findings.append({
            "rule_id": rule_id, "level": level, "description": description, "status": status,
            "expected": expected, "actual": actual, "evidence": evidence,
            "source": GENERIC_QA_SOURCE, "severity": "Medium" if status == "fail" else "Info",
            "fix": fix, "unlocked_by": None,
        })

    if not has_dsp:
        for c in GENERIC_QA_CHECKS:
            add(c["rule_id"], c["level"], c["description"], "cant_check", None, None,
                "No matched DSP line item above the confidence threshold")
        return findings

    # 101: budget match (2% tolerance)
    mp_b, dsp_b = mp_row.get("planned_budget"), io_row.get("budget")
    if mp_b and dsp_b:
        diff = abs(mp_b - dsp_b) / max(mp_b, dsp_b)
        status = "pass" if diff <= 0.02 else "fail"
        add(101, "LineItem", GENERIC_QA_CHECKS[0]["description"], status, mp_b, dsp_b,
            f"MP budget {mp_b:,.0f} vs DSP budget {dsp_b:,.0f} (diff {diff:.1%})",
            fix="Update the DSP budget to match the media plan." if status == "fail" else None)
    else:
        add(101, "LineItem", GENERIC_QA_CHECKS[0]["description"], "cant_check", mp_b, dsp_b, "Budget missing on one side")

    # 102: flight dates
    mp_s, mp_e = mp_row.get("start_date"), mp_row.get("end_date")
    dsp_s, dsp_e = io_row.get("flight_start"), io_row.get("flight_end")
    if mp_s and mp_e and dsp_s and dsp_e:
        status = "pass" if (mp_s == dsp_s and mp_e == dsp_e) else "fail"
        add(102, "LineItem", GENERIC_QA_CHECKS[1]["description"], status, f"{mp_s} to {mp_e}", f"{dsp_s} to {dsp_e}",
            "Flight dates compared between media plan and DSP",
            fix="Update the DSP flight dates to match the media plan." if status == "fail" else None)
    else:
        add(102, "LineItem", GENERIC_QA_CHECKS[1]["description"], "cant_check", None, None, "Flight dates missing on one side")

    # 103: status
    dsp_status = io_row.get("status")
    if dsp_status and str(dsp_status).strip():
        bad = str(dsp_status).strip().lower() in ("paused", "inactive", "disabled", "stopped")
        add(103, "LineItem", GENERIC_QA_CHECKS[2]["description"], "fail" if bad else "pass", "Active", dsp_status,
            f"DSP status field = {dsp_status!r}", fix="Set the line item status to active." if bad else None)
    else:
        add(103, "LineItem", GENERIC_QA_CHECKS[2]["description"], "cant_check", "Active", None, "No status field mapped from the DSP export")

    # 104: currency
    mp_cur, dsp_cur = mp_row.get("currency"), io_row.get("currency")
    if mp_cur and dsp_cur:
        status = "pass" if str(mp_cur).upper() == str(dsp_cur).upper() else "fail"
        add(104, "LineItem", GENERIC_QA_CHECKS[3]["description"], status, mp_cur, dsp_cur,
            f"MP currency {mp_cur} vs DSP currency {dsp_cur}",
            fix="Reconcile the currency mismatch between media plan and DSP." if status == "fail" else None)
    else:
        add(104, "LineItem", GENERIC_QA_CHECKS[3]["description"], "cant_check", mp_cur, dsp_cur, "Currency not detected on one side")

    # 105: format presence
    fmt = io_row.get("format")
    add(105, "LineItem", GENERIC_QA_CHECKS[4]["description"], "pass" if fmt and str(fmt).strip() else "cant_check",
        "A creative format is set", fmt, "DSP format field" if fmt else "No format field mapped from the DSP export")

    # 106: targeting presence
    targ = io_row.get("targeting")
    add(106, "LineItem", GENERIC_QA_CHECKS[5]["description"], "pass" if targ and str(targ).strip() else "cant_check",
        "Targeting is set", targ, "DSP targeting field" if targ else "No targeting field mapped from the DSP export")

    return findings


def run_generic_pipeline(run_id: str, mp_df_mapped: pd.DataFrame, dsp_df_mapped: pd.DataFrame) -> dict:
    """Entry point once both files' mappings are confirmed: build canonical
    dataframes, match MP<->DSP (reusing provided_data's matcher unmodified,
    since the internal column names line up), run the generic QA checks,
    pacing (sourced from this DSP export's own spend_to_date, since a generic
    file set has no separate pacing doc), and SYNTHETIC anomaly detection —
    then fill the approval queue, all tagged with run_id.
    """
    from db import get_conn, init_schema
    from specialists import pacing_engine, provided_data, real_governance, synthetic_monitoring

    init_schema()
    mp_df, mp_warnings = _build_canonical_mp(mp_df_mapped, run_id)
    io_df, dsp_warnings = _build_canonical_dsp(dsp_df_mapped)

    match_df = provided_data.match_media_plan_to_dsp(mp_df, io_df)

    all_findings = []
    for _, match in match_df.iterrows():
        mp_row = mp_df[mp_df["mp_row_id"] == match["mp_row_id"]].iloc[0].to_dict()
        if pd.isna(match["io_id"]):
            if "Not purchased" in str(match["method"]):
                continue
            io_row = None
        else:
            io_row = io_df[io_df["Io Id"] == match["io_id"]].iloc[0].to_dict()
        findings = _evaluate_generic_checklist(mp_row, io_row)
        for f in findings:
            f["mp_row_id"] = match["mp_row_id"]
            f["io_id"] = match["io_id"]
            f["match_confidence"] = match["confidence"]
        all_findings.extend(findings)

    conn = get_conn()
    conn.execute("DELETE FROM provided_mp_dsp_match WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM provided_qa_findings WHERE run_id = ?", [run_id])
    for _, m in match_df.iterrows():
        conn.execute(
            "INSERT INTO provided_mp_dsp_match VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [m["mp_row_id"], m["media"], m["format"], float(m["planned_budget"]),
             m["io_id"] if pd.notna(m["io_id"]) else None,
             float(m["confidence"]) if pd.notna(m["confidence"]) else None, m["method"], run_id],
        )
    for f in all_findings:
        conn.execute(
            "INSERT INTO provided_qa_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [f["rule_id"], f["level"], f["description"], f["status"],
             str(f["expected"]) if f["expected"] is not None else None,
             str(f["actual"]) if f["actual"] is not None else None,
             f["evidence"], f["source"], f.get("severity"), f.get("fix"), f.get("unlocked_by"),
             f["mp_row_id"], f["io_id"] if pd.notna(f["io_id"]) else None,
             float(f["match_confidence"]) if pd.notna(f["match_confidence"]) else None, run_id],
        )
    conn.close()

    matches = match_df.to_dict("records")
    spend_by_io = dict(zip(io_df["Io Id"], io_df["spend_to_date"])) if "spend_to_date" in io_df else {}
    pacing_rows = pacing_engine.compute_pacing(
        matches, io_df, as_of=date.today(), spend_by_io=spend_by_io,
        source="Generic pacing (same formula as the agreed pacing doc, sourced from this DSP export's own spend-to-date)",
    )
    conn = get_conn()
    conn.execute("DELETE FROM pacing_results WHERE run_id = ?", [run_id])
    for r in pacing_rows:
        conn.execute(
            "INSERT INTO pacing_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [r["mp_row_id"], r["io_id"], r["budget"], r["flight_start"], r["flight_end"],
             r["duration_days"], r["spend_to_date"], r["expected_spend_to_date"], r["pacing_ratio"],
             r["status"], r["evidence"], r["source"], r["formula"], r["thresholds"], run_id],
        )
    conn.close()

    monitoring_result = synthetic_monitoring.run_monitoring(run_id=run_id, matches=matches, io_df=io_df, mp_df=mp_df)
    queue_result = real_governance.submit_all_proposals(actor=f"generic pipeline ({run_id})", run_id=run_id)
    set_run_status(run_id, "complete")

    return {
        "status": "ok", "run_id": run_id,
        "media_plan_lines": len(mp_df), "dsp_lines": len(io_df),
        "matched_lines": int(match_df["io_id"].notna().sum()),
        "qa_findings": len(all_findings),
        "qa_fails": sum(1 for f in all_findings if f["status"] == "fail"),
        "pacing_lines": len(pacing_rows),
        "monitoring_findings": len(monitoring_result["findings"]),
        "approval_queue": queue_result,
        "warnings": mp_warnings + dsp_warnings,
    }
