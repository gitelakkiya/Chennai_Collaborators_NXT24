import sys
import os

AGENT_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "agent")
sys.path.insert(0, os.path.abspath(AGENT_DIR))

import streamlit as st
import plotly.express as px

import pandas as pd

from db import get_conn, init_schema
import synthetic_data
from specialists import qa, monitoring, governance, evaluation, upload, provided_data, real_governance, evaluation_real

# dataviz palette (references/palette.md) - fixed categorical slots, never cycled
COLOR_BUDGET = "#f47230"      # orange
COLOR_TARGETING = "#6a4ce2"   # violet
COLOR_TRACKING = "#f2a600"    # yellow
ERROR_COLOR_MAP = {
    "budget_pacing": COLOR_BUDGET,
    "targeting_mismatch": COLOR_TARGETING,
    "tracking_gap": COLOR_TRACKING,
}
STATUS_GOOD = "#0aac23"
STATUS_WARNING = "#fbb315"
STATUS_CRITICAL = "#dc3c3d"

st.set_page_config(page_title="Campaign QA & Monitoring Copilot", layout="wide")
init_schema()


def has_plan() -> bool:
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) AS n FROM media_plan").fetchdf().iloc[0]["n"]
    conn.close()
    return n > 0


def has_real_data() -> bool:
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) AS n FROM provided_mp_dsp_match").fetchdf().iloc[0]["n"]
    conn.close()
    return n > 0


def campaign_days() -> int:
    conn = get_conn()
    rows = conn.execute("SELECT MIN(start_date) AS s, MAX(end_date) AS e FROM media_plan").fetchdf()
    conn.close()
    if rows.empty or pd.isna(rows.iloc[0]["s"]) or pd.isna(rows.iloc[0]["e"]):
        return 0
    return int((rows.iloc[0]["e"] - rows.iloc[0]["s"]).days) + 1


def _record_data_health(file_label: str, issues: list, rows_seen: int | None = None) -> None:
    """Log what a messy upload was skipped/rejected for and why, so the Data
    health panel can show a running record across every upload attempt this
    session — not just the most recent one."""
    import datetime

    if "data_health_log" not in st.session_state:
        st.session_state["data_health_log"] = []
    st.session_state["data_health_log"].append({
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "file": file_label,
        "rows_seen": rows_seen,
        "issues": issues,
    })


def _run_safely(fn, *args, friendly: str = "Something went wrong running that action.", **kwargs):
    """Run an action that touches Bedrock/DynamoDB/AgentCore and never let a
    raw exception/stack trace reach the UI — show a short friendly message
    instead (with the real error tucked into a collapsed expander for anyone
    who needs it), and return None on failure so callers can skip rendering."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        st.error(friendly)
        with st.expander("Technical details"):
            st.code(str(e))
        return None


st.title("Campaign QA & Monitoring Copilot")

with st.sidebar:
    st.header("1. Media plan")

    plan_file = st.file_uploader("Upload media plan CSV", type="csv", key="plan_upload")
    if plan_file is not None:
        try:
            plan_df = pd.read_csv(plan_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            _record_data_health(plan_file.name, [{"issue": "unreadable_file", "detail": str(e)}])
            plan_df = None

        if plan_df is not None:
            check = upload.validate_media_plan_csv(plan_df)
            if check["status"] == "ok":
                st.success(f"File looks good — {check['rows']} line item(s) ready to load.")
                if st.button("Load this media plan", type="primary"):
                    result = upload.load_media_plan_csv(plan_df)
                    st.success(f"Loaded {result['rows']} line items. Daily performance and findings were cleared.")
                    st.rerun()
            else:
                st.error(f"{len(check['issues'])} problem(s) found — fix the file and re-upload:")
                st.dataframe(check["issues"], use_container_width=True)
                _record_data_health(plan_file.name, check["issues"], check["rows"])

    with st.expander("Expected media plan columns"):
        st.code(", ".join(upload.MEDIA_PLAN_COLUMNS.keys()))

    st.divider()
    st.header("2. DSP export (actual config + delivery)")

    perf_file = st.file_uploader("Upload DSP export CSV", type="csv", key="perf_upload")
    if perf_file is not None:
        try:
            perf_df = pd.read_csv(perf_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            _record_data_health(perf_file.name, [{"issue": "unreadable_file", "detail": str(e)}])
            perf_df = None

        if perf_df is not None:
            check = upload.validate_daily_performance_csv(perf_df)
            if check["status"] == "ok":
                st.success(f"File looks good — {check['rows']} row(s) ready to load.")
                if st.button("Load this DSP export", type="primary"):
                    result = upload.load_daily_performance_csv(perf_df)
                    if result["status"] == "loaded":
                        st.success(f"Loaded {result['rows']} DSP export rows.")
                        st.rerun()
                    else:
                        st.error(f"{len(result['issues'])} problem(s) found:")
                        st.dataframe(result["issues"], use_container_width=True)
                        _record_data_health(perf_file.name, result["issues"], result["rows"])
            else:
                st.error(f"{len(check['issues'])} problem(s) found — fix the file and re-upload:")
                st.dataframe(check["issues"], use_container_width=True)
                _record_data_health(perf_file.name, check["issues"], check["rows"])

    with st.expander("Expected DSP export columns"):
        st.code(", ".join(upload.DAILY_PERFORMANCE_COLUMNS.keys()))

    st.divider()
    st.header("3. QA checklist")

    checklist_file = st.file_uploader("Upload QA checklist CSV", type="csv", key="checklist_upload")
    if checklist_file is not None:
        try:
            checklist_df = pd.read_csv(checklist_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            _record_data_health(checklist_file.name, [{"issue": "unreadable_file", "detail": str(e)}])
            checklist_df = None

        if checklist_df is not None:
            check = upload.validate_qa_checklist_csv(checklist_df)
            if check["status"] == "ok":
                st.success(f"File looks good — {check['rows']} rule(s) ready to load.")
                if st.button("Load this QA checklist", type="primary"):
                    result = upload.load_qa_checklist_csv(checklist_df)
                    st.success(f"Loaded {result['rows']} agreed QA rule(s).")
                    st.rerun()
            else:
                st.error(f"{len(check['issues'])} problem(s) found — fix the file and re-upload:")
                st.dataframe(check["issues"], use_container_width=True)
                _record_data_health(checklist_file.name, check["issues"], check["rows"])

    with st.expander("Expected QA checklist columns"):
        st.code(", ".join(upload.QA_CHECKLIST_COLUMNS.keys()) + ", compare_field, param (optional)")
        st.caption(
            "check_type: not_null, positive_number, in_set (param = \"|\"-separated values), "
            "date_order (compare_field = the later date column), matches_dsp (compare_field = "
            "matching DSP export column)."
        )

    st.divider()
    st.header("4. Pacing doc")

    pacing_file = st.file_uploader("Upload pacing doc CSV", type="csv", key="pacing_upload")
    if pacing_file is not None:
        try:
            pacing_df = pd.read_csv(pacing_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            _record_data_health(pacing_file.name, [{"issue": "unreadable_file", "detail": str(e)}])
            pacing_df = None

        if pacing_df is not None:
            check = upload.validate_pacing_doc_csv(pacing_df)
            if check["status"] == "ok":
                st.success(f"File looks good — {check['rows']} metric(s) ready to load.")
                if st.button("Load this pacing doc", type="primary"):
                    result = upload.load_pacing_doc_csv(pacing_df)
                    st.success(f"Loaded {result['rows']} agreed pacing rule(s).")
                    st.rerun()
            else:
                st.error(f"{len(check['issues'])} problem(s) found — fix the file and re-upload:")
                st.dataframe(check["issues"], use_container_width=True)
                _record_data_health(pacing_file.name, check["issues"], check["rows"])

    with st.expander("Expected pacing doc columns"):
        st.code(", ".join(upload.PACING_RULES_COLUMNS.keys()) + ", comparison (optional)")
        st.caption("applies_to: budget_pace (threshold = multiple of expected pace) or "
                   "tracking_gap (threshold = min clicks before zero conversions is suspicious).")

    st.divider()
    st.header("Active run")
    st.caption("Every upload below creates its own run; pick which one the tabs show.")
    try:
        _runs = real_governance.list_runs()
    except Exception:
        _runs = [{"run_id": "provided-files"}]
    _run_ids = [r["run_id"] for r in _runs]
    _default_idx = _run_ids.index(st.session_state.get("active_run_id", "provided-files")) if \
        st.session_state.get("active_run_id", "provided-files") in _run_ids else 0
    st.session_state["active_run_id"] = st.selectbox(
        "Run", _run_ids, index=_default_idx,
        format_func=lambda rid: rid if rid != "provided-files" else "provided-files (real client files)",
    )

    st.divider()
    st.header("0. Real client files (agentcore/data/provided/)")
    st.caption(
        "Loads the real media brief, DSP SDF export, and QA checklist already "
        "on disk — matches media plan lines to DSP insertion orders with a "
        "confidence score and method you can verify, then runs the real "
        "checklist against every match."
    )
    if st.button("Ingest provided files", type="primary"):
        with st.spinner("Matching media plan lines to DSP insertion orders..."):
            result = _run_safely(provided_data.ingest_provided_files,
                                  friendly="Could not ingest the provided files.")
        if result is not None:
            st.session_state["ingest_result"] = result
            st.rerun()
    if "ingest_result" in st.session_state:
        r = st.session_state["ingest_result"]
        st.success(
            f"{r['media_plan_lines_purchased']} of {r['media_plan_lines']} media plan lines "
            f"were actually purchased; matched against {r['dsp_insertion_orders']} DSP insertion order(s)."
        )

    st.caption(
        "Or run both workflows end to end (QA, pacing, synthetic anomaly "
        "detection) and fill the approval queue in one step. Tries the "
        "deployed AgentCore runtime first, falls back to the local agent "
        "if that call fails."
    )
    if st.button("▶️ Run full review", type="primary"):
        with st.spinner("Running QA, pacing, and anomaly detection, then filling the approval queue..."):
            from agentcore_client import invoke_orchestrator

            def _local_full_review_agent():
                from model.load import load_model
                from agents import SPECIALIST_TOOLS
                from strands import Agent
                return Agent(
                    model=load_model(),
                    system_prompt="You are the Campaign QA and Monitoring Copilot. "
                                  "When asked to run a full review, call run_full_review "
                                  "and report its result summary.",
                    tools=SPECIALIST_TOOLS,
                )

            outcome = _run_safely(
                invoke_orchestrator,
                "Run a full review of the real client files now and report the summary "
                "(QA fails, pacing lines checked, monitoring findings, approval queue totals).",
                _local_full_review_agent,
                friendly="Could not run the full review (AgentCore and the local fallback both failed).",
            )
        if outcome is not None:
            response, path_used = outcome
            st.session_state["full_review_result"] = {"response": response, "path_used": path_used}
            st.rerun()
    if "full_review_result" in st.session_state:
        r = st.session_state["full_review_result"]
        st.success(f"Ran via **{r['path_used']}**:")
        st.write(r["response"])

    st.divider()
    st.header("Or: use sample data")
    num_li = st.slider("Line items", 3, 10, 6)
    if st.button("Generate sample campaign"):
        summary = synthetic_data.generate(num_line_items=num_li)
        st.session_state["last_summary"] = summary
        st.success(f"Generated {summary['campaign']} ({len(summary['line_items'])} line items)")
    if "last_summary" in st.session_state:
        with st.expander("Injected ground-truth errors (for eval)"):
            st.json(st.session_state["last_summary"]["injected_ground_truth_errors"])

    st.divider()
    st.header("Data health")
    _health_log = st.session_state.get("data_health_log", [])
    if not _health_log:
        st.caption("No upload problems this session — every file loaded cleanly.")
    else:
        st.caption(f"{len(_health_log)} upload(s) had problems — shown newest first.")
        for entry in reversed(_health_log):
            rows_note = f", {entry['rows_seen']} row(s) seen" if entry["rows_seen"] is not None else ""
            with st.expander(f"⚠️ {entry['time']} — {entry['file']}{rows_note}"):
                st.dataframe(entry["issues"], use_container_width=True)

    st.divider()
    st.header("Reset demo")
    st.caption(
        "Clears the approval queue and audit log (DynamoDB) for a clean live "
        "demo run — the reset itself is recorded as the one audit entry left "
        "behind. Media plan / DSP data in DuckDB is untouched."
    )
    _pending_writes = _run_safely(real_governance.list_pending_writes,
                                   friendly="Could not check for locally-queued writes.") or []
    if _pending_writes:
        st.warning(f"{len(_pending_writes)} write(s) are queued locally because DynamoDB was "
                   "unavailable when they were attempted — they have not been lost.")
        if st.button("Retry syncing those now"):
            flush_result = _run_safely(real_governance.flush_pending_writes,
                                        friendly="Could not sync the locally-queued writes.")
            if flush_result is not None:
                st.success(f"Synced {flush_result['flushed']}; {flush_result['still_pending']} still pending.")
                st.rerun()
    if st.session_state.get("confirm_reset_demo"):
        st.warning("This will permanently clear every approval-queue item and audit entry. Are you sure?")
        cc1, cc2 = st.columns(2)
        if cc1.button("Yes, reset now", type="primary"):
            result = _run_safely(real_governance.reset_demo, friendly="Could not reset the demo state.")
            st.session_state["confirm_reset_demo"] = False
            if result is not None:
                st.success(f"Reset complete — cleared {result['cleared_queue_items']} queue item(s) "
                           f"and {result['cleared_audit_entries']} audit entr(y/ies).")
                st.rerun()
        if cc2.button("Cancel"):
            st.session_state["confirm_reset_demo"] = False
            st.rerun()
    else:
        if st.button("🧹 Reset demo"):
            st.session_state["confirm_reset_demo"] = True
            st.rerun()

_no_data_loaded = not has_plan() and not has_real_data()

def has_real_monitoring() -> bool:
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) AS n FROM pacing_results").fetchdf().iloc[0]["n"]
    conn.close()
    return n > 0


tabs = ["Generic Upload"]
tabs += ["Real Data QA"] if has_real_data() else []
tabs += ["Real Data Monitoring"] if has_real_data() else []
tabs += ["Approval Queue", "Audit Log"] if has_real_data() else []
tabs += ["Real Data Evaluation"] if has_real_data() else []
tabs += ["Overview", "Pre-Launch QA", "Daily Monitoring", "Governance Queue", "Evaluation", "Copilot Chat"]
_tab_objs = st.tabs(tabs)
_tab_map = dict(zip(tabs, _tab_objs))
tab_overview = _tab_map["Overview"]
tab_qa = _tab_map["Pre-Launch QA"]
tab_monitor = _tab_map["Daily Monitoring"]
tab_governance = _tab_map["Governance Queue"]
tab_eval = _tab_map["Evaluation"]
tab_chat = _tab_map["Copilot Chat"]

# ---- Generic Upload (works on ANY media plan / DSP export layout) -----------
with _tab_map["Generic Upload"]:
    from specialists import column_mapping, generic_pipeline

    st.caption(
        "Upload any media plan + DSP export — any column names, any sheet, a "
        "metadata header block, a totals footer, any currency/date format. "
        "Columns are auto-mapped to our canonical schema (exact match, then "
        "fuzzy, then Haiku for leftovers) with a confidence score; low-"
        "confidence or missing-required fields must be confirmed before the "
        "pipeline runs. A confirmed mapping is saved and reused automatically "
        "next time this exact column layout shows up."
    )

    def _mapping_editor(file_type: str, ing: dict, state_key: str):
        st.write(f"**Detected columns** ({ing['row_count']} data row(s), header row {ing['header_row']}"
                 + (f", sheet '{ing['sheet_used']}'" if ing.get("sheet_used") else "") + "):")
        st.code(", ".join(ing["columns"]))
        if ing["from_saved_profile"]:
            st.success("Matched a previously-confirmed mapping profile for this exact column set — no confirmation needed.")

        edited = []
        for m in ing["mapping"]:
            cols = st.columns([2, 3, 2, 2])
            cols[0].markdown(f"**{m['canonical_field']}**" + (" *(required)*" if m["required"] else ""))
            options = ["(none)"] + ing["columns"]
            default_val = m["matched_column"] if m["matched_column"] in ing["columns"] else "(none)"
            chosen = cols[1].selectbox(
                "Source column", options, index=options.index(default_val),
                key=f"{state_key}-{m['canonical_field']}", label_visibility="collapsed",
            )
            cols[2].caption(f"{m['method']}, conf. {m['confidence']:.2f}")
            flagged = m["needs_confirmation"] and not ing["from_saved_profile"]
            cols[3].markdown("⚠️ needs confirmation" if flagged else "✅")
            edited.append({**m, "matched_column": None if chosen == "(none)" else chosen})
        return edited

    mp_upload = st.file_uploader("Media plan (any layout) — CSV or XLSX", key="generic_mp_upload")
    dsp_upload = st.file_uploader("DSP export (any layout) — CSV or XLSX", key="generic_dsp_upload")
    checklist_upload = st.file_uploader(
        "QA checklist (optional) — CSV, columns: rule_id, field, compare_field, check_type, param, severity, description",
        type="csv", key="generic_checklist_upload",
    )
    if checklist_upload is not None:
        checklist_df = _run_safely(pd.read_csv, checklist_upload, friendly="Could not read the QA checklist CSV.")
        st.session_state["generic_checklist_df"] = checklist_df
    if checklist_upload is None:
        st.session_state["generic_checklist_df"] = None
    if st.session_state.get("generic_checklist_df") is not None:
        st.success(f"✅ {len(st.session_state['generic_checklist_df'])} agreed rule(s) loaded from your checklist — "
                   "these will be used instead of the generic check set.")
    else:
        st.caption("ℹ️ No QA checklist uploaded — the generic check set (budget/dates/status/currency/format/"
                   "targeting) will be used instead.")

    if mp_upload is not None and st.session_state.get("generic_mp_filename") != mp_upload.name:
        try:
            st.session_state["generic_mp_ing"] = generic_pipeline.ingest_and_map(
                mp_upload.getvalue(), mp_upload.name, "media_plan")
            st.session_state["generic_mp_filename"] = mp_upload.name
        except Exception as e:
            st.error(f"Could not read media plan: {e}")
            _record_data_health(mp_upload.name, [{"issue": "generic_ingest_failed", "detail": str(e)}])

    if dsp_upload is not None and st.session_state.get("generic_dsp_filename") != dsp_upload.name:
        try:
            st.session_state["generic_dsp_ing"] = generic_pipeline.ingest_and_map(
                dsp_upload.getvalue(), dsp_upload.name, "dsp_export")
            st.session_state["generic_dsp_filename"] = dsp_upload.name
        except Exception as e:
            st.error(f"Could not read DSP export: {e}")
            _record_data_health(dsp_upload.name, [{"issue": "generic_ingest_failed", "detail": str(e)}])

    mp_ing = st.session_state.get("generic_mp_ing")
    dsp_ing = st.session_state.get("generic_dsp_ing")

    mp_mapping = dsp_mapping = None
    if mp_ing:
        st.subheader("Media plan column mapping")
        mp_mapping = _mapping_editor("media_plan", mp_ing, "mp")
    if dsp_ing:
        st.subheader("DSP export column mapping")
        dsp_mapping = _mapping_editor("dsp_export", dsp_ing, "dsp")

    if mp_mapping and dsp_mapping:
        mp_missing_required = [m["canonical_field"] for m in mp_mapping if m["required"] and not m["matched_column"]]
        dsp_missing_required = [m["canonical_field"] for m in dsp_mapping if m["required"] and not m["matched_column"]]
        if mp_missing_required or dsp_missing_required:
            st.error(f"Missing required field mapping — media plan: {mp_missing_required or 'none'}, "
                     f"DSP export: {dsp_missing_required or 'none'}. Pick a source column above before confirming.")
        else:
            confirmed_by = st.text_input("Your name (recorded in the audit log as who confirmed this mapping)",
                                          key="generic_confirmed_by", value="workshop user")
            if st.button("✅ Confirm mapping and run pipeline", type="primary", disabled=not confirmed_by.strip()):
                def _confirm_and_run():
                    run_id = generic_pipeline.new_run_id("generic")
                    generic_pipeline.create_run(run_id, "generic", mp_ing["filename"], dsp_ing["filename"])
                    generic_pipeline.confirm_mapping(run_id, "media_plan", mp_ing["columns"], mp_mapping, confirmed_by)
                    generic_pipeline.confirm_mapping(run_id, "dsp_export", dsp_ing["columns"], dsp_mapping, confirmed_by)
                    mp_mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_mapping)
                    dsp_mapped_df = column_mapping.apply_mapping(dsp_ing["dataframe"], dsp_mapping)
                    result = generic_pipeline.run_generic_pipeline(
                        run_id, mp_mapped_df, dsp_mapped_df,
                        checklist_df=st.session_state.get("generic_checklist_df"),
                    )
                    return run_id, result

                with st.spinner("Confirming mapping, matching lines, running QA/pacing/monitoring..."):
                    outcome = _run_safely(_confirm_and_run, friendly="Could not run the pipeline on this mapping.")
                if outcome is not None:
                    run_id, result = outcome
                    st.session_state["generic_run_result"] = result
                    st.session_state["active_run_id"] = run_id
                    st.rerun()

    if "generic_run_result" in st.session_state:
        r = st.session_state["generic_run_result"]
        if r["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE:
            st.caption(f"✅ Used **{r['rules_applied']} agreed rule(s)** from the uploaded QA checklist.")
        else:
            st.caption(f"ℹ️ No QA checklist uploaded for this run — used the **{r['rules_applied']} generic "
                       "check(s)** (canonical fields) instead.")
        st.success(
            f"Run **{r['run_id']}** complete: {r['media_plan_lines']} MP line(s), {r['dsp_lines']} DSP line(s), "
            f"{r['matched_lines']} matched; {r['qa_fails']} of {r['qa_findings']} QA checks failed; "
            f"{r['pacing_lines']} line(s) paced; {r['monitoring_findings']} monitoring finding(s); "
            f"{r['approval_queue']['newly_queued']} new item(s) queued for approval."
        )
        if r["warnings"]:
            with st.expander(f"⚠️ {len(r['warnings'])} normalization warning(s)"):
                st.dataframe(r["warnings"], use_container_width=True)
        st.info(f"Switch \"Active run\" in the sidebar to **{r['run_id']}** to see it in the QA/Monitoring/"
                "Approval Queue/Audit Log/Evaluation tabs (already selected).")

# ---- Real Data QA (Phase 1) --------------------------------------------------
if has_real_data():
    with _tab_map["Real Data QA"]:
        _run_id = st.session_state.get("active_run_id", "provided-files")
        st.caption(f"Showing run: **{_run_id}**")
        conn = get_conn()
        matches = conn.execute(
            "SELECT * FROM provided_mp_dsp_match WHERE run_id = ? ORDER BY confidence DESC NULLS LAST", [_run_id]
        ).fetchdf()
        findings = conn.execute("SELECT * FROM provided_qa_findings WHERE run_id = ?", [_run_id]).fetchdf()
        conn.close()

        purchased = matches[matches["planned_budget"] > 0]
        unmatched_lines = purchased[purchased["io_id"].isna()]
        unmatched_mp_ids = set(unmatched_lines["mp_row_id"])
        lines_matched = lines_with_findings = findings[~findings["mp_row_id"].isin(unmatched_mp_ids)]["mp_row_id"].nunique()

        fails = findings[findings["status"] == "fail"].copy()
        passes = findings[findings["status"] == "pass"].copy()
        gaps = findings[findings["status"] == "cant_check"].copy()
        # "No matched DSP record" blocks all 48 rules for an unmatched line for a
        # different reason than a real data gap (missing field in a file we do
        # have) — that's already covered by the "Unmatched MP lines" tile and the
        # match table, so it's excluded here to keep one row per genuine data gap.
        gaps_matched = gaps[~gaps["mp_row_id"].isin(unmatched_mp_ids)]
        gap_groups = (
            gaps_matched.groupby(["rule_id", "level", "description", "unlocked_by"])["mp_row_id"]
            .nunique().reset_index(name="lines_affected")
        ) if not gaps_matched.empty else gaps_matched

        # ---- Summary tiles ----
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Fails", len(fails))
        t2.metric("Passes", len(passes))
        t3.metric("Data gaps", len(gap_groups))
        t4.metric("Unmatched MP lines", len(unmatched_lines))

        # ---- 1. Fails first, as the headline — one card per rule, all affected
        # lines listed inside it ----
        n_fail_rules = fails["rule_id"].nunique() if not fails.empty else 0
        st.subheader(f"🔴 Failures — {n_fail_rules} rule(s), {len(fails)} line-level issue(s)")
        if fails.empty:
            st.success("No failures — every checkable rule passed.")
        else:
            severity_rank = {"high": 0, "medium": 1, "low": 2}
            fails["_rank"] = fails["severity"].map(severity_rank).fillna(1)
            rule_order = (
                fails.groupby("rule_id")["_rank"].min().sort_values().index
            )
            for rule_id in rule_order:
                group = fails[fails["rule_id"] == rule_id].sort_values("mp_row_id")
                first = group.iloc[0]
                color = STATUS_CRITICAL if first["severity"] == "high" else STATUS_WARNING
                with st.container(border=True):
                    st.markdown(
                        f"<span style='color:{color}'>● {first['severity'].upper()}</span> "
                        f"**Rule {rule_id} ({first['level']})** — {first['description']} "
                        f"· affects {len(group)} line(s)",
                        unsafe_allow_html=True,
                    )
                    for _, row in group.iterrows():
                        st.markdown(
                            "---\n"
                            f"**Line** `{row['mp_row_id']}`" + (f" / IO `{row['io_id']}`" if pd.notna(row["io_id"]) else "")
                        )
                        cc1, cc2, cc3 = st.columns(3)
                        cc1.markdown(f"**Expected:** {row['expected']}")
                        cc2.markdown(f"**Actual:** {row['actual']}")
                        cc3.markdown(f"**Evidence:** {row['evidence']}")
                        st.markdown(f"**Suggested fix:** {row['fix']}")

        st.divider()

        # ---- 2. Data gaps, collapsed by rule ----
        st.subheader(f"🟡 Data gaps — {len(gap_groups)} rule(s) can't be checked yet")
        st.caption("What extra data would unlock each of these checks, grouped once per rule rather than once per line.")
        if not unmatched_lines.empty:
            st.warning(
                f"{len(unmatched_lines)} purchased line(s) have no matched DSP record at all "
                f"({', '.join(unmatched_lines['mp_row_id'])}) — all 48 rules are blocked for those "
                "lines for that reason alone. See \"Unmatched MP lines\" above and the match table "
                "below, not the rule-by-rule gaps here."
            )
        if gap_groups.empty:
            st.success("No data gaps on matched lines — every rule had enough information to evaluate.")
        else:
            gap_groups["applies_to"] = gap_groups["lines_affected"].apply(
                lambda n: f"all {lines_matched} matched lines" if n == lines_matched else f"{n} of {lines_matched} matched lines"
            )
            st.dataframe(
                gap_groups[["rule_id", "level", "description", "unlocked_by", "applies_to"]]
                .sort_values("rule_id").rename(columns={"unlocked_by": "would be unlocked by"}),
                use_container_width=True, hide_index=True,
            )

        st.divider()

        # ---- 3. Passes, collapsed to a count + expandable list ----
        st.subheader(f"🟢 Passes — {len(passes)} rule checks cleared")
        with st.expander(f"Show all {len(passes)} passing checks"):
            st.dataframe(
                passes[["rule_id", "level", "description", "expected", "actual", "evidence", "mp_row_id", "io_id"]]
                .sort_values("rule_id"),
                use_container_width=True, hide_index=True,
            )

        st.divider()

        # ---- Match table, for verifying the matches behind the findings above ----
        st.subheader("Media plan ↔ DSP insertion order matches")
        st.caption(
            "Every media plan line that was actually purchased ($0-budget options are "
            "excluded), with the DSP insertion order it was matched to, a confidence "
            "score, and the exact method used — verify before trusting any finding above."
        )

        def _confidence_color(row):
            if pd.isna(row["confidence"]):
                return [""] * len(row)
            c = row["confidence"]
            color = STATUS_GOOD if c >= 0.8 else (STATUS_WARNING if c >= 0.55 else STATUS_CRITICAL)
            return [f"color: {color}" if col == "confidence" else "" for col in row.index]

        st.dataframe(
            matches.style.apply(_confidence_color, axis=1),
            use_container_width=True,
        )

# ---- Real Data Monitoring (Phase 2) -----------------------------------------
if has_real_data():
    with _tab_map["Real Data Monitoring"]:
        st.caption(
            "Pacing is computed live from real DSP delivery (pacing doc) against the real "
            "media plan budget and flight dates. Daily history below is **SYNTHETIC** — none "
            "of the provided files contain day-by-day delivery, only point-in-time snapshots."
        )
        if st.button("Run pacing + anomaly detection", type="primary"):
            def _run_pacing_and_monitoring():
                from specialists import pacing_engine, synthetic_monitoring
                pacing_engine.run_pacing_check()
                synthetic_monitoring.run_monitoring()

            with st.spinner("Computing pacing and generating/detecting synthetic daily history (calls Sonnet per finding)..."):
                outcome = _run_safely(_run_pacing_and_monitoring,
                                       friendly="Could not run pacing + anomaly detection.")
            if outcome is not None:
                st.rerun()

        _run_id = st.session_state.get("active_run_id", "provided-files")
        st.caption(f"Showing run: **{_run_id}**")
        if not has_real_monitoring():
            st.info("Click \"Run pacing + anomaly detection\" to compute this.")
        else:
            import json as _json

            conn = get_conn()
            pacing = conn.execute("SELECT * FROM pacing_results WHERE run_id = ?", [_run_id]).fetchdf()
            daily = conn.execute(
                "SELECT * FROM synthetic_daily_history WHERE run_id = ? ORDER BY io_id, day_index", [_run_id]
            ).fetchdf()
            answer_key = conn.execute("SELECT * FROM synthetic_answer_key WHERE run_id = ?", [_run_id]).fetchdf()
            findings = conn.execute("SELECT * FROM monitoring_findings WHERE run_id = ?", [_run_id]).fetchdf()
            conn.close()

            # Every (io_id, date) flagged by ANY finding — used both to mark chart
            # points and to exclude anomalous days when computing a clean baseline
            # for the action feed below.
            anomaly_by_day = {}
            for _, f in findings.iterrows():
                for d in _json.loads(f["evidence_days"]):
                    anomaly_by_day[(f["io_id"], d["date"])] = f["anomaly_type"]

            # ---- 1. Pacing table ----
            st.subheader("📊 Pacing (real data)")
            if not pacing.empty:
                st.caption(f"Source: {pacing.iloc[0]['source']}")
                st.code(pacing.iloc[0]["formula"] + "\nThresholds: " + pacing.iloc[0]["thresholds"], language=None)

            def _status_color(row):
                color = {"On pace": STATUS_GOOD, "Caution — underpacing": STATUS_WARNING,
                         "Underdelivering": STATUS_CRITICAL}.get(row["status"], "")
                return [f"color: {color}; font-weight: 600" if col == "status" else "" for col in row.index]

            st.dataframe(
                pacing[["mp_row_id", "io_id", "budget", "flight_start", "flight_end", "spend_to_date",
                        "expected_spend_to_date", "pacing_ratio", "status", "evidence"]]
                .style.apply(_status_color, axis=1),
                use_container_width=True, hide_index=True,
            )

            st.divider()

            # ---- 2. Charts: daily metric with rolling baseline band + anomalies marked ----
            st.subheader("📈 Daily delivery (SYNTHETIC) with anomalies")
            if daily.empty:
                st.info("No synthetic daily history (no matched line item to generate it for).")
            else:
                import plotly.graph_objects as go

                metric = st.selectbox("Metric", ["spend", "impressions", "clicks", "conversions", "ctr", "cpa"], index=0)
                io_options = sorted(daily["io_id"].unique())
                for io_id in io_options:
                    series = daily[daily["io_id"] == io_id].sort_values("day_index")
                    s = series[metric]
                    baseline_mean = s.shift(1).rolling(7, min_periods=3).mean()
                    baseline_std = s.shift(1).rolling(7, min_periods=3).std()
                    upper, lower = baseline_mean + 2.5 * baseline_std, baseline_mean - 2.5 * baseline_std

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=series["date"], y=upper, mode="lines", line=dict(width=0),
                                              showlegend=False, hoverinfo="skip"))
                    fig.add_trace(go.Scatter(x=series["date"], y=lower, mode="lines", line=dict(width=0),
                                              fill="tonexty", fillcolor="rgba(106,76,226,0.12)",
                                              name="Rolling baseline band (±2.5σ)"))
                    fig.add_trace(go.Scatter(x=series["date"], y=s, mode="lines+markers", name=metric,
                                              line=dict(color=COLOR_TARGETING, width=2), marker=dict(size=5)))

                    flagged = series[series.apply(lambda r: (r["io_id"], r["date"]) in anomaly_by_day, axis=1)]
                    if not flagged.empty:
                        fig.add_trace(go.Scatter(
                            x=flagged["date"], y=flagged[metric], mode="markers+text", name="Anomaly",
                            marker=dict(symbol="star", size=14, color=STATUS_CRITICAL,
                                        line=dict(width=1, color="white")),
                            text=[anomaly_by_day[(r["io_id"], r["date"])] for _, r in flagged.iterrows()],
                            textposition="top center",
                        ))

                    fig.update_layout(
                        title=f"Io Id {io_id} — {metric} (SYNTHETIC)", height=320,
                        yaxis_title=metric, xaxis_title="", showlegend=True,
                        margin=dict(t=40, b=20),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with st.expander("Show raw daily data (table view)"):
                    st.dataframe(daily, use_container_width=True, hide_index=True)
                with st.expander("Show planted anomaly answer key (SYNTHETIC ground truth)"):
                    st.dataframe(answer_key, use_container_width=True, hide_index=True)

            st.divider()

            # ---- 3. Action feed ----
            st.subheader(f"🔔 Action feed — {len(findings)} grouped finding(s) (no approvals queued yet)")
            if findings.empty:
                st.success("No anomalies detected.")
            else:
                def _is_missing(v):
                    return v is None or (isinstance(v, float) and pd.isna(v))

                def _fmt_money(v):
                    return "n/a" if _is_missing(v) else f"${v:,.0f}"

                def _fmt_pct(v):
                    return "n/a" if _is_missing(v) else f"{v:.2%}"

                for _, f in findings.iterrows():
                    flagged_days = _json.loads(f["evidence_days"]) if isinstance(f["evidence_days"], str) else f["evidence_days"]
                    # Baseline = this line item's own non-anomalous days (excludes
                    # every day flagged by ANY finding, not just this one) — never
                    # a flagged day, so "expected" never equals "actual".
                    clean = daily[(daily["io_id"] == f["io_id"])
                                  & (~daily.apply(lambda r: (r["io_id"], r["date"]) in anomaly_by_day, axis=1))]
                    baseline = {"spend": clean["spend"].median(), "ctr": clean["ctr"].median(),
                                "cpa": clean["cpa"].median()} if not clean.empty else {"spend": None, "ctr": None, "cpa": None}
                    valid_cpas = [d["cpa"] for d in flagged_days if not _is_missing(d["cpa"])]
                    actual = {"spend": sum(d["spend"] for d in flagged_days) / len(flagged_days),
                              "ctr": sum(d["ctr"] for d in flagged_days) / len(flagged_days),
                              "cpa": (sum(valid_cpas) / len(valid_cpas)) if valid_cpas else None}
                    with st.container(border=True):
                        st.markdown(
                            f"<span style='color:{STATUS_CRITICAL}'>●</span> "
                            f"**{f['anomaly_type'].replace('_', ' ').title()}** · Io Id `{f['io_id']}` "
                            f"· first seen {f['first_seen']}, last seen {f['last_seen']}, {f['occurrence_count']} day(s) "
                            f"· detector: {f['detector']}",
                            unsafe_allow_html=True,
                        )
                        st.caption(f["description"] + "  (SYNTHETIC data)")
                        cc1, cc2 = st.columns(2)
                        cc1.markdown(f"**Expected (baseline, non-anomalous days):** spend {_fmt_money(baseline['spend'])}, "
                                     f"CTR {_fmt_pct(baseline['ctr'])}, CPA {_fmt_money(baseline['cpa'])}")
                        cc2.markdown(f"**Actual (avg over flagged day(s)):** spend {_fmt_money(actual['spend'])}, "
                                     f"CTR {_fmt_pct(actual['ctr'])}, CPA {_fmt_money(actual['cpa'])}")
                        st.markdown(f"**Evidence:** {f['occurrence_count']} day(s) between {f['first_seen']} and {f['last_seen']} "
                                    f"(synthetic_daily_history, Io Id {f['io_id']})")
                        st.markdown(f"**Likely cause:** {f['likely_cause']}")
                        st.markdown(f"**Recommended action:** {f['recommended_action']}")

# ---- Approval Queue (Phase 3) -----------------------------------------------
if has_real_data():
    with _tab_map["Approval Queue"]:
        st.caption(
            "One queue for every QA fail (Workflow 1) and every monitoring "
            "recommendation (Workflow 2). Nothing changes without a human "
            "decision here — approving only marks an item \"Approved - ready "
            "to apply\"; nothing is pushed to the live DSP. Every decision "
            "requires a reason and is written to the DynamoDB audit log."
        )
        _run_id = st.session_state.get("active_run_id", "provided-files")
        st.caption(f"Showing run: **{_run_id}**")
        try:
            queue = real_governance.list_queue(run_id=_run_id)
        except Exception as e:
            queue = None
            st.error(f"Could not reach the DynamoDB approval queue: {e}")

        if queue is not None:
            pending = [i for i in queue if i["status"] == real_governance.STATUS_PENDING]
            decided = [i for i in queue if i["status"] != real_governance.STATUS_PENDING]

            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Pending", len(pending))
            t2.metric("Senior approval required", sum(1 for i in pending if i["risk_tier"] == "Senior approval required"))
            t3.metric("Approved", sum(1 for i in queue if i["status"] == real_governance.STATUS_APPROVED))
            t4.metric("Rejected", sum(1 for i in queue if i["status"] == real_governance.STATUS_REJECTED))

            st.subheader(f"Pending — {len(pending)}")
            if not pending:
                st.success("Nothing pending. Click \"Run full review\" in the sidebar to (re)fill the queue.")
            for item in pending:
                tier_color = STATUS_CRITICAL if item["risk_tier"] == "Senior approval required" else STATUS_WARNING
                with st.container(border=True):
                    st.markdown(
                        f"**{item['source']}** · {item['line_item']} · "
                        f"<span style='color:{tier_color}'>● {item['risk_tier']}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(item["risk_reason"])
                    st.markdown(f"**Finding:** {item['finding']}")
                    cc1, cc2 = st.columns(2)
                    cc1.markdown(f"**Expected:** {item['expected']}")
                    cc2.markdown(f"**Actual:** {item['actual']}")
                    st.markdown(f"**Evidence:** {item['evidence']}")
                    st.markdown(f"**Proposed change:** {item['proposed_change']}")
                    st.markdown(f"**Expected impact:** {item['expected_impact']}")
                    reason = st.text_input("Reason (required to approve or reject)", key=f"reason-{item['queue_id']}")
                    cc3, cc4 = st.columns(2)
                    if cc3.button("✅ Approve", key=f"approve-{item['queue_id']}", disabled=not reason.strip()):
                        decision = _run_safely(real_governance.decide, item["queue_id"], True, reason,
                                                friendly="Could not record the approval.")
                        if decision and decision["status"] == "queued_locally":
                            st.warning(decision["warning"])
                        if decision is not None:
                            st.rerun()
                    if cc4.button("❌ Reject", key=f"reject-{item['queue_id']}", disabled=not reason.strip()):
                        decision = _run_safely(real_governance.decide, item["queue_id"], False, reason,
                                                friendly="Could not record the rejection.")
                        if decision and decision["status"] == "queued_locally":
                            st.warning(decision["warning"])
                        if decision is not None:
                            st.rerun()

            st.divider()
            st.subheader(f"Decided — {len(decided)}")
            with st.expander(f"Show {len(decided)} decided item(s)"):
                if decided:
                    st.dataframe(
                        pd.DataFrame(decided)[["queue_id", "source", "line_item", "finding", "risk_tier",
                                                "status", "reason", "actor", "decided_at"]],
                        use_container_width=True, hide_index=True,
                    )
                else:
                    st.info("No decisions recorded yet.")

# ---- Audit Log (Phase 3) -----------------------------------------------------
if has_real_data():
    with _tab_map["Audit Log"]:
        st.caption(
            "Every proposal and every Approve/Reject decision, written to "
            "DynamoDB (timestamp, actor, source file, finding, evidence, "
            "proposed action, decision, reason) — filterable and exportable."
        )
        _run_id = st.session_state.get("active_run_id", "provided-files")
        st.caption(f"Showing run: **{_run_id}**")
        try:
            log = real_governance.list_audit_log(run_id=_run_id)
        except Exception as e:
            log = None
            st.error(f"Could not reach the DynamoDB audit log: {e}")

        if log is not None:
            if not log:
                st.info("No audit entries yet — run full review or make a decision in the Approval Queue tab.")
            else:
                log_df = pd.DataFrame(log)[["timestamp", "actor", "source_file", "finding_id",
                                             "decision", "reason", "proposed_action", "evidence"]]
                decisions = sorted(log_df["decision"].unique())
                picked = st.multiselect("Filter by decision", decisions, default=decisions)
                filtered = log_df[log_df["decision"].isin(picked)]
                st.dataframe(filtered, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Export to CSV", filtered.to_csv(index=False),
                    file_name="campaignqa_audit_log.csv", mime="text/csv",
                )

# ---- Real Data Evaluation (Step 6.2) -----------------------------------------
if has_real_data():
    with _tab_map["Real Data Evaluation"]:
        _run_id = st.session_state.get("active_run_id", "provided-files")
        st.caption(f"Showing run: **{_run_id}**")
        st.subheader("🎯 Anomaly detection vs. answer key")
        st.caption("Evaluated on synthetic labelled data — the daily delivery history "
                   "anomaly_detect runs against is generated, with known anomalies planted "
                   "and saved to an answer key before detection runs.")
        try:
            anomaly_eval = evaluation_real.evaluate_anomalies_against_answer_key(run_id=_run_id)
        except Exception as e:
            anomaly_eval = None
            st.error(f"Could not evaluate anomaly detection: {e}")

        if anomaly_eval is not None:
            if anomaly_eval["status"] == "no_answer_key":
                st.info("No answer key yet — run anomaly_detect (or Run full review) first.")
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Planted anomalies", anomaly_eval["planted"])
                c2.metric("Caught", anomaly_eval["caught"])
                c3.metric("Precision", f"{anomaly_eval['precision']:.0%}" if anomaly_eval["precision"] is not None else "—")
                c4.metric("Recall", f"{anomaly_eval['recall']:.0%}" if anomaly_eval["recall"] is not None else "—")

                st.markdown(f"**Misses ({len(anomaly_eval['misses'])})** — planted anomalies not caught by any finding:")
                if anomaly_eval["misses"]:
                    st.dataframe(pd.DataFrame(anomaly_eval["misses"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("None — every planted anomaly was caught.")

                st.markdown(f"**False positives ({len(anomaly_eval['false_positives'])})** — flagged but not planted:")
                if anomaly_eval["false_positives"]:
                    st.dataframe(pd.DataFrame(anomaly_eval["false_positives"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("None.")

        st.divider()
        st.subheader("🗂️ QA fails vs. known setup issue categories")
        st.caption(
            "The 'Expected Errors & Incidents' sheet is a free-text list of error "
            "CATEGORIES, not a per-rule pass/fail ground truth — so this is a "
            "category mapping, not a scored evaluation (no precision/recall for QA)."
        )
        try:
            qa_eval = evaluation_real.evaluate_qa_against_categories(run_id=_run_id)
        except Exception as e:
            qa_eval = None
            st.error(f"Could not evaluate QA fails: {e}")

        if qa_eval is not None:
            if qa_eval["total_fails"] == 0:
                st.info("No QA fails yet — run qa_check (or Run full review) first.")
            else:
                st.caption(qa_eval["note"])
                st.dataframe(pd.DataFrame(qa_eval["mapped"]), use_container_width=True, hide_index=True)

# ---- Overview ---------------------------------------------------------------
with tab_overview:
    conn = get_conn()
    plan = conn.execute("SELECT * FROM media_plan").fetchdf()
    findings = conn.execute("SELECT * FROM findings").fetchdf()
    queue = conn.execute("SELECT * FROM approval_queue").fetchdf()
    conn.close()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Line items", len(plan))
    c2.metric("Findings detected", len(findings))
    c3.metric("Pending approvals", int((queue["status"] == "pending").sum()) if not queue.empty else 0)
    c4.metric("Campaign days", campaign_days())

    st.subheader("Media plan")
    st.dataframe(plan, use_container_width=True)

    if not findings.empty:
        st.subheader("Findings by error type")
        counts = findings["error_type"].value_counts().reset_index()
        counts.columns = ["error_type", "count"]
        fig = px.bar(
            counts, x="error_type", y="count", color="error_type",
            color_discrete_map=ERROR_COLOR_MAP,
        )
        fig.update_traces(marker_line_width=0)
        fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

# ---- Pre-Launch QA ------------------------------------------------------------
with tab_qa:
    st.subheader("Pre-launch QA checks")
    if st.button("Run QA checks"):
        st.session_state["qa_result"] = qa.run_pre_launch_qa()
    result = st.session_state.get("qa_result")
    if result:
        if result["status"] == "no_plan":
            st.info("No plan loaded yet.")
        else:
            if result["rule_source"] == "Agreed rule":
                st.caption(f"✅ Using **{result['rules_applied']} agreed rule(s)** from your uploaded QA checklist.")
            else:
                st.caption(f"ℹ️ No QA checklist uploaded — using **{result['rules_applied']} Copilot-suggested "
                           "check(s)** (generic structural checks) instead.")
            if result["status"] == "ok":
                st.success(f"All {result['line_items_checked']} line items passed structural QA.")
            else:
                st.warning(f"{len(result['issues'])} issue(s) found across {result['line_items_checked']} line items.")
                st.dataframe(result["issues"], use_container_width=True)

# ---- Daily Monitoring ----------------------------------------------------------
with tab_monitor:
    st.subheader("Replay daily performance")
    days = campaign_days()
    day_offset = st.slider("Day (0 = campaign start)", 0, max(days - 1, 1), 0)
    col1, col2 = st.columns(2)
    if col1.button("Replay this day"):
        st.session_state["day_result"] = monitoring.replay_day(day_offset)
    if col2.button(f"Replay all {days} days"):
        st.session_state["day_result"] = monitoring.replay_all_days(days)

    result = st.session_state.get("day_result")
    if result:
        st.json(result)

    conn = get_conn()
    all_findings = conn.execute("SELECT * FROM findings ORDER BY date, finding_id").fetchdf()
    conn.close()
    st.subheader("All findings so far")
    st.dataframe(all_findings, use_container_width=True)

# ---- Governance Queue ------------------------------------------------------------
with tab_governance:
    st.subheader("Propose a fix for a finding")
    conn = get_conn()
    findings = conn.execute("SELECT finding_id, line_item_id, error_type, description FROM findings").fetchdf()
    conn.close()
    if findings.empty:
        st.info("No findings yet — run monitoring replay first.")
    else:
        options = {
            f"#{r.finding_id} — {r.line_item_id} ({r.error_type})": int(r.finding_id)
            for r in findings.itertuples()
        }
        choice = st.selectbox("Finding", list(options.keys()))
        if st.button("Propose governance action"):
            res = governance.propose_change(options[choice])
            st.success(f"Queued #{res['queue_id']}: {res['proposed_action']}")

    st.subheader("Approval queue")
    queue = governance.list_queue()
    if queue:
        for item in queue:
            color = {"pending": STATUS_WARNING, "approved": STATUS_GOOD, "rejected": STATUS_CRITICAL}[item["status"]]
            with st.container(border=True):
                st.markdown(
                    f"**#{item['queue_id']}** · finding #{item['finding_id']} · "
                    f"<span style='color:{color}'>● {item['status']}</span>",
                    unsafe_allow_html=True,
                )
                st.write(item["proposed_action"])
                if item["status"] == "pending":
                    cc1, cc2 = st.columns(2)
                    if cc1.button("Approve", key=f"approve-{item['queue_id']}"):
                        governance.decide(item["queue_id"], True)
                        st.rerun()
                    if cc2.button("Reject", key=f"reject-{item['queue_id']}"):
                        governance.decide(item["queue_id"], False)
                        st.rerun()
    else:
        st.info("Queue is empty.")

# ---- Evaluation ------------------------------------------------------------------
with tab_eval:
    st.subheader("Detection accuracy vs. known ground truth")
    if st.button("Run evaluation"):
        st.session_state["eval_result"] = evaluation.evaluate_detection_accuracy()
    result = st.session_state.get("eval_result")
    if result:
        c1, c2, c3 = st.columns(3)
        c1.metric("Precision", f"{result['precision']:.0%}")
        c2.metric("Recall", f"{result['recall']:.0%}")
        c3.metric("F1", f"{result['f1']:.0%}")
        if result["false_negatives"]:
            st.warning("Missed (false negatives):")
            st.dataframe(result["false_negatives"], use_container_width=True)
        if result["false_positives"]:
            st.warning("False alarms (false positives):")
            st.dataframe(result["false_positives"], use_container_width=True)
        if not result["false_negatives"] and not result["false_positives"]:
            st.success("Perfect detection — no misses, no false alarms.")

# ---- Copilot Chat ------------------------------------------------------------------
with tab_chat:
    st.subheader("Ask the copilot about findings")
    st.caption(
        "Routes to the deployed AgentCore runtime first; if that call fails "
        "for any reason, falls back to the same agent running locally. Each "
        "reply is tagged with which path actually served it."
    )

    def _local_orchestrator():
        from model.load import load_model
        from agents import SPECIALIST_TOOLS
        from strands import Agent
        return Agent(
            model=load_model(),
            system_prompt=(
                "You are the Campaign QA and Monitoring Copilot. ANY chat message, "
                "including ones that look unrelated to campaigns (general knowledge, "
                "off-topic small talk), MUST be answered by delegating to chat_lookup "
                "(simple direct lookups) or chat_reasoning (anything needing "
                "comparison/summary/explanation across multiple items) — never answer "
                "yourself or from your own knowledge. Both are grounded strictly in "
                "the currently loaded QA findings, monitoring findings, approval "
                "queue, and audit log, cite the finding/queue/audit id behind every "
                "claim, and say there's not enough evidence rather than guessing."
            ),
            tools=SPECIALIST_TOOLS,
        )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "chat_session_id" not in st.session_state:
        import uuid as _uuid
        st.session_state["chat_session_id"] = str(_uuid.uuid4())

    for role, text, path in st.session_state["chat_history"]:
        with st.chat_message(role):
            if path:
                st.caption(f"via {path}")
            st.write(text)

    prompt = st.chat_input("e.g. What setup errors were found this campaign?")
    if prompt:
        st.session_state["chat_history"].append(("user", prompt, None))
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                from agentcore_client import invoke_orchestrator
                outcome = _run_safely(
                    invoke_orchestrator, prompt, _local_orchestrator,
                    session_id=st.session_state["chat_session_id"],
                    friendly="Could not get a response (AgentCore and the local fallback both failed).",
                )
            if outcome is not None:
                response, path_used = outcome
                st.caption(f"via {path_used}")
                st.write(response)
                st.session_state["chat_history"].append(("assistant", response, path_used))
