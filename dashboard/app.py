import sys
import os

AGENT_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "agent")
sys.path.insert(0, os.path.abspath(AGENT_DIR))

import streamlit as st
import plotly.express as px

import pandas as pd

from db import get_conn, init_schema
import synthetic_data
from specialists import (
    qa, monitoring, governance, evaluation, upload, provided_data, real_governance,
    evaluation_real, column_mapping, generic_pipeline,
)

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

# Consistent severity -> color everywhere a severity/status shows up (QA fail
# cards, approval-queue risk tiers, pacing/governance status badges).
SEVERITY_COLOR = {
    "high": STATUS_CRITICAL, "critical": STATUS_CRITICAL, "senior approval required": STATUS_CRITICAL,
    "medium": STATUS_WARNING, "standard": STATUS_WARNING, "caution — underpacing": STATUS_WARNING,
    "low": STATUS_GOOD, "info": STATUS_GOOD, "on pace": STATUS_GOOD,
    "underdelivering": STATUS_CRITICAL, "pending": STATUS_WARNING, "approved": STATUS_GOOD,
    "rejected": STATUS_CRITICAL,
}


def severity_color(label: str) -> str:
    return SEVERITY_COLOR.get(str(label).lower(), STATUS_WARNING)


st.set_page_config(page_title="Campaign QA & Monitoring Copilot", layout="wide")

# NXT24 brand palette for navigation tabs + primary actions (UI only, no logic
# changes) — purple default/pressed, cyan for the active tab / hover states.
st.markdown(
    """
    <style>
    div[data-baseweb="tab-list"] {
        gap: 6px;
        flex-wrap: wrap;
    }
    div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {
        display: none;
    }
    button[data-baseweb="tab"] {
        background-color: #6C6FD8;
        color: #FFFFFF;
        font-weight: bold;
        padding: 8px 16px;
        border-radius: 8px 8px 0 0;
        border: none;
    }
    button[data-baseweb="tab"]:hover {
        background-color: #8285E3;
        color: #FFFFFF;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #4FC3E8;
        color: #0B1F33;
    }
    button[data-baseweb="tab"][aria-selected="true"]:hover {
        background-color: #4FC3E8;
        color: #0B1F33;
    }
    button[data-baseweb="tab"] p {
        color: inherit;
    }

    div[data-testid="stButton"] button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button[kind="primary"] {
        background-color: #6C6FD8;
        border-color: #6C6FD8;
        color: #FFFFFF;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
        background-color: #4FC3E8;
        border-color: #4FC3E8;
        color: #0B1F33;
    }
    div[data-testid="stButton"] button[kind="primary"]:focus,
    div[data-testid="stFormSubmitButton"] button[kind="primary"]:focus,
    button:focus, button:focus-visible,
    input:focus, textarea:focus, select:focus {
        box-shadow: 0 0 0 0.2rem rgba(108, 111, 216, 0.5) !important;
        border-color: #6C6FD8 !important;
        outline-color: #6C6FD8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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


def has_real_monitoring() -> bool:
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) AS n FROM pacing_results").fetchdf().iloc[0]["n"]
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
    Health tab can show a running record across every upload attempt this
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


def _rule_set_label(run_id: str) -> str:
    """What rule set actually produced the QA findings for this run — never
    guessed, read straight from the finding sources that were written."""
    conn = get_conn()
    sources = conn.execute(
        "SELECT DISTINCT source FROM provided_qa_findings WHERE run_id = ?", [run_id]
    ).fetchdf()["source"].tolist()
    conn.close()
    if not sources:
        return "Not run yet"
    if any("Agreed rule" in s for s in sources):
        return "Agreed checklist"
    if any("Copilot-suggested" in s for s in sources):
        return "Copilot-suggested (generic)"
    return "Mixed"


def render_banner() -> None:
    """Persistent context strip shown above every tab: which run is active,
    which rule set it used, which execution path last served a Copilot
    request, and a standing reminder of what's real vs. synthetic — so a
    judge never has to go hunting for this."""
    run_id = st.session_state.get("active_run_id", "provided-files")
    rule_set = _rule_set_label(run_id)
    exec_path = st.session_state.get("last_execution_path", "not called yet")

    with st.container(border=True):
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(f"**Active run**\n\n{run_id}")
        b2.markdown(f"**Rule set used**\n\n{rule_set}")
        b3.markdown(f"**Copilot execution path**\n\n{exec_path}")
        b4.markdown(
            "**Data**\n\nPre-launch QA & pacing = **real**. "
            "Daily history & anomalies = **SYNTHETIC**."
        )


st.title("Campaign QA & Monitoring Copilot")

with st.sidebar:
    st.header("Active run")
    st.caption("Every upload creates its own run; pick which one the tabs show.")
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
    st.header("Reset demo")
    st.caption(
        "Clears the approval queue and audit log for a clean live demo run "
        "— the reset itself is recorded as the one audit entry left behind."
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

render_banner()

TAB_UPLOAD = "Upload & Mapping"
TAB_DATA_HEALTH = "Data Health"
TAB_QA = "Pre-launch QA"
TAB_MONITOR = "Pacing & Monitoring"
TAB_QUEUE = "Approval Queue"
TAB_AUDIT = "Audit Log"
TAB_EVAL = "Evaluation"
TAB_CHAT = "Copilot"
TAB_SANDBOX = "Sandbox (synthetic)"

tabs = [TAB_UPLOAD, TAB_DATA_HEALTH, TAB_QA, TAB_MONITOR, TAB_QUEUE, TAB_AUDIT, TAB_EVAL, TAB_CHAT, TAB_SANDBOX]
_tab_objs = st.tabs(tabs)
_tab_map = dict(zip(tabs, _tab_objs))

# =============================================================================
# 1. Upload & Mapping — the one flow's entry point
# =============================================================================
with _tab_map[TAB_UPLOAD]:
    with st.expander("ℹ️ How it works", expanded=not has_real_data()):
        st.markdown(
            "**Two workflows, one agent, one human checkpoint:**\n\n"
            "1. **Pre-launch QA** — the media plan (expected) is checked against the DSP "
            "export (actual) on every agreed checklist rule. Rules decide Pass/Fail/Can't "
            "check deterministically — the LLM only explains.\n"
            "2. **Pacing & Monitoring** — the agreed pacing formula is applied to real "
            "delivery vs. budget/flight dates; a rolling-baseline + Isolation Forest "
            "detector flags spend spikes, underdelivery, tracking failures, and unusual "
            "CPA/CTR on SYNTHETIC daily history (no real file has day-by-day delivery).\n"
            "3. **Agent** — a Strands orchestrator on Bedrock AgentCore calls these "
            "deterministic tools, then asks Sonnet/Haiku only to explain or recommend.\n"
            "4. **Human approval** — every proposed fix/action goes to the Approval Queue; "
            "nothing is ever applied without an Approve/Reject + reason.\n"
            "5. **Audit** — every proposal and decision is written to the DynamoDB audit log.\n\n"
            "**Judging themes covered:** 🤖 Agentic (orchestrator + tool-calling specialists) · "
            "🧑‍⚖️ Human-in-the-loop (approval queue, mandatory reasons) · "
            "📋 Governance (risk tiers, audit trail, rule-source labeling) · "
            "📊 Evaluation (precision/recall vs. a planted answer key)."
        )

    st.subheader("▶️ Run the real client files end to end")
    st.caption(
        "Ingests the real media plan, DSP export, and QA checklist already on disk, runs "
        "both workflows, and fills the approval queue — the single primary action for this demo."
    )

    EXCEL_TYPES = ["csv", "xlsx", "xls", "xlsm"]

    def _resolve_uploaded_doc(upload_key: str, label: str, parse_fn, bundled_sheet_name: str,
                               result_key_name: str, bundled_caption: str):
        """Shared flow for the QA checklist / pacing sheet uploaders: parse
        via the same bundled-file parser, auto-detecting the sheet; show a
        picker if ambiguous; fall back to the bundled copy on no-upload or
        a structural mismatch. Returns (resolved_result_dict_or_None,
        using_bundled: bool)."""
        uploaded = st.file_uploader(label, type=EXCEL_TYPES, key=upload_key)
        if uploaded is None:
            st.caption(f"ℹ️ Using bundled {bundled_caption}.")
            return None, True

        file_bytes = uploaded.getvalue()
        result = _run_safely(parse_fn, file_bytes, uploaded.name, friendly=f"Could not read {label}.")
        if result is None:
            st.caption(f"ℹ️ Using bundled {bundled_caption}.")
            return None, True

        if result["status"] == "ambiguous":
            options = [c[0] for c in result["candidates"]] or result["sheets_available"]
            picked = st.selectbox(
                f"Multiple sheets in '{uploaded.name}' could be the {bundled_caption} — which one?",
                options, key=f"{upload_key}-sheet-pick",
            )
            result = _run_safely(parse_fn, file_bytes, uploaded.name, sheet_name=picked,
                                  friendly=f"Could not read {label}.")
            if result is None or result["status"] != "ok":
                st.error(f"Sheet '{picked}' doesn't look like a {bundled_caption} either — using the bundled copy.")
                return None, True

        if result["status"] == "mismatch" or result["status"] == "error":
            st.error(f"{result['error']} Using the bundled {bundled_caption} instead.")
            return None, True

        st.success(f"✅ Using '{uploaded.name}' (sheet '{result['sheet_used']}') for the {bundled_caption}.")
        return result, False

    with st.expander("Use an uploaded QA checklist / pacing sheet instead of the bundled copies", expanded=False):
        from specialists import pacing_engine as _pacing_engine

        checklist_result, checklist_using_bundled = _resolve_uploaded_doc(
            "real_checklist_upload", "QA checklist (Excel) — CSV, XLSX, XLS, or XLSM",
            provided_data.parse_qa_checklist_bytes, "QA Check List", "checklist", "checklist",
        )
        if checklist_result is not None:
            st.caption(f"{len(checklist_result['rules'])} row(s) parsed (shown for traceability — rule "
                       "evaluation always uses the agreed 48-rule checklist, never free text from a file).")
            st.dataframe(pd.DataFrame(checklist_result["rules"]), hide_index=True, height=180)

        pacing_result_upload, pacing_using_bundled = _resolve_uploaded_doc(
            "real_pacing_upload", "Pacing sheet (Excel) — CSV, XLSX, XLS, or XLSM",
            _pacing_engine.parse_pacing_doc_bytes, "Sweden", "pacing sheet", "pacing sheet",
        )
        st.session_state["real_pacing_spend_by_io"] = (
            None if pacing_using_bundled else pacing_result_upload["spend_by_io"]
        )
        if pacing_result_upload is not None:
            st.caption(f"{len(pacing_result_upload['spend_by_io'])} IO(s) with spend parsed from "
                       f"'{pacing_result_upload['sheet_used']}' — will be used instead of the bundled pacing "
                       "sheet when you click \"Run full review\" below.")

    if st.button("▶️ Run full review", type="primary"):
        summary = {}
        with st.status("Running full review...", expanded=True) as status:
            st.write("**Step 1/4 — Ingest & match:** media plan ↔ DSP insertion orders, run the agreed QA checklist...")
            qa_result = _run_safely(provided_data.ingest_provided_files, friendly="Could not ingest the provided files.")
            if qa_result is None:
                status.update(label="Full review failed at step 1 (ingest & match)", state="error")
            else:
                summary["qa"] = qa_result
                st.write(f"✅ {qa_result['media_plan_lines_purchased']} of {qa_result['media_plan_lines']} lines purchased, "
                         f"matched against {qa_result['dsp_insertion_orders']} DSP insertion order(s); "
                         f"{qa_result['findings_by_status'].get('fail', 0)} fail(s).")

                st.write("**Step 2/4 — Pacing check:** applying the agreed pacing doc's formula/thresholds...")
                from specialists import pacing_engine, synthetic_monitoring
                pacing_result = _run_safely(
                    pacing_engine.run_pacing_check,
                    spend_by_io=st.session_state.get("real_pacing_spend_by_io"),
                    friendly="Could not run the pacing check.",
                )
                if pacing_result is None:
                    status.update(label="Full review failed at step 2 (pacing)", state="error")
                else:
                    summary["pacing"] = pacing_result
                    st.write(f"✅ {len(pacing_result.get('pacing', []))} line(s) paced.")

                    st.write("**Step 3/4 — Anomaly detection (SYNTHETIC):** generating daily history and scanning for anomalies...")
                    monitoring_result = _run_safely(synthetic_monitoring.run_monitoring,
                                                     friendly="Could not run anomaly detection.")
                    if monitoring_result is None:
                        status.update(label="Full review failed at step 3 (anomaly detection)", state="error")
                    else:
                        summary["monitoring"] = monitoring_result
                        st.write(f"✅ {len(monitoring_result['findings'])} grouped finding(s), "
                                 f"{monitoring_result['evaluation']['caught']}/{monitoring_result['evaluation']['planted']} "
                                 "planted anomalies caught.")

                        st.write("**Step 4/4 — Approval queue:** submitting every fail + finding as a proposal...")
                        queue_result = _run_safely(real_governance.submit_all_proposals,
                                                    actor="copilot (run full review)",
                                                    friendly="Could not fill the approval queue.")
                        if queue_result is None:
                            status.update(label="Full review failed at step 4 (approval queue)", state="error")
                        else:
                            summary["approval_queue"] = queue_result
                            st.write(f"✅ {queue_result['newly_queued']} newly queued, "
                                     f"{queue_result['already_queued']} already queued.")
                            status.update(label="Full review complete", state="complete")

        st.session_state["last_execution_path"] = "local tools (direct, deterministic — no LLM needed to sequence fixed steps)"
        if summary.get("approval_queue") is not None:
            st.session_state["full_review_summary"] = summary
            st.rerun()

    if "full_review_summary" in st.session_state:
        s = st.session_state["full_review_summary"]
        st.success(
            f"QA: {s['qa']['findings_by_status'].get('fail', 0)} fail(s) · "
            f"Pacing: {len(s['pacing'].get('pacing', []))} line(s) · "
            f"Monitoring: {len(s['monitoring']['findings'])} finding(s) · "
            f"Queue: {s['approval_queue']['newly_queued']} newly queued, "
            f"{s['approval_queue']['already_queued']} already queued."
        )
        st.info("See Pre-launch QA, Pacing & Monitoring, and Approval Queue for the full detail.")

    with st.expander("Advanced: ingest & match only, without pacing/monitoring/queue"):
        if st.button("Ingest & match only"):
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

    st.divider()
    st.subheader("Or: upload a new media plan + DSP export (any layout)")
    st.caption(
        "Any column names, any sheet, a metadata header block, a totals footer, any "
        "currency/date format. Columns are auto-mapped to our canonical schema (exact "
        "match, then fuzzy, then Haiku for leftovers) with a confidence score; low-"
        "confidence or missing-required fields must be confirmed before the pipeline "
        "runs. A confirmed mapping is saved and reused automatically next time this "
        "exact column layout shows up."
    )

    NONE_OPTION = "(none) - please choose"

    REQUIRED_FIELD_HELP = {
        "io_id": "Map a column to io_id: the ID that links plan lines to DSP lines.",
        "line_name": "Map a column to line_name: the line/insertion-order name.",
        "budget": "Map a column to budget: the planned/booked budget amount.",
        "start_date": "Map a column to start_date: the flight start date.",
        "end_date": "Map a column to end_date: the flight end date.",
    }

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
            options = [NONE_OPTION] + ing["columns"]
            default_val = m["matched_column"] if m["matched_column"] in ing["columns"] else NONE_OPTION
            chosen = cols[1].selectbox(
                "Source column", options, index=options.index(default_val),
                key=f"{state_key}-{m['canonical_field']}", label_visibility="collapsed",
            )
            if m["matched_column"]:
                cols[2].caption(f"{m['method']}, conf. {m['confidence']:.2f}")
            elif m.get("suggested_column"):
                cols[2].caption(f"Possible match: '{m['suggested_column']}' ({m['suggested_confidence']:.0%}) "
                                 "— too uncertain to auto-select")
            else:
                cols[2].caption("no candidate found")
            flagged = m["needs_confirmation"] and not ing["from_saved_profile"]
            cols[3].markdown("⚠️ needs confirmation" if flagged else "✅")
            if flagged and m["required"] and chosen == NONE_OPTION:
                cols[0].caption(REQUIRED_FIELD_HELP.get(m["canonical_field"],
                                 f"Map a column to {m['canonical_field']}: this field is required."))
            edited.append({**m, "matched_column": None if chosen == NONE_OPTION else chosen})
        return edited

    mp_upload = st.file_uploader("Media plan (any layout) — CSV, XLSX, XLS, or XLSM",
                                  type=EXCEL_TYPES, key="generic_mp_upload")
    dsp_upload = st.file_uploader("DSP export (any layout) — CSV, XLSX, XLS, or XLSM",
                                   type=EXCEL_TYPES, key="generic_dsp_upload")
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
                   "these will be used instead of the Copilot-suggested check set.")
    else:
        st.caption("ℹ️ No QA checklist uploaded — a Copilot-suggested check set (budget/dates/status/currency/"
                   "format/targeting) will be used instead.")

    if mp_upload is not None and st.session_state.get("generic_mp_filename") != mp_upload.name:
        try:
            mp_bytes = mp_upload.getvalue()
            st.session_state["generic_mp_ing"] = generic_pipeline.ingest_and_map(
                mp_bytes, mp_upload.name, "media_plan")
            st.session_state["generic_mp_bytes"] = mp_bytes
            st.session_state["generic_mp_filename"] = mp_upload.name
        except Exception as e:
            st.error(f"Could not read media plan: {e}")
            _record_data_health(mp_upload.name, [{"issue": "generic_ingest_failed", "detail": str(e)}])

    if dsp_upload is not None and st.session_state.get("generic_dsp_filename") != dsp_upload.name:
        try:
            dsp_bytes = dsp_upload.getvalue()
            st.session_state["generic_dsp_ing"] = generic_pipeline.ingest_and_map(
                dsp_bytes, dsp_upload.name, "dsp_export")
            st.session_state["generic_dsp_bytes"] = dsp_bytes
            st.session_state["generic_dsp_filename"] = dsp_upload.name
        except Exception as e:
            st.error(f"Could not read DSP export: {e}")
            _record_data_health(dsp_upload.name, [{"issue": "generic_ingest_failed", "detail": str(e)}])

    mp_ing = st.session_state.get("generic_mp_ing")
    dsp_ing = st.session_state.get("generic_dsp_ing")

    mp_mapping = dsp_mapping = None
    mp_is_provided = bool(mp_ing and mp_ing.get("is_provided_media_plan"))
    dsp_is_sdf = bool(dsp_ing and dsp_ing.get("is_dv360_sdf"))
    if mp_ing and mp_is_provided:
        st.markdown("**Media plan**")
        st.success(
            f"✅ Detected the real client media-brief template ({mp_ing['row_count']} line(s)) — routed to the "
            "dedicated parser (header row and 'Total budget' read the same way as Run full review). No column "
            "mapping needed, and a pre-fee column like 'Gross Budget' is never mistaken for it."
        )
    elif mp_ing:
        st.markdown("**Media plan column mapping**")
        mp_mapping = _mapping_editor("media_plan", mp_ing, "mp")
    if dsp_ing and dsp_is_sdf:
        st.markdown("**DSP export**")
        st.success(
            f"✅ Detected a DV360 SDF export ({dsp_ing['row_count']} insertion order(s)) — routed to the "
            "dedicated DV360 parser (Io Id, Budget Segments, flight dates read directly from the "
            "InsertionOrders/LineItems sheets). No column mapping needed, and the real Io Id is never "
            "confused with a Line Item Id."
        )
    elif dsp_ing:
        st.markdown("**DSP export column mapping**")
        dsp_mapping = _mapping_editor("dsp_export", dsp_ing, "dsp")

    mp_ready = mp_is_provided or bool(mp_mapping)
    dsp_ready = dsp_is_sdf or bool(dsp_mapping)
    mp_soft_provided = dsp_is_sdf and not mp_is_provided and generic_pipeline.mp_core_fields_high_confidence(mp_mapping)
    if mp_ing and dsp_ing and mp_ready and dsp_ready:
        mp_missing_required = [] if mp_is_provided else [
            m["canonical_field"] for m in mp_mapping if m["required"] and not m["matched_column"]]
        dsp_missing_required = [] if dsp_is_sdf else [
            m["canonical_field"] for m in dsp_mapping if m["required"] and not m["matched_column"]]
        if mp_missing_required or dsp_missing_required:
            st.error(f"Missing required field mapping — media plan: {mp_missing_required or 'none'}, "
                     f"DSP export: {dsp_missing_required or 'none'}. Pick a source column above before confirming.")
        else:
            if mp_is_provided and dsp_is_sdf:
                st.info("Both files matched the real client's exact layout — this run will use the same "
                        "48-rule checklist, pacing, and monitoring as \"Run full review\", not the smaller "
                        "generic check set.")
            elif mp_soft_provided:
                st.info("The DSP export is the real client's DV360 SDF layout, and the media plan's core "
                        "fields (name/budget/dates) mapped with high confidence — this run will use the same "
                        "48-rule checklist as \"Run full review\" (2 rules that need media-plan fields the "
                        "generic schema doesn't carry will show as \"Can't check\").")
            confirmed_by = st.text_input("Your name (recorded in the audit log as who confirmed this mapping)",
                                          key="generic_confirmed_by", value="workshop user")
            if st.button("Confirm mapping and run pipeline", disabled=not confirmed_by.strip()):
                def _confirm_and_run():
                    run_id = generic_pipeline.new_run_id("generic")
                    generic_pipeline.create_run(run_id, "generic", mp_ing["filename"], dsp_ing["filename"])

                    if mp_is_provided and dsp_is_sdf:
                        from specialists import real_governance
                        real_governance.log_mapping_confirmation(
                            confirmed_by, run_id, "media_plan + dsp_export",
                            mp_ing["columns"] + dsp_ing["columns"],
                            "Auto-detected both files as the real client's exact layout — parsed with the "
                            "dedicated parsers, same 48-rule checklist as Run full review, no column "
                            "mapping required.",
                        )
                        result = generic_pipeline.run_provided_pair_pipeline(
                            run_id, st.session_state["generic_mp_bytes"], st.session_state["generic_dsp_bytes"])
                        return run_id, result

                    if mp_soft_provided:
                        from specialists import real_governance
                        generic_pipeline.confirm_mapping(run_id, "media_plan", mp_ing["columns"], mp_mapping, confirmed_by)
                        real_governance.log_mapping_confirmation(
                            confirmed_by, run_id, "dsp_export", dsp_ing["columns"],
                            "DSP export auto-detected as a DV360 SDF export; media plan columns were "
                            "remapped (not an exact template match) but core fields matched at high "
                            "confidence — ran the same 48-rule checklist as Run full review.",
                        )
                        mp_mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_mapping)
                        mp_df_internal = generic_pipeline.canonical_mp_df_to_internal(mp_mapped_df, run_id)
                        result = generic_pipeline.run_provided_pair_pipeline_with_mp_df(
                            run_id, mp_df_internal, st.session_state["generic_dsp_bytes"])
                        return run_id, result

                    if mp_is_provided:
                        from specialists import real_governance
                        real_governance.log_mapping_confirmation(
                            confirmed_by, run_id, "media_plan", mp_ing["columns"],
                            "Auto-detected as the real client's media-brief template — parsed with the "
                            "dedicated parser, no column mapping required.",
                        )
                        mp_mapped_df = mp_ing["dataframe"]
                    else:
                        generic_pipeline.confirm_mapping(run_id, "media_plan", mp_ing["columns"], mp_mapping, confirmed_by)
                        mp_mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_mapping)

                    if dsp_is_sdf:
                        from specialists import real_governance
                        real_governance.log_mapping_confirmation(
                            confirmed_by, run_id, "dsp_export", dsp_ing["columns"],
                            "Auto-detected as a DV360 SDF export — parsed with the dedicated SDF "
                            "parser, no column mapping required.",
                        )
                        dsp_mapped_df = dsp_ing["dataframe"]
                    else:
                        generic_pipeline.confirm_mapping(run_id, "dsp_export", dsp_ing["columns"], dsp_mapping, confirmed_by)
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
                    st.session_state["last_execution_path"] = "local tools (direct, deterministic pipeline)"
                    st.rerun()

    if "generic_run_result" in st.session_state:
        r = st.session_state["generic_run_result"]
        if r["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE and r.get("rules_applied") == 48:
            st.caption(f"✅ Used the real client's **{r['rules_applied']} agreed rule(s)** (same checklist as Run full review).")
        elif r["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE:
            st.caption(f"✅ Used **{r['rules_applied']} agreed rule(s)** from the uploaded QA checklist.")
        else:
            st.caption(f"ℹ️ No QA checklist uploaded for this run — used **{r['rules_applied']} Copilot-"
                       "suggested check(s)** (canonical fields) instead.")
        st.success(
            f"Run **{r['run_id']}** complete: {r['media_plan_lines']} MP line(s), {r['dsp_lines']} DSP line(s), "
            f"{r['matched_lines']} matched; {r['qa_fails']} of {r['qa_findings']} QA checks failed; "
            f"{r['pacing_lines']} line(s) paced; {r['monitoring_findings']} monitoring finding(s); "
            f"{r['approval_queue']['newly_queued']} new item(s) queued for approval."
        )
        if r["warnings"]:
            with st.expander(f"⚠️ {len(r['warnings'])} normalization warning(s)"):
                st.dataframe(r["warnings"], use_container_width=True)
        st.info(f"Switch \"Active run\" in the sidebar to **{r['run_id']}** to see it in the other tabs "
                "(already selected).")

# =============================================================================
# 2. Data Health
# =============================================================================
with _tab_map[TAB_DATA_HEALTH]:
    st.caption(
        "Every upload this session that had a problem — missing columns, bad dates, "
        "duplicate IDs, unreadable files — is logged here with what was seen and why "
        "it was rejected, so messy input is never a silent failure."
    )
    _health_log = st.session_state.get("data_health_log", [])
    if not _health_log:
        st.success("No upload problems this session — every file loaded cleanly.")
    else:
        st.warning(f"{len(_health_log)} upload(s) had problems — shown newest first.")
        for entry in reversed(_health_log):
            rows_note = f", {entry['rows_seen']} row(s) seen" if entry["rows_seen"] is not None else ""
            with st.expander(f"⚠️ {entry['time']} — {entry['file']}{rows_note}"):
                st.dataframe(entry["issues"], use_container_width=True)

# =============================================================================
# 3. Pre-launch QA (real data)
# =============================================================================
with _tab_map[TAB_QA]:
    _run_id = st.session_state.get("active_run_id", "provided-files")
    if not has_real_data():
        st.info("No run yet — go to **Upload & Mapping** and click \"Run full review\" (or upload a new plan).")
    else:
        conn = get_conn()
        matches = conn.execute(
            "SELECT * FROM provided_mp_dsp_match WHERE run_id = ? ORDER BY confidence DESC NULLS LAST", [_run_id]
        ).fetchdf()
        findings = conn.execute("SELECT * FROM provided_qa_findings WHERE run_id = ?", [_run_id]).fetchdf()
        conn.close()

        purchased = matches[matches["planned_budget"] > 0]
        unmatched_lines = purchased[purchased["io_id"].isna()]
        unmatched_mp_ids = set(unmatched_lines["mp_row_id"])
        lines_matched = findings[~findings["mp_row_id"].isin(unmatched_mp_ids)]["mp_row_id"].nunique()

        fails = findings[findings["status"] == "fail"].copy()
        passes = findings[findings["status"] == "pass"].copy()
        gaps = findings[findings["status"] == "cant_check"].copy()
        # "No matched DSP record" blocks all rules for an unmatched line for a
        # different reason than a real data gap (missing field in a file we do
        # have) — that's already covered by the "Unmatched lines" tile and the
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
        t4.metric("Unmatched lines", len(unmatched_lines))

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
                color = severity_color(first["severity"])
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
                f"({', '.join(unmatched_lines['mp_row_id'])}) — all rules are blocked for those "
                "lines for that reason alone. See \"Unmatched lines\" above and the match table "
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
        st.subheader("Media plan ↔ DSP match detail")
        st.caption(
            "Every media plan line that was actually purchased ($0-budget options are "
            "excluded), with the DSP record it was matched to, a confidence score, and "
            "the exact method used — verify before trusting any finding above."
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

# =============================================================================
# 4. Pacing & Monitoring (real pacing + SYNTHETIC anomaly detection)
# =============================================================================
with _tab_map[TAB_MONITOR]:
    _run_id = st.session_state.get("active_run_id", "provided-files")
    if not has_real_data():
        st.info("No run yet — go to **Upload & Mapping** and click \"Run full review\" (or upload a new plan).")
    else:
        st.caption(
            "Pacing is computed live from real DSP delivery (the agreed pacing doc's formula) "
            "against the real media plan budget and flight dates. Daily history below is "
            "**SYNTHETIC** — none of the provided files contain day-by-day delivery, only "
            "point-in-time snapshots."
        )
        if st.button("Run pacing + anomaly detection", type="primary"):
            def _run_pacing_and_monitoring():
                from specialists import pacing_engine, synthetic_monitoring
                pacing_engine.run_pacing_check()
                synthetic_monitoring.run_monitoring()

            with st.spinner("Computing pacing and generating/detecting synthetic daily history..."):
                outcome = _run_safely(_run_pacing_and_monitoring,
                                       friendly="Could not run pacing + anomaly detection.")
            if outcome is not None:
                st.session_state["last_execution_path"] = "local tools (direct, deterministic pipeline)"
                st.rerun()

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
                color = severity_color(row["status"])
                return [f"color: {color}; font-weight: 600" if col == "status" else "" for col in row.index]

            st.dataframe(
                pacing[["mp_row_id", "io_id", "budget", "flight_start", "flight_end", "spend_to_date",
                        "expected_spend_to_date", "pacing_ratio", "status", "evidence"]]
                .rename(columns={"spend_to_date": "observed spend", "expected_spend_to_date": "projected spend"})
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
                                              name="Projected baseline band (±2.5σ)"))
                    fig.add_trace(go.Scatter(x=series["date"], y=s, mode="lines+markers", name=f"{metric} (observed)",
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
                        title=f"Line item {io_id} — {metric} (SYNTHETIC)", height=320,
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
                    # a flagged day, so "projected" never equals "observed".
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
                            f"**{f['anomaly_type'].replace('_', ' ').title()}** · Line item `{f['io_id']}` "
                            f"· first seen {f['first_seen']}, last seen {f['last_seen']}, {f['occurrence_count']} day(s) "
                            f"· detector: {f['detector']}",
                            unsafe_allow_html=True,
                        )
                        st.caption(f["description"] + "  (SYNTHETIC data)")
                        cc1, cc2 = st.columns(2)
                        cc1.markdown(f"**Projected (baseline, non-anomalous days):** spend {_fmt_money(baseline['spend'])}, "
                                     f"CTR {_fmt_pct(baseline['ctr'])}, CPA {_fmt_money(baseline['cpa'])}")
                        cc2.markdown(f"**Observed (avg over flagged day(s)):** spend {_fmt_money(actual['spend'])}, "
                                     f"CTR {_fmt_pct(actual['ctr'])}, CPA {_fmt_money(actual['cpa'])}")
                        st.markdown(f"**Evidence:** {f['occurrence_count']} day(s) between {f['first_seen']} and {f['last_seen']} "
                                    f"(synthetic daily history, line item `{f['io_id']}`)")
                        st.markdown(f"**Likely cause:** {f['likely_cause']}")
                        st.markdown(f"**Recommended action:** {f['recommended_action']}")

# =============================================================================
# 5. Approval Queue
# =============================================================================
with _tab_map[TAB_QUEUE]:
    st.caption(
        "One queue for every QA fail and every monitoring recommendation. Nothing "
        "changes without a human decision here — approving only marks an item "
        "\"Approved - ready to apply\"; nothing is pushed to the live DSP. Every "
        "decision requires a reason and is written to the audit log."
    )
    _run_id = st.session_state.get("active_run_id", "provided-files")
    try:
        queue = real_governance.list_queue(run_id=_run_id)
    except Exception as e:
        queue = None
        st.error(f"Could not reach the approval queue: {e}")

    if queue is not None:
        if not queue:
            st.info("Nothing queued yet — go to **Upload & Mapping** and click \"Run full review\".")
        pending = [i for i in queue if i["status"] == real_governance.STATUS_PENDING]
        decided = [i for i in queue if i["status"] != real_governance.STATUS_PENDING]

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Pending", len(pending))
        t2.metric("Senior approval required", sum(1 for i in pending if i["risk_tier"] == "Senior approval required"))
        t3.metric("Approved", sum(1 for i in queue if i["status"] == real_governance.STATUS_APPROVED))
        t4.metric("Rejected", sum(1 for i in queue if i["status"] == real_governance.STATUS_REJECTED))

        st.subheader(f"Pending — {len(pending)}")
        if queue and not pending:
            st.success("Nothing pending. Click \"Run full review\" on Upload & Mapping to (re)fill the queue.")
        for item in pending:
            tier_color = severity_color(item["risk_tier"])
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

# =============================================================================
# 6. Audit Log
# =============================================================================
with _tab_map[TAB_AUDIT]:
    st.caption(
        "Every proposal and every Approve/Reject decision, written to DynamoDB "
        "(timestamp, actor, source file, finding, evidence, proposed action, "
        "decision, reason) — filterable and exportable."
    )
    _run_id = st.session_state.get("active_run_id", "provided-files")
    try:
        log = real_governance.list_audit_log(run_id=_run_id)
    except Exception as e:
        log = None
        st.error(f"Could not reach the audit log: {e}")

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

# =============================================================================
# 7. Evaluation
# =============================================================================
with _tab_map[TAB_EVAL]:
    _run_id = st.session_state.get("active_run_id", "provided-files")
    st.subheader("🎯 Anomaly detection vs. answer key")
    st.caption("Evaluated on synthetic labelled data — the daily delivery history "
               "anomaly detection runs against is generated, with known anomalies planted "
               "and saved to an answer key before detection runs.")
    try:
        anomaly_eval = evaluation_real.evaluate_anomalies_against_answer_key(run_id=_run_id)
    except Exception as e:
        anomaly_eval = None
        st.error(f"Could not evaluate anomaly detection: {e}")

    if anomaly_eval is not None:
        if anomaly_eval["status"] == "no_answer_key":
            st.info("No answer key yet — run \"Run full review\" (or Pacing & Monitoring) first.")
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
            st.info("No QA fails yet — run \"Run full review\" first.")
        else:
            st.caption(qa_eval["note"])
            st.dataframe(pd.DataFrame(qa_eval["mapped"]), use_container_width=True, hide_index=True)

# =============================================================================
# 8. Copilot
# =============================================================================
with _tab_map[TAB_CHAT]:
    st.subheader("Ask the copilot about findings")
    st.caption(
        "Routes to the deployed AgentCore runtime first; if that call fails "
        "for any reason, falls back to the same agent running locally. Each "
        "reply is tagged with which path actually served it — shown in the "
        "banner above too."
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
                st.session_state["last_execution_path"] = path_used
                st.caption(f"via {path_used}")
                st.write(response)
                st.session_state["chat_history"].append(("assistant", response, path_used))

# =============================================================================
# 9. Sandbox (synthetic) — the original synthetic-demo path, kept for free
# exploration without touching the real/generic pipeline's data or queue.
# =============================================================================
with _tab_map[TAB_SANDBOX]:
    st.caption(
        "A fully synthetic playground, separate from the real client files and the "
        "generic pipeline above — its own media plan, findings, and approval queue "
        "(DuckDB-only, no DynamoDB). Useful for exploring the agent's tools without "
        "touching the real demo state."
    )

    with st.container(border=True):
        st.subheader("Load synthetic data")
        st.markdown("**Generate a random sample campaign**")
        num_li = st.slider("Line items", 3, 10, 6)
        if st.button("Generate sample campaign"):
            summary = synthetic_data.generate(num_line_items=num_li)
            st.session_state["last_summary"] = summary
            st.success(f"Generated {summary['campaign']} ({len(summary['line_items'])} line items)")
        if "last_summary" in st.session_state:
            with st.expander("Injected ground-truth errors (for eval)"):
                st.json(st.session_state["last_summary"]["injected_ground_truth_errors"])

        st.divider()
        st.markdown("**Or upload your own synthetic-schema files**")

        plan_file = st.file_uploader("Media plan CSV", type="csv", key="plan_upload")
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
                    if st.button("Load this media plan"):
                        result = upload.load_media_plan_csv(plan_df)
                        st.success(f"Loaded {result['rows']} line items. Daily performance and findings were cleared.")
                        st.rerun()
                else:
                    st.error(f"{len(check['issues'])} problem(s) found — fix the file and re-upload:")
                    st.dataframe(check["issues"], use_container_width=True)
                    _record_data_health(plan_file.name, check["issues"], check["rows"])
        with st.expander("Expected media plan columns"):
            st.code(", ".join(upload.MEDIA_PLAN_COLUMNS.keys()))

        perf_file = st.file_uploader("DSP export CSV", type="csv", key="perf_upload")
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
                    if st.button("Load this DSP export"):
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

        checklist_file = st.file_uploader("QA checklist CSV", type="csv", key="checklist_upload")
        if checklist_file is not None:
            try:
                sandbox_checklist_df = pd.read_csv(checklist_file)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                _record_data_health(checklist_file.name, [{"issue": "unreadable_file", "detail": str(e)}])
                sandbox_checklist_df = None

            if sandbox_checklist_df is not None:
                check = upload.validate_qa_checklist_csv(sandbox_checklist_df)
                if check["status"] == "ok":
                    st.success(f"File looks good — {check['rows']} rule(s) ready to load.")
                    if st.button("Load this QA checklist"):
                        result = upload.load_qa_checklist_csv(sandbox_checklist_df)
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

        pacing_file = st.file_uploader("Pacing doc CSV", type="csv", key="pacing_upload")
        if pacing_file is not None:
            try:
                pacing_doc_df = pd.read_csv(pacing_file)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                _record_data_health(pacing_file.name, [{"issue": "unreadable_file", "detail": str(e)}])
                pacing_doc_df = None

            if pacing_doc_df is not None:
                check = upload.validate_pacing_doc_csv(pacing_doc_df)
                if check["status"] == "ok":
                    st.success(f"File looks good — {check['rows']} metric(s) ready to load.")
                    if st.button("Load this pacing doc"):
                        result = upload.load_pacing_doc_csv(pacing_doc_df)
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

    sandbox_tabs = st.tabs(["Overview", "Pre-Launch QA", "Daily Monitoring", "Governance Queue", "Evaluation"])

    # ---- Overview ---------------------------------------------------------------
    with sandbox_tabs[0]:
        conn = get_conn()
        plan = conn.execute("SELECT * FROM media_plan").fetchdf()
        sandbox_findings = conn.execute("SELECT * FROM findings").fetchdf()
        sandbox_queue = conn.execute("SELECT * FROM approval_queue").fetchdf()
        conn.close()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Line items", len(plan))
        c2.metric("Findings detected", len(sandbox_findings))
        c3.metric("Pending approvals", int((sandbox_queue["status"] == "pending").sum()) if not sandbox_queue.empty else 0)
        c4.metric("Campaign days", campaign_days())

        st.subheader("Media plan")
        st.dataframe(plan, use_container_width=True)

        if not sandbox_findings.empty:
            st.subheader("Findings by error type")
            counts = sandbox_findings["error_type"].value_counts().reset_index()
            counts.columns = ["error_type", "count"]
            fig = px.bar(
                counts, x="error_type", y="count", color="error_type",
                color_discrete_map=ERROR_COLOR_MAP,
            )
            fig.update_traces(marker_line_width=0)
            fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

    # ---- Pre-Launch QA ------------------------------------------------------------
    with sandbox_tabs[1]:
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
    with sandbox_tabs[2]:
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
    with sandbox_tabs[3]:
        st.subheader("Propose a fix for a finding")
        conn = get_conn()
        sandbox_findings_for_propose = conn.execute(
            "SELECT finding_id, line_item_id, error_type, description FROM findings"
        ).fetchdf()
        conn.close()
        if sandbox_findings_for_propose.empty:
            st.info("No findings yet — run monitoring replay first.")
        else:
            options = {
                f"#{r.finding_id} — {r.line_item_id} ({r.error_type})": int(r.finding_id)
                for r in sandbox_findings_for_propose.itertuples()
            }
            choice = st.selectbox("Finding", list(options.keys()))
            if st.button("Propose governance action"):
                res = governance.propose_change(options[choice])
                st.success(f"Queued #{res['queue_id']}: {res['proposed_action']}")

        st.subheader("Approval queue")
        sandbox_queue_items = governance.list_queue()
        if sandbox_queue_items:
            for item in sandbox_queue_items:
                color = severity_color(item["status"])
                with st.container(border=True):
                    st.markdown(
                        f"**#{item['queue_id']}** · finding #{item['finding_id']} · "
                        f"<span style='color:{color}'>● {item['status']}</span>",
                        unsafe_allow_html=True,
                    )
                    st.write(item["proposed_action"])
                    if item["status"] == "pending":
                        cc1, cc2 = st.columns(2)
                        if cc1.button("Approve", key=f"sandbox-approve-{item['queue_id']}"):
                            governance.decide(item["queue_id"], True)
                            st.rerun()
                        if cc2.button("Reject", key=f"sandbox-reject-{item['queue_id']}"):
                            governance.decide(item["queue_id"], False)
                            st.rerun()
        else:
            st.info("Queue is empty.")

    # ---- Evaluation ------------------------------------------------------------------
    with sandbox_tabs[4]:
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
