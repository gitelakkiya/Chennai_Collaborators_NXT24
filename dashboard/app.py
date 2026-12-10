import sys
import os
import io
import datetime
from datetime import date, timedelta

AGENT_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "agent")
sys.path.insert(0, os.path.abspath(AGENT_DIR))

import streamlit as st
import plotly.express as px

import pandas as pd

from db import get_conn, init_schema
import synthetic_data
from specialists import (
    qa, monitoring, governance, evaluation, upload, provided_data, real_governance,
    evaluation_real, column_mapping, generic_pipeline, agency_pacing,
    monitoring_agent, pacing_monitoring_store,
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
STATUS_GREY = "#8A94A6"
NXT24_PURPLE = "#6C6FD8"
NXT24_CYAN = "#4FC3E8"

# One place every status/severity label everywhere (tables, cards, chips,
# queue) is classified into red/amber/green/grey — keyword-based so it
# covers every exact string QA/pacing/monitoring/governance happen to use
# (e.g. "Can't check - pacing undefined", "Caution — underpacing") without
# needing an ever-growing exact-match dict.
_RED_KEYWORDS = ("fail", "overpacing", "underpacing", "high", "critical",
                 "senior approval", "rejected", "underdelivering")
_AMBER_KEYWORDS = ("caution", "warning", "medium", "pending", "standard")
_GREEN_KEYWORDS = ("pass", "on track", "on pace", "low", "approved", "good", "live")
_GREY_KEYWORDS = ("can't check", "cant check", "not started", "flight ended",
                   "data gap", "no run", "not run", "n/a", "none")


def severity_color(label: str) -> str:
    """Red / amber / green / grey for any status or severity label used
    anywhere in the app — the single source of truth behind every status
    chip, badge, and coloured table cell."""
    l = str(label).lower()
    if any(k in l for k in _RED_KEYWORDS):
        return STATUS_CRITICAL
    if any(k in l for k in _AMBER_KEYWORDS):
        return STATUS_WARNING
    if any(k in l for k in _GREEN_KEYWORDS):
        return STATUS_GOOD
    if any(k in l for k in _GREY_KEYWORDS):
        return STATUS_GREY
    return STATUS_GREY


def status_chip(label: str, icon: str = "●") -> str:
    """A small coloured, rounded badge for a status/severity label —
    renders via st.markdown(..., unsafe_allow_html=True)."""
    color = severity_color(label)
    text_color = "#0B1F33" if color in (STATUS_WARNING, STATUS_GOOD) else "#FFFFFF"
    prefix = f"{icon} " if icon else ""
    return (f"<span style='background:{color};color:{text_color};padding:2px 10px;"
            f"border-radius:10px;font-weight:600;font-size:0.82em;white-space:nowrap'>"
            f"{prefix}{label}</span>")


def tag_chip(label: str) -> str:
    """A small outlined tag (not a status) — used for "Agreed rule" /
    "Copilot-suggested" rule-source labels."""
    return (f"<span style='border:1px solid {NXT24_PURPLE};color:{NXT24_PURPLE};padding:1px 8px;"
            f"border-radius:10px;font-size:0.78em;white-space:nowrap'>{label}</span>")


def term_tip(label: str, tip: str) -> str:
    """An inline technical term with a native browser tooltip (no JS) —
    for jargon like "pacing ratio" or "z-score" shown inline in captions."""
    return (f"<span title=\"{tip}\" style='text-decoration:underline dotted;"
            f"cursor:help'>{label}</span>")


st.set_page_config(page_title="Campaign QA & Monitoring Copilot", layout="wide")

# NXT24 brand palette for navigation tabs + primary actions (UI only, no logic
# changes) — purple default/pressed, cyan for the active tab / hover states.
st.markdown(
    """
    <style>
    html, body, [class*="st-"] {
        font-size: 15px;
    }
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


def _add_today_marker(fig, as_of_date, label: str = "Today", color: str = "#f2a600") -> None:
    """A vertical line + label at a date on a plotly figure's x-axis.
    add_vline/add_hline with a datetime x and an annotation_text raise
    "Addition/subtraction of integers ... with Timestamp is no longer
    supported" on current plotly/pandas (it tries to offset the datetime
    by an integer pixel count internally) — add_shape/add_annotation with
    an ISO date string avoids that arithmetic entirely."""
    x = pd.Timestamp(as_of_date).date().isoformat()
    fig.add_shape(type="line", x0=x, x1=x, xref="x", y0=0, y1=1, yref="paper",
                  line=dict(dash="dot", color=color))
    fig.add_annotation(x=x, y=1, xref="x", yref="paper", text=label, showarrow=False,
                        yanchor="bottom", font=dict(color=color))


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


def _sheets_to_excel_bytes(sheets: dict) -> bytes:
    """{sheet_name: DataFrame} -> an in-memory .xlsx file's bytes, for a
    "download as Excel" button — each DataFrame becomes its own sheet,
    truncated to Excel's 31-character sheet-name limit."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            (df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)).to_excel(
                writer, sheet_name=name[:31], index=False)
    return buf.getvalue()


def _mark_last_run() -> None:
    st.session_state["last_run_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _compute_pacing_and_monitoring(setup_canonical, spend_canonical, as_of, manual_rows, tracker_df, incidents_df) -> dict:
    """The deterministic pacing + monitoring computation (no LLM anywhere in
    here) — shared by the Pacing & Monitoring tab's own "Run" button and the
    sidebar's Guided Demo "Load demo data" button, so both go through the
    exact same formulas/detectors on whatever canonical (setup, spend)
    DataFrames they're given."""
    result = agency_pacing.compute_pacing_table(
        setup_canonical, spend_canonical, as_of=as_of, manual_rows=manual_rows)
    result["unplanned"] = agency_pacing.detect_unplanned_spend(
        setup_canonical, spend_canonical, manual_rows=manual_rows)
    result["market_summary"] = agency_pacing.compute_market_summary(result["rows"])
    result["recommendations"] = agency_pacing.build_recommendations(result["rows"])
    result["anomalies"] = (agency_pacing.detect_spend_anomalies(spend_canonical)
                            if spend_canonical is not None else [])
    result["tracker_validation"] = (
        agency_pacing.validate_against_tracker(tracker_df, result["rows"])
        if tracker_df is not None else None)

    setup_rows_for_monitoring = agency_pacing.merge_manual_rows(
        agency_pacing.normalize_setup(setup_canonical), manual_rows or [])
    incidents = (monitoring_agent.detect_monitoring_anomalies(
                    setup_rows_for_monitoring, spend_canonical, as_of)
                 if spend_canonical is not None else [])
    incidents += monitoring_agent.build_underdelivery_incidents(result["rows"])
    severity_rank = {"High": 0, "Medium": 1, "Low": 2}
    incidents.sort(key=lambda i: (severity_rank.get(i["severity"], 3), -i["money_at_risk"]))
    result["incidents"] = incidents
    result["monitoring_recommendations"] = monitoring_agent.build_monitoring_recommendations(incidents)
    result["labels_evaluation"] = (
        monitoring_agent.evaluate_against_labels(incidents, incidents_df)
        if incidents_df is not None else {"status": "no_labels", "by_type": {}, "missed": [], "false_positives": []})
    return result


def _sample_demo_pacing_data():
    """A small, self-contained Setup + Spend (+ Labels) sample — performance
    columns and a labelled incident included — used only by the sidebar's
    Guided Demo "Load demo data" button, so the Pacing & Monitoring tab has
    something to show without requiring a file upload first."""
    setup = pd.DataFrame([{
        "account": "Acme Holiday Push", "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 31),
        "total_budget": 3100.0, "platform": "DV360", "market": "SE",
    }])
    spend_rows = [
        {"day": date(2026, 1, d), "account": "Acme Holiday Push", "cost": 100.0, "platform": "DV360",
         "impressions": 10000, "clicks": 100, "conversions": 10}
        for d in range(1, 8)
    ]
    spend_rows += [
        {"day": date(2026, 1, d), "account": "Acme Holiday Push", "cost": 400.0, "platform": "DV360",
         "impressions": 10000, "clicks": 100, "conversions": 10}
        for d in (8, 9)
    ]
    spend = pd.DataFrame(spend_rows)
    incidents_labels = pd.DataFrame([
        {"account": "Acme Holiday Push", "date": date(2026, 1, 8), "anomaly_type": "spend_spike", "platform": "DV360"},
        {"account": "Acme Holiday Push", "date": date(2026, 1, 9), "anomaly_type": "spend_spike", "platform": "DV360"},
    ])
    return setup, spend, incidents_labels, date(2026, 1, 20)


def _empty_panel(icon: str, title: str, next_action: str) -> None:
    """A friendly empty-state panel: an icon, a plain-language headline, and
    the concrete next action to take — used instead of a bare st.info()
    wherever a tab has nothing to show yet."""
    with st.container(border=True):
        st.markdown(f"#### {icon} {title}")
        st.caption(next_action)


def _guided_demo_banner(this_tab_label: str) -> None:
    """Shown at the top of a tab's content when Guided Demo is on: which
    step of the walkthrough we're on, what to do, and Prev/Next controls.
    Streamlit's tabs widget can't be switched programmatically, so "Next"
    advances the step and points at the tab to click rather than pretending
    to jump there."""
    if not st.session_state.get("guided_demo_on"):
        return
    n_steps = len(GUIDED_DEMO_STEPS)
    step = max(0, min(st.session_state.get("guided_demo_step", 0), n_steps - 1))
    target_tab, instruction = GUIDED_DEMO_STEPS[step]
    with st.container(border=True):
        st.progress((step + 1) / n_steps)
        st.markdown(f"**🧭 Guided demo — Step {step + 1}/{n_steps}: {target_tab}**")
        st.caption(instruction)
        if target_tab != this_tab_label:
            st.info(f"👉 Click the **{target_tab}** tab above to continue this step.")
        gc1, gc2, _gc3 = st.columns([1, 1, 4])
        if gc1.button("◀ Previous", key=f"guided-prev-{this_tab_label}", disabled=step == 0):
            st.session_state["guided_demo_step"] = step - 1
            st.rerun()
        if gc2.button("Next ▶", key=f"guided-next-{this_tab_label}", disabled=step == n_steps - 1):
            st.session_state["guided_demo_step"] = step + 1
            st.rerun()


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
        b2.markdown(f"**Rule set used**\n\n{tag_chip(rule_set)}", unsafe_allow_html=True)
        b3.markdown(f"**Copilot execution path**\n\n{exec_path}")
        b4.markdown(
            "**Data**\n\nPre-launch QA & pacing = **real**. "
            "Daily history & anomalies = **SYNTHETIC**."
        )


st.title("Campaign QA & Monitoring Copilot")
st.caption("Two agents. One control room. Humans approve every change.")

with st.sidebar:
    st.markdown("### 🧭 Campaign QA & Monitoring Copilot")
    st.caption("NXT24 N11 — Pre-launch QA + Pacing & Monitoring, one control room.")
    st.divider()

    st.header("Guided demo")
    st.session_state["guided_demo_on"] = st.toggle(
        "Guided demo", value=st.session_state.get("guided_demo_on", False), key="guided_demo_toggle",
        help="Step-by-step walkthrough: Home → Pre-launch QA → Pacing & Monitoring → "
             "Approval Queue → Audit Log → Evaluation.")
    if st.session_state["guided_demo_on"]:
        st.session_state.setdefault("guided_demo_step", 0)
        if st.button("📦 Load demo data", type="primary"):
            qa_outcome = _run_safely(real_governance.run_full_review,
                                      friendly="Could not load the bundled QA demo data.")
            demo_setup, demo_spend, demo_labels, demo_as_of = _sample_demo_pacing_data()
            pacing_outcome = _run_safely(
                _compute_pacing_and_monitoring, demo_setup, demo_spend, demo_as_of, [], None, demo_labels,
                friendly="Could not load the sample pacing & monitoring demo data.")
            if pacing_outcome is not None:
                st.session_state["pacing_agent_result"] = pacing_outcome
                _run_safely(pacing_monitoring_store.save_input, "pacing-agent", demo_setup, demo_spend,
                            demo_as_of, [], friendly="Could not save the demo run for Copilot/orchestrator tools.")
                _run_safely(pacing_monitoring_store.save_output, "pacing-agent", "pacing", pacing_outcome,
                            friendly="Could not save demo pacing output for Copilot/orchestrator tools.")
                _run_safely(pacing_monitoring_store.save_output, "pacing-agent", "incidents",
                            pacing_outcome["incidents"],
                            friendly="Could not save demo monitoring output for Copilot/orchestrator tools.")
            if qa_outcome is not None and pacing_outcome is not None:
                st.session_state["last_execution_path"] = "local tools (direct, deterministic pipeline) — demo data"
                _mark_last_run()
                st.success("Demo data loaded — QA findings, pacing, and monitoring incidents are ready below.")
                st.rerun()
    st.divider()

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
    st.caption(f"Active QA run: **{st.session_state['active_run_id']}**")
    _active_pacing = st.session_state.get("pacing_agent_result")
    st.caption(
        f"Active pacing run: **{len(_active_pacing['rows'])} campaign(s)**, as of {_active_pacing['as_of']}"
        if _active_pacing else "Active pacing run: **none yet**"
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
                st.session_state.pop("pacing_agent_result", None)
                st.session_state.pop("generic_run_result", None)
                st.session_state["guided_demo_step"] = 0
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

TAB_HOME = "🏠 Home"
TAB_UPLOAD = "Upload & Mapping"
TAB_DATA_HEALTH = "Data Health"
TAB_QA = "Pre-launch QA"
TAB_MONITOR = "Pacing & Monitoring"
TAB_QUEUE = "Approval Queue"
TAB_AUDIT = "Audit Log"
TAB_EVAL = "Evaluation"
TAB_CHAT = "Copilot"
TAB_SANDBOX = "Sandbox (synthetic)"

GUIDED_DEMO_STEPS = [
    (TAB_HOME, "Start here — two agents, one control room. Click **Load demo data** in the sidebar first."),
    (TAB_QA, "Review the pre-launch QA fails — each one shows expected vs. actual and the evidence."),
    (TAB_MONITOR, "Check the Pacing & Monitoring incidents — spend spikes, underdelivery, tracking failures."),
    (TAB_QUEUE, "Approve one item and reject one item — both need a reason."),
    (TAB_AUDIT, "See every proposal and decision written to the audit log."),
    (TAB_EVAL, "See precision/recall of the monitoring detectors vs. the labelled answer key."),
]


def _global_kpi_strip() -> None:
    """QA issues, monitoring incidents, items awaiting approval, money at
    risk, and when the agents last ran — one consistent strip, shown below
    the banner on every tab (the Pacing & Monitoring tab's own, more
    detailed strip stays as-is; these are the cross-agent totals)."""
    run_id = st.session_state.get("active_run_id", "provided-files")
    conn = get_conn()
    try:
        qa_fail_count = int(conn.execute(
            "SELECT COUNT(*) AS n FROM provided_qa_findings WHERE run_id = ? AND status = 'fail'", [run_id]
        ).fetchdf().iloc[0]["n"])
    except Exception:
        qa_fail_count = 0
    conn.close()

    pacing_result = st.session_state.get("pacing_agent_result")
    incidents = pacing_result.get("incidents", []) if pacing_result else []
    high = sum(1 for i in incidents if i["severity"] == "High")
    medium = sum(1 for i in incidents if i["severity"] == "Medium")
    low = sum(1 for i in incidents if i["severity"] == "Low")
    money_at_risk = sum(i.get("money_at_risk") or 0 for i in incidents)

    try:
        # QA proposals are queued under the active run; pacing/monitoring
        # proposals are always queued under the fixed "pacing-agent" run id
        # (see real_governance.submit_pacing_proposals/submit_monitoring_agent_proposals)
        # — both need checking for a true cross-agent total.
        awaiting = sum(
            1 for i in real_governance.list_queue(run_id=run_id) + real_governance.list_queue(run_id="pacing-agent")
            if i["status"] == real_governance.STATUS_PENDING
        )
    except Exception:
        awaiting = 0

    last_run = st.session_state.get("last_run_at", "Not run yet this session")

    with st.container(border=True):
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("QA issues", qa_fail_count)
        k2.metric("Monitoring incidents (H/M/L)", f"{high}/{medium}/{low}")
        k3.metric("Awaiting approval", awaiting)
        k4.metric("Money at risk", f"{money_at_risk:,.0f}")
        k5.metric("Last run", last_run)


_global_kpi_strip()

tabs = [TAB_HOME, TAB_UPLOAD, TAB_DATA_HEALTH, TAB_QA, TAB_MONITOR, TAB_QUEUE, TAB_AUDIT, TAB_EVAL, TAB_CHAT, TAB_SANDBOX]
_tab_objs = st.tabs(tabs)
_tab_map = dict(zip(tabs, _tab_objs))

# =============================================================================
# 0. Home
# =============================================================================
with _tab_map[TAB_HOME]:
    _guided_demo_banner(TAB_HOME)
    st.header("Campaign QA & Monitoring Copilot")
    st.caption("Two agents. One control room. Humans approve every change.")

    _home_run_id = st.session_state.get("active_run_id", "provided-files")
    conn = get_conn()
    try:
        _home_qa_fails = int(conn.execute(
            "SELECT COUNT(*) AS n FROM provided_qa_findings WHERE run_id = ? AND status = 'fail'", [_home_run_id]
        ).fetchdf().iloc[0]["n"])
    except Exception:
        _home_qa_fails = 0
    conn.close()
    try:
        _home_qa_queue = real_governance.list_queue(run_id=_home_run_id)
        _home_qa_awaiting = sum(1 for i in _home_qa_queue if i["source"] == "QA"
                                 and i["status"] == real_governance.STATUS_PENDING)
    except Exception:
        _home_qa_awaiting = 0

    _home_pacing_result = st.session_state.get("pacing_agent_result")
    _home_incidents = _home_pacing_result.get("incidents", []) if _home_pacing_result else []
    try:
        _home_mon_queue = real_governance.list_queue(run_id="pacing-agent")
        _home_mon_awaiting = sum(1 for i in _home_mon_queue if i["status"] == real_governance.STATUS_PENDING)
    except Exception:
        _home_mon_awaiting = 0

    hc1, hc2 = st.columns(2)
    with hc1:
        with st.container(border=True):
            st.subheader("🔎 Pre-launch QA Agent")
            st.caption("Checks the media plan vs. DSP setup against 48 agreed rules.")
            hm1, hm2, hm3 = st.columns(3)
            hm1.metric("Issues found", _home_qa_fails)
            hm2.metric("Awaiting approval", _home_qa_awaiting)
            hm3.metric("Last run", st.session_state.get("last_run_at", "—"))
            if st.button("Open Pre-launch QA →", key="home-to-qa", type="primary"):
                st.session_state["nav_hint"] = TAB_QA
                st.rerun()
    with hc2:
        with st.container(border=True):
            st.subheader("📈 Pacing & Monitoring Agent")
            st.caption("Pacing, spend spikes, underdelivery, tracking failures, CPA/CTR anomalies.")
            hm4, hm5, hm6 = st.columns(3)
            hm4.metric("Issues found", len(_home_incidents))
            hm5.metric("Awaiting approval", _home_mon_awaiting)
            hm6.metric("Last run", str(_home_pacing_result["as_of"]) if _home_pacing_result else "—")
            if st.button("Open Pacing & Monitoring →", key="home-to-monitor", type="primary"):
                st.session_state["nav_hint"] = TAB_MONITOR
                st.rerun()

    if st.session_state.get("nav_hint"):
        nh1, nh2 = st.columns([5, 1])
        nh1.info(f"👉 Click the **{st.session_state['nav_hint']}** tab above to continue.")
        if nh2.button("Dismiss"):
            st.session_state["nav_hint"] = None
            st.rerun()

    st.divider()
    st.subheader("How it works")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown("**1. Upload**\n\nMedia plan, DSP export, pacing workbook — or use the bundled demo files.")
    s2.markdown("**2. Agent checks**\n\nDeterministic rules + formulas + detectors; the AI only explains.")
    s3.markdown("**3. Human approves**\n\nEvery proposed change needs an Approve/Reject and a reason.")
    s4.markdown("**4. Audit log**\n\nEvery proposal and every decision is recorded, filterable, exportable.")

    st.divider()
    with st.container(border=True):
        st.markdown("🛡️ **Responsible AI**")
        st.caption(
            "Rules and formulas decide — the AI only explains and phrases recommendations. "
            "Nothing changes without a human approval. Every decision is logged."
        )

# =============================================================================
# 1. Upload & Mapping — the one flow's entry point
# =============================================================================
with _tab_map[TAB_UPLOAD]:
    _guided_demo_banner(TAB_UPLOAD)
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

    st.subheader("▶️ Upload files, or use the bundled real client files")
    st.caption(
        "Four files, each optional — anything left blank falls back to the bundled real "
        "client copy. Known real-client layouts (media brief, DV360 SDF export, QA Check "
        "List workbook, pacing doc) are auto-detected with zero clicks; anything else gets "
        "a column-mapping step to confirm before running."
    )

    EXCEL_TYPES = ["csv", "xlsx", "xls", "xlsm"]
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

    def _resolve_uploaded_doc(uploaded, upload_key: str, parse_fn, bundled_caption: str):
        """Shared flow for the QA checklist / pacing sheet uploaders: parse
        via the same bundled-file parser, auto-detecting the sheet; show a
        picker if ambiguous; fall back to the bundled copy on no-upload or
        a structural mismatch. Returns (resolved_result_dict_or_None,
        using_bundled: bool)."""
        if uploaded is None:
            return None, True

        file_bytes = uploaded.getvalue()
        result = _run_safely(parse_fn, file_bytes, uploaded.name, friendly=f"Could not read the {bundled_caption}.")
        if result is None:
            return None, True

        if result["status"] == "ambiguous":
            options = [c[0] for c in result["candidates"]] or result["sheets_available"]
            picked = st.selectbox(
                f"Multiple sheets in '{uploaded.name}' could be the {bundled_caption} — which one?",
                options, key=f"{upload_key}-sheet-pick",
            )
            result = _run_safely(parse_fn, file_bytes, uploaded.name, sheet_name=picked,
                                  friendly=f"Could not read the {bundled_caption}.")
            if result is None or result["status"] != "ok":
                st.error(f"Sheet '{picked}' doesn't look like a {bundled_caption} either — using the bundled copy.")
                return None, True

        if result["status"] in ("mismatch", "error"):
            st.error(f"{result['error']} Using the bundled {bundled_caption} instead.")
            return None, True

        st.success(f"✅ Using '{uploaded.name}' (sheet '{result['sheet_used']}') for the {bundled_caption}.")
        return result, False

    up_col1, up_col2 = st.columns(2)
    with up_col1:
        mp_upload = st.file_uploader("1. Media plan", type=EXCEL_TYPES, key="generic_mp_upload")
        checklist_upload = st.file_uploader("3. QA checklist", type=EXCEL_TYPES, key="real_checklist_upload")
    with up_col2:
        dsp_upload = st.file_uploader("2. DSP export", type=EXCEL_TYPES, key="generic_dsp_upload")
        pacing_upload = st.file_uploader("4. Pacing sheet", type=EXCEL_TYPES, key="real_pacing_upload")

    if mp_upload is not None:
        mp_bytes_resolved, mp_filename_resolved, mp_using_bundled = mp_upload.getvalue(), mp_upload.name, False
    else:
        with open(os.path.join(provided_data.PROVIDED_DIR, provided_data.MEDIA_PLAN_FILE), "rb") as f:
            mp_bytes_resolved = f.read()
        mp_filename_resolved, mp_using_bundled = provided_data.MEDIA_PLAN_FILE, True

    if dsp_upload is not None:
        dsp_bytes_resolved, dsp_filename_resolved, dsp_using_bundled = dsp_upload.getvalue(), dsp_upload.name, False
    else:
        with open(os.path.join(provided_data.PROVIDED_DIR, provided_data.SDF_EXPORT_FILE), "rb") as f:
            dsp_bytes_resolved = f.read()
        dsp_filename_resolved, dsp_using_bundled = provided_data.SDF_EXPORT_FILE, True

    from specialists import pacing_engine as _pacing_engine
    checklist_result, checklist_using_bundled = _resolve_uploaded_doc(
        checklist_upload, "real_checklist_upload", provided_data.parse_qa_checklist_bytes, "QA checklist")
    pacing_result_upload, pacing_using_bundled = _resolve_uploaded_doc(
        pacing_upload, "real_pacing_upload", _pacing_engine.parse_pacing_doc_bytes, "pacing sheet")
    st.session_state["real_pacing_spend_by_io"] = (
        None if pacing_using_bundled else pacing_result_upload["spend_by_io"]
    )

    _bundled_notes = []
    if mp_using_bundled:
        _bundled_notes.append("media plan")
    if dsp_using_bundled:
        _bundled_notes.append("DSP export")
    if checklist_using_bundled:
        _bundled_notes.append("QA checklist")
    if pacing_using_bundled:
        _bundled_notes.append("pacing sheet")
    if _bundled_notes:
        st.caption(f"ℹ️ Using the bundled {', '.join(_bundled_notes)} — nothing was uploaded for it above.")

    if checklist_result is not None:
        with st.expander(f"{len(checklist_result['rules'])} checklist row(s) parsed from your upload"):
            st.caption("Shown for traceability only — rule evaluation always uses the agreed 48-rule "
                       "checklist, never free text from a file.")
            st.dataframe(pd.DataFrame(checklist_result["rules"]), hide_index=True, height=180)
    if pacing_result_upload is not None:
        st.caption(f"{len(pacing_result_upload['spend_by_io'])} IO(s) with spend parsed from your pacing "
                   f"sheet upload (sheet '{pacing_result_upload['sheet_used']}') — used instead of the "
                   "bundled pacing sheet below.")

    if st.session_state.get("unified_mp_filename") != mp_filename_resolved:
        try:
            st.session_state["unified_mp_ing"] = generic_pipeline.ingest_and_map(
                mp_bytes_resolved, mp_filename_resolved, "media_plan")
            st.session_state["unified_mp_bytes"] = mp_bytes_resolved
            st.session_state["unified_mp_filename"] = mp_filename_resolved
        except Exception as e:
            st.error(f"Could not read media plan: {e}")
            _record_data_health(mp_filename_resolved, [{"issue": "generic_ingest_failed", "detail": str(e)}])

    if st.session_state.get("unified_dsp_filename") != dsp_filename_resolved:
        try:
            st.session_state["unified_dsp_ing"] = generic_pipeline.ingest_and_map(
                dsp_bytes_resolved, dsp_filename_resolved, "dsp_export")
            st.session_state["unified_dsp_bytes"] = dsp_bytes_resolved
            st.session_state["unified_dsp_filename"] = dsp_filename_resolved
        except Exception as e:
            st.error(f"Could not read DSP export: {e}")
            _record_data_health(dsp_filename_resolved, [{"issue": "generic_ingest_failed", "detail": str(e)}])

    mp_ing = st.session_state.get("unified_mp_ing")
    dsp_ing = st.session_state.get("unified_dsp_ing")

    mp_mapping = dsp_mapping = None
    mp_is_provided = bool(mp_ing and mp_ing.get("is_provided_media_plan"))
    dsp_is_sdf = bool(dsp_ing and dsp_ing.get("is_dv360_sdf"))
    if mp_ing and mp_is_provided:
        st.markdown("**Media plan**")
        st.success(
            f"✅ Detected the real client media-brief template ({mp_ing['row_count']} line(s)) — routed to the "
            "dedicated parser (header row and 'Total budget' read the same way as the bundled file). No "
            "column mapping needed, and a pre-fee column like 'Gross Budget' is never mistaken for it."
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
                     f"DSP export: {dsp_missing_required or 'none'}. Pick a source column above before running.")
        else:
            if mp_is_provided and dsp_is_sdf:
                st.info("Both files matched the real client's exact layout — this run will use the same "
                        "48-rule checklist, pacing, and monitoring the bundled files use, not the smaller "
                        "generic check set.")
            elif mp_soft_provided:
                st.info("The DSP export is the real client's DV360 SDF layout, and the media plan's core "
                        "fields (name/budget/dates) mapped with high confidence — this run will use the same "
                        "48-rule checklist (2 rules that need media-plan fields the generic schema doesn't "
                        "carry will show as \"Can't check\").")

            needs_confirmation = bool(mp_mapping) or bool(dsp_mapping)
            if needs_confirmation:
                confirmed_by = st.text_input("Your name (recorded in the audit log as who confirmed this mapping)",
                                              key="generic_confirmed_by", value="workshop user")
            else:
                confirmed_by = st.session_state.get("generic_confirmed_by") or "workshop user"

            if st.button("▶️ Run QA & monitoring", type="primary",
                         disabled=needs_confirmation and not confirmed_by.strip()):
                def _run_pipeline():
                    run_id = generic_pipeline.new_run_id("generic")
                    generic_pipeline.create_run(run_id, "generic", mp_ing["filename"], dsp_ing["filename"])
                    spend_override = st.session_state.get("real_pacing_spend_by_io")

                    if mp_is_provided and dsp_is_sdf:
                        from specialists import real_governance
                        real_governance.log_mapping_confirmation(
                            confirmed_by, run_id, "media_plan + dsp_export",
                            mp_ing["columns"] + dsp_ing["columns"],
                            "Auto-detected both files as the real client's exact layout — parsed with the "
                            "dedicated parsers, same 48-rule checklist as the bundled files, no column "
                            "mapping required.",
                        )
                        result = generic_pipeline.run_provided_pair_pipeline(
                            run_id, st.session_state["unified_mp_bytes"], st.session_state["unified_dsp_bytes"],
                            spend_by_io=spend_override)
                        return run_id, result

                    if mp_soft_provided:
                        from specialists import real_governance
                        generic_pipeline.confirm_mapping(run_id, "media_plan", mp_ing["columns"], mp_mapping, confirmed_by)
                        real_governance.log_mapping_confirmation(
                            confirmed_by, run_id, "dsp_export", dsp_ing["columns"],
                            "DSP export auto-detected as a DV360 SDF export; media plan columns were "
                            "remapped (not an exact template match) but core fields matched at high "
                            "confidence — ran the same 48-rule checklist as the bundled files.",
                        )
                        mp_mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_mapping)
                        mp_df_internal = generic_pipeline.canonical_mp_df_to_internal(mp_mapped_df, run_id)
                        result = generic_pipeline.run_provided_pair_pipeline_with_mp_df(
                            run_id, mp_df_internal, st.session_state["unified_dsp_bytes"], spend_by_io=spend_override)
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
                    result = generic_pipeline.run_generic_pipeline(run_id, mp_mapped_df, dsp_mapped_df)
                    return run_id, result

                with st.status("Running QA & monitoring...", expanded=True) as _status:
                    st.write("Detecting formats…")
                    st.write("Matching media plan lines to DSP records…")
                    st.write("Running the 48-rule checklist / pacing / monitoring…")
                    outcome = _run_safely(_run_pipeline, friendly="Could not run QA & monitoring on these files.")
                    st.write("Building the report and filling the approval queue…")
                    _status.update(label="Done" if outcome is not None else "Failed",
                                    state="complete" if outcome is not None else "error")
                if outcome is not None:
                    run_id, result = outcome
                    st.session_state["generic_run_result"] = result
                    st.session_state["active_run_id"] = run_id
                    st.session_state["last_execution_path"] = "local tools (direct, deterministic pipeline)"
                    _mark_last_run()
                    st.rerun()
    elif mp_ing is None or dsp_ing is None:
        st.info("Reading the media plan and DSP export...")

    if "generic_run_result" in st.session_state:
        r = st.session_state["generic_run_result"]
        if r["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE and r.get("rules_applied") == 48:
            st.caption(f"✅ Used the real client's **{r['rules_applied']} agreed rule(s)**.")
        else:
            st.caption(f"ℹ️ Used **{r['rules_applied']} Copilot-suggested check(s)** (canonical fields) — "
                       "neither file matched a known real-client layout.")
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
    _guided_demo_banner(TAB_QA)
    _run_id = st.session_state.get("active_run_id", "provided-files")
    if not has_real_data():
        _empty_panel("📋", "No QA run yet.",
                     "Go to **Upload & Mapping** and click \"Run QA & monitoring\" (or use the bundled files "
                     "with no upload needed), or turn on **Guided demo** in the sidebar and click "
                     "\"Load demo data\".")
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
                with st.container(border=True):
                    st.markdown(
                        f"{status_chip(first['severity'].upper())} "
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

        st.divider()
        st.subheader("⬇️ Download this report")
        _qa_dl1, _qa_dl2 = st.columns(2)
        _qa_excel_bytes = _run_safely(
            _sheets_to_excel_bytes,
            {"Fails": fails, "Data Gaps": gap_groups, "Passes": passes, "Match Table": matches},
            friendly="Could not build the Excel report.",
        )
        if _qa_excel_bytes is not None:
            _qa_dl1.download_button(
                "⬇️ Excel report (Fails / Data Gaps / Passes / Match Table)", _qa_excel_bytes,
                file_name=f"qa_report_{_run_id}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        _qa_dl2.download_button(
            "⬇️ Findings CSV", findings.to_csv(index=False),
            file_name=f"qa_findings_{_run_id}.csv", mime="text/csv",
        )

# =============================================================================
# 4. Pacing & Monitoring (real pacing + SYNTHETIC anomaly detection)
# =============================================================================
with _tab_map[TAB_MONITOR]:
    _guided_demo_banner(TAB_MONITOR)
    st.caption(
        "An autonomous pacing agent, independent of the QA tab above — its own upload, its "
        "own deterministic formula (no LLM in any calculation), its own recommendations. "
        "Only Campaign/Account name, Start Date, End Date, and Total Budget are required — "
        "Platform, Market, Brand, a daily Spend sheet, and a tracker sheet are all optional. "
        "Missing optional data is never zero-filled — it shows as \"-\" with a tooltip. "
        "Works from an uploaded Setup (+ optional Spend) sheet, manual entry below, or both."
    )

    pa_col1, pa_col2 = st.columns(2)
    with pa_col1:
        pacing_primary_upload = st.file_uploader(
            "Agency tracker (Setup + Spend, one workbook — or Setup alone, optional)",
            type=EXCEL_TYPES, key="pacing_primary_upload")
    with pa_col2:
        pacing_secondary_upload = st.file_uploader(
            "Spend file (optional — only if Setup and Spend are two separate files)",
            type=EXCEL_TYPES, key="pacing_secondary_upload")

    pacing_as_of = st.date_input(
        "Reporting date (\"as of\") — defaults to yesterday", value=date.today() - timedelta(days=1),
        key="pacing_as_of")

    classified = None
    setup_canonical, spend_canonical, tracker_df, incidents_df = None, None, None, None
    if pacing_primary_upload is not None:
        source = agency_pacing.ExcelPacingSource(
            pacing_primary_upload.getvalue(), pacing_primary_upload.name,
            pacing_secondary_upload.getvalue() if pacing_secondary_upload is not None else None,
            pacing_secondary_upload.name if pacing_secondary_upload is not None else None,
        )
        classified = _run_safely(source.load, friendly="Could not read the uploaded pacing file(s).")

        if classified is not None:
            setup_mapping, setup_canonical = agency_pacing.map_setup(classified["setup"])
            spend_mapping, spend_canonical = agency_pacing.map_spend(classified["spend"])

            if classified["setup"] is None:
                st.warning("Could not find a Setup sheet in the upload (needs at least Campaign/Start/End/Budget "
                           "columns) — you can still add campaigns manually below.")
            elif setup_canonical is None:
                st.markdown("**Setup sheet column mapping** (unsure about some required fields — confirm below):")
                setup_mapping = _mapping_editor("pacing_setup", classified["setup"], "pacing-setup")
                setup_canonical = (column_mapping.apply_mapping(classified["setup"]["dataframe"], setup_mapping)
                                    if not any(m["required"] and not m["matched_column"] for m in setup_mapping)
                                    else None)
            if classified["spend"] is None:
                st.caption("ℹ️ No Spend sheet found in the upload — pacing will be computed from dates/budget only.")
            elif spend_canonical is None:
                st.markdown("**Spend sheet column mapping** (unsure about some required fields — confirm below):")
                spend_mapping = _mapping_editor("pacing_spend", classified["spend"], "pacing-spend")
                spend_canonical = (column_mapping.apply_mapping(classified["spend"]["dataframe"], spend_mapping)
                                    if not any(m["required"] and not m["matched_column"] for m in spend_mapping)
                                    else None)

            if classified["tracker"] is not None:
                tracker_df = classified["tracker"]["dataframe"]
                st.caption(f"ℹ️ Also found a pre-calculated tracker sheet ('{classified['tracker']['sheet_used']}') "
                           "— see the Evaluation tab for an agent-vs-tracker comparison.")

            if classified["incidents"] is not None:
                _, incidents_canonical = agency_pacing.map_incidents(classified["incidents"])
                if incidents_canonical is not None:
                    incidents_df = incidents_canonical
                    st.caption(f"ℹ️ Also found an Incidents/Labels sheet "
                               f"('{classified['incidents']['sheet_used']}') — see the Evaluation tab for "
                               "precision/recall of the monitoring detectors against it.")

    st.markdown(
        f"**Built with:** setup {'✅' if setup_canonical is not None else '❌'} / "
        f"spend {'✅' if spend_canonical is not None else '❌'} / "
        f"tracker {'✅' if tracker_df is not None else '❌'} / "
        f"labels {'✅' if incidents_df is not None else '❌'}"
    )

    def _empty_manual_df():
        return pd.DataFrame({
            "Campaign*": pd.Series([], dtype="string"),
            "Start Date*": pd.Series([], dtype="datetime64[ns]"),
            "End Date*": pd.Series([], dtype="datetime64[ns]"),
            "Total Budget*": pd.Series([], dtype="float64"),
            "Platform": pd.Series([], dtype="string"),
            "Spend till date": pd.Series([], dtype="float64"),
            "Daily Spend": pd.Series([], dtype="float64"),
        })

    with st.expander("➕ Add campaigns manually", expanded=False):
        st.caption("Campaign, Start Date, End Date, and Total Budget are required (*). Manual rows merge with "
                   "any uploaded rows — a manual row wins over an uploaded row with the same Campaign + Platform.")
        manual_editor_df = _run_safely(
            st.data_editor,
            st.session_state.get("pacing_manual_df", _empty_manual_df()),
            num_rows="dynamic", use_container_width=True, key="pacing_manual_editor",
            column_config={
                "Start Date*": st.column_config.DateColumn("Start Date*"),
                "End Date*": st.column_config.DateColumn("End Date*"),
                "Total Budget*": st.column_config.NumberColumn("Total Budget*"),
                "Spend till date": st.column_config.NumberColumn("Spend till date"),
                "Daily Spend": st.column_config.NumberColumn("Daily Spend"),
            },
            friendly="Could not render the manual-entry table — resetting it.",
        )
        if manual_editor_df is None:
            manual_editor_df = _empty_manual_df()
            st.session_state.pop("pacing_manual_editor", None)
        st.session_state["pacing_manual_df"] = manual_editor_df

    manual_valid, manual_errors = [], []
    if not manual_editor_df.empty:
        manual_raw = manual_editor_df.rename(columns={
            "Campaign*": "Campaign", "Start Date*": "Start Date", "End Date*": "End Date",
            "Total Budget*": "Total Budget",
        }).to_dict("records")
        manual_raw = [r for r in manual_raw if any(v not in (None, "") for v in r.values())]
        manual_valid, manual_errors = agency_pacing.validate_manual_rows(manual_raw)
        if manual_errors:
            for e in manual_errors:
                st.error(f"Manual row {e['row_index'] + 1} ({e['account'] or 'no name'}): " + "; ".join(e["errors"]))

    can_run = setup_canonical is not None or manual_valid
    run_clicked = st.button("▶️ Run pacing & monitoring", type="primary", disabled=not can_run)
    if not can_run:
        _empty_panel("📭", "No campaigns to run yet.",
                     "Upload a pacing workbook above, add at least one valid campaign manually, or turn on "
                     "**Guided demo** in the sidebar and click \"Load demo data\".")

    if run_clicked:
        with st.status("Running pacing & monitoring...", expanded=True) as _status:
            st.write("Reading setup…")
            st.write("Computing pacing…")
            st.write("Detecting anomalies…")
            outcome = _run_safely(
                _compute_pacing_and_monitoring, setup_canonical, spend_canonical, pacing_as_of, manual_valid,
                tracker_df, incidents_df, friendly="Could not run the pacing & monitoring agent.")
            st.write("Drafting recommendations…")
            _status.update(label="Done" if outcome is not None else "Failed",
                            state="complete" if outcome is not None else "error")
        if outcome is not None:
            if manual_valid:
                _run_safely(
                    real_governance.log_manual_pacing_entry, "copilot", "pacing-agent", manual_valid,
                    friendly="Could not write the manual-entry audit log (pacing run itself succeeded).",
                )
            st.session_state["pacing_agent_result"] = outcome
            st.session_state["last_execution_path"] = "local tools (direct, deterministic pacing + monitoring agent)"
            _mark_last_run()
            _run_safely(
                pacing_monitoring_store.save_input, "pacing-agent", setup_canonical, spend_canonical,
                pacing_as_of, manual_valid, friendly="Could not save this run for Copilot/orchestrator tools.",
            )
            _run_safely(pacing_monitoring_store.save_output, "pacing-agent", "pacing", outcome,
                        friendly="Could not save pacing output for Copilot/orchestrator tools.")
            _run_safely(pacing_monitoring_store.save_output, "pacing-agent", "incidents", outcome["incidents"],
                        friendly="Could not save monitoring output for Copilot/orchestrator tools.")

    if "pacing_agent_result" in st.session_state:
        result = st.session_state["pacing_agent_result"]
        rows = result["rows"]

        incidents = result.get("incidents", [])
        monitoring_recs = result.get("monitoring_recommendations", [])
        high = sum(1 for i in incidents if i["severity"] == "High")
        medium = sum(1 for i in incidents if i["severity"] == "Medium")
        low = sum(1 for i in incidents if i["severity"] == "Low")
        money_at_risk_total = sum(i.get("money_at_risk") or 0 for i in incidents)
        _mon_proposals_preview = real_governance.build_monitoring_agent_proposals("pacing-agent", monitoring_recs)
        _mon_queue_now = {q["queue_id"]: q for q in real_governance.list_queue(run_id="pacing-agent")}
        awaiting_approval = sum(
            1 for p in _mon_proposals_preview
            if _mon_queue_now.get(p["queue_id"], {}).get("status", real_governance.STATUS_PENDING)
               == real_governance.STATUS_PENDING
        )

        st.divider()
        st.subheader(f"📊 Pacing — as of {result['as_of']}")
        if result.get("joined_on"):
            st.caption(f"Joined on: {result['joined_on']}")

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Campaigns monitored", len(rows))
        kpi2.metric("Incidents (High/Med/Low)", f"{high}/{medium}/{low}")
        kpi3.metric("Money at risk", f"{money_at_risk_total:,.2f}")
        kpi4.metric("Awaiting approval", awaiting_approval)

        if result["skipped"]:
            st.warning(f"{len(result['skipped'])} row(s) skipped — missing a required field:")
            st.dataframe(pd.DataFrame(result["skipped"]), use_container_width=True, hide_index=True)

        if not rows:
            st.info("No rows to show — every input row was skipped above.")
        else:
            table_df = pd.DataFrame(rows)[[
                "market", "platform", "account", "source", "start_date", "end_date", "total_days", "days_passed",
                "total_budget", "planned_daily_budget", "flight_status", "spend_till_date", "forecasted_spend",
                "avg_daily_budget_needed", "daily_spend", "pacing", "budget_difference", "status",
                "projected_spend", "projected_over_under",
            ]].rename(columns={
                "market": "Market", "platform": "Platform", "account": "Account", "source": "Source",
                "start_date": "Start", "end_date": "End", "total_days": "Total Days", "days_passed": "Days Passed",
                "total_budget": "Total Budget", "planned_daily_budget": "Planned Daily Budget",
                "flight_status": "Flight Status", "spend_till_date": "Spend till date",
                "forecasted_spend": "Forecasted Spend", "avg_daily_budget_needed": "Avg Spend (Daily Budget)",
                "daily_spend": "Daily Spend", "pacing": "Pacing", "budget_difference": "Budget Difference",
                "status": "Status", "projected_spend": "Projected end-of-flight spend (extra)",
                "projected_over_under": "Projected over/under vs budget (extra)",
            })
            spend_dependent_cols = [
                "Spend till date", "Forecasted Spend", "Avg Spend (Daily Budget)", "Daily Spend",
                "Pacing", "Budget Difference", "Projected end-of-flight spend (extra)",
                "Projected over/under vs budget (extra)",
            ]
            display_df = table_df.copy()
            for col in spend_dependent_cols:
                display_df[col] = display_df[col].apply(lambda v: "-" if v is None or pd.isna(v) else v)

            def _pacing_status_color(row):
                color = severity_color(row["Status"].split(" - ")[0] if " - " in row["Status"] else row["Status"])
                return [f"color: {color}; font-weight: 600" if col == "Status" else "" for col in row.index]

            st.dataframe(
                display_df.style.apply(_pacing_status_color, axis=1), use_container_width=True, hide_index=True,
                column_config={
                    **{c: st.column_config.Column(help="No spend data") for c in spend_dependent_cols},
                    "Pacing": st.column_config.Column(
                        help="Pacing ratio = spend to date ÷ expected spend to date (budget × days passed ÷ "
                             "total days). Over 1.0 = overpacing, under 1.0 = underpacing."),
                },
            )

        if result["flags"]:
            st.warning(f"{len(result['flags'])} account(s) have no spend data: " +
                       ", ".join(f"{f['account']} / {f['platform'] or '-'}" for f in result["flags"]))
        if rows:
            if result["unplanned"]:
                st.error(f"⚠️ Unplanned spend — {len(result['unplanned'])} account+platform combination(s) in the "
                         "Spend sheet never appear in Setup:")
                st.dataframe(pd.DataFrame(result["unplanned"]), use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("📍 Per-market summary")
            st.dataframe(pd.DataFrame(result["market_summary"]), use_container_width=True, hide_index=True)

            st.divider()
            st.subheader(f"💡 Recommendations — {len(result['recommendations'])} over/underpacing account(s)")
            if not result["recommendations"]:
                st.success("Every account is On Track — no recommendations.")
            else:
                for rec in result["recommendations"]:
                    with st.container(border=True):
                        st.markdown(f"**{rec['account']} / {rec['platform']}** ({rec.get('market', 'n/a')}) — {rec['finding']}")
                        st.caption(rec["evidence"])
                        st.markdown(f"**Proposed change:** {rec['proposed_change']}")
                        st.markdown(f"**Expected impact:** {rec['expected_impact']}")
                if st.button("Submit recommendations to Approval Queue"):
                    queue_result = _run_safely(
                        real_governance.submit_pacing_proposals, "pacing-agent", result["recommendations"],
                        friendly="Could not submit pacing recommendations to the approval queue.",
                    )
                    if queue_result is not None:
                        st.success(f"✅ {queue_result['newly_queued']} newly queued, "
                                   f"{queue_result['already_queued']} already queued (Source: Pacing).")

            st.divider()
            st.subheader(f"📈 Anomaly detection (real daily spend) — {len(result['anomalies'])} finding(s)")
            st.caption("Spike/drop vs. each account+platform's own trailing rolling baseline — no synthetic data.")
            if not result["anomalies"]:
                st.success("No spend anomalies detected.")
            else:
                st.dataframe(pd.DataFrame(result["anomalies"]), use_container_width=True, hide_index=True)

            st.divider()
            st.subheader(f"🚨 Monitoring & Action Feed — {len(incidents)} incident(s)")
            st.markdown(
                f"Rolling 7-day baseline (median + {term_tip('MAD', 'Median Absolute Deviation — a robust spread measure, resistant to one outlier')} "
                f"robust {term_tip('z-score', 'How many robust standard deviations a day is from its own 7-day baseline — above ~3 is treated as anomalous')}"
                ") detects spend spikes/drops, "
                "tracking failures, and CTR/CPA anomalies; underdelivery/overspend-risk incidents come "
                "straight from the pacing table above. Sorted by severity, then money at risk.",
                unsafe_allow_html=True,
            )
            if not incidents:
                st.success("No monitoring incidents detected.")
            else:
                _recs_by_key = {
                    (r["account"], r.get("platform"), r["anomaly_type"]): r for r in monitoring_recs
                }
                for inc, proposal in zip(incidents, _mon_proposals_preview):
                    rec = _recs_by_key.get((inc["account"], inc.get("platform"), inc["anomaly_type"]))
                    q_status = _mon_queue_now.get(proposal["queue_id"], {}).get("status", "Not submitted")
                    with st.container(border=True):
                        st.markdown(
                            f"{status_chip(inc['severity'])} "
                            f"<span style='background:#444;color:white;padding:2px 8px;border-radius:10px'>"
                            f"{inc['anomaly_type'].replace('_', ' ').title()}</span> &nbsp; "
                            f"**{inc['account']} / {inc.get('platform') or '-'}** &nbsp; "
                            f"<span style='color:#888'>{inc['first_date']} → {inc['last_date']} "
                            f"({inc['days_affected']} day(s))</span> &nbsp; "
                            f"status: {status_chip(q_status)}",
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"Expected (baseline/target): `{inc.get('baseline_median')}` — "
                                    f"Actual (peak): `{inc.get('peak_value')}` — "
                                    f"Money at risk: `{inc.get('money_at_risk')}`")
                        with st.expander("Evidence"):
                            st.dataframe(pd.DataFrame(inc["evidence"]), use_container_width=True, hide_index=True)
                        if rec:
                            st.markdown(f"**Cause:** {rec['cause']}")
                            st.markdown(f"**Recommendation:** {rec['proposed_change']}")
                if st.button("Submit monitoring recommendations to Approval Queue"):
                    mon_queue_result = _run_safely(
                        real_governance.submit_monitoring_agent_proposals, "pacing-agent", monitoring_recs,
                        friendly="Could not submit monitoring recommendations to the approval queue.",
                    )
                    if mon_queue_result is not None:
                        st.success(f"✅ {mon_queue_result['newly_queued']} newly queued, "
                                   f"{mon_queue_result['already_queued']} already queued (Source: Monitoring).")

            st.divider()
            st.subheader("📉 Per-campaign charts")
            _campaign_options = [(r["account"], r.get("platform")) for r in rows]
            if _campaign_options:
                _pick = st.selectbox(
                    "Campaign", _campaign_options,
                    format_func=lambda c: f"{c[0]} / {c[1] or '-'}", key="pacing_chart_campaign")
                _row = next(r for r in rows if (r["account"], r.get("platform")) == _pick)
                _daily = agency_pacing.normalize_spend(spend_canonical) if spend_canonical is not None else None
                _campaign_daily = (agency_pacing._spend_for(_daily, _pick[0], _pick[1])
                                    if _daily is not None and not _daily.empty else None)
                if _campaign_daily is None or _campaign_daily.empty:
                    st.info("No daily performance data for this campaign to chart.")
                else:
                    def _render_cumulative_chart():
                        metrics = monitoring_agent.compute_daily_metrics(_campaign_daily).sort_values("day")
                        metrics["cumulative_spend"] = metrics["cost"].cumsum()
                        fig = px.line(metrics, x="day", y="cumulative_spend", title="Cumulative spend vs budget")
                        fig.add_hline(y=_row["total_budget"], line_dash="dash",
                                      annotation_text="Total budget", line_color=COLOR_BUDGET)
                        _add_today_marker(fig, result["as_of"])
                        return fig, metrics

                    chart_result = _run_safely(_render_cumulative_chart, friendly="Chart unavailable.")
                    if chart_result is not None:
                        _cum_fig, _metrics = chart_result
                        st.plotly_chart(_cum_fig, use_container_width=True)

                        _incident_dates = {ev["date"] for i in incidents
                                            if i["account"] == _pick[0] and i.get("platform") == _pick[1]
                                            for ev in i["evidence"]}

                        def _render_mini_chart(metric_col, label):
                            mini = px.line(_metrics, x="day", y=metric_col, title=label)
                            flagged = _metrics[_metrics["day"].isin(_incident_dates)]
                            if not flagged.empty:
                                mini.add_scatter(x=flagged["day"], y=flagged[metric_col], mode="markers",
                                                  marker=dict(color=STATUS_CRITICAL, size=10), name="Incident day")
                            return mini

                        for metric_col, label in (("cost", "Daily cost"), ("ctr", "CTR"), ("cpa", "CPA")):
                            if metric_col not in _metrics.columns or _metrics[metric_col].isna().all():
                                continue
                            mini_fig = _run_safely(_render_mini_chart, metric_col, label, friendly="Chart unavailable.")
                            if mini_fig is not None:
                                st.plotly_chart(mini_fig, use_container_width=True)

            st.divider()
            st.subheader("⬇️ Download this report")
            _mon_excel_bytes = _run_safely(
                _sheets_to_excel_bytes,
                {"Pacing": pd.DataFrame(rows), "Incidents": pd.DataFrame(incidents),
                 "Recommendations": pd.DataFrame(monitoring_recs)},
                friendly="Could not build the Excel report.",
            )
            if _mon_excel_bytes is not None:
                st.download_button(
                    "⬇️ Excel report (Pacing / Incidents / Recommendations)", _mon_excel_bytes,
                    file_name="pacing_monitoring_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

# =============================================================================
# 5. Approval Queue
# =============================================================================
with _tab_map[TAB_QUEUE]:
    _guided_demo_banner(TAB_QUEUE)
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
            _empty_panel("📭", "Nothing queued yet.",
                         "Go to **Upload & Mapping** and run QA & monitoring, or **Pacing & Monitoring** "
                         "and run the pacing agent — findings flow into this queue automatically.")
        pending_all = [i for i in queue if i["status"] == real_governance.STATUS_PENDING]
        decided_all = [i for i in queue if i["status"] != real_governance.STATUS_PENDING]

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Pending", len(pending_all))
        t2.metric("Senior approval required", sum(1 for i in pending_all if i["risk_tier"] == "Senior approval required"))
        t3.metric("Approved", sum(1 for i in queue if i["status"] == real_governance.STATUS_APPROVED))
        t4.metric("Rejected", sum(1 for i in queue if i["status"] == real_governance.STATUS_REJECTED))

        if queue:
            st.divider()
            st.markdown("**Filters**")
            f1, f2, f3 = st.columns(3)
            _sources = sorted({i["source"] for i in queue})
            _severities = sorted({i["risk_tier"] for i in queue})
            _statuses = sorted({i["status"] for i in queue})
            picked_sources = f1.multiselect(
                "Source", _sources, default=_sources,
                format_func=lambda s: f"{s} ({sum(1 for i in queue if i['source'] == s)})")
            picked_tiers = f2.multiselect(
                "Risk tier", _severities, default=_severities,
                format_func=lambda s: f"{s} ({sum(1 for i in queue if i['risk_tier'] == s)})")
            picked_statuses = f3.multiselect(
                "Status", _statuses, default=_statuses,
                format_func=lambda s: f"{s} ({sum(1 for i in queue if i['status'] == s)})")

            def _money_at_risk(item):
                import re
                m = re.search(r"[\d,]+\.?\d*", str(item.get("expected_impact", "")))
                return float(m.group().replace(",", "")) if m else 0.0

            severity_rank = {"Senior approval required": 0, "Standard": 1}
            pending = sorted(
                [i for i in pending_all if i["source"] in picked_sources and i["risk_tier"] in picked_tiers
                 and i["status"] in picked_statuses],
                key=lambda i: (severity_rank.get(i["risk_tier"], 2), -_money_at_risk(i)),
            )
            decided = [i for i in decided_all if i["source"] in picked_sources and i["risk_tier"] in picked_tiers
                       and i["status"] in picked_statuses]
        else:
            pending, decided = pending_all, decided_all

        st.subheader(f"Pending — {len(pending)}")
        if queue and not pending_all:
            st.success("Nothing pending — every queued item has been decided.")
        elif queue and not pending:
            st.info("No pending items match the filters above.")
        for item in pending:
            with st.container(border=True):
                st.markdown(
                    f"{status_chip(item['source'], icon='')} {status_chip(item['risk_tier'])} &nbsp; "
                    f"**{item['line_item']}**",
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
        st.subheader(f"History (decided) — {len(decided)}")
        with st.expander(f"Show {len(decided)} decided item(s)"):
            if decided:
                st.dataframe(
                    pd.DataFrame(decided)[["queue_id", "source", "line_item", "finding", "risk_tier",
                                            "status", "reason", "actor", "decided_at"]],
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("No decisions recorded yet (for the current filters).")

# =============================================================================
# 6. Audit Log
# =============================================================================
with _tab_map[TAB_AUDIT]:
    _guided_demo_banner(TAB_AUDIT)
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
            _empty_panel("🗂️", "No audit entries yet.",
                         "Run QA & monitoring or the pacing agent, or make a decision in the "
                         "**Approval Queue** tab — every proposal and decision lands here.")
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
    _guided_demo_banner(TAB_EVAL)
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
            _empty_panel("🎯", "No answer key yet.",
                         "Run QA & monitoring on **Upload & Mapping**, or run the agent on "
                         "**Pacing & Monitoring**, first.")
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
            _empty_panel("🗂️", "No QA fails yet.", "Run QA & monitoring on **Upload & Mapping** first.")
        else:
            st.caption(qa_eval["note"])
            st.dataframe(pd.DataFrame(qa_eval["mapped"]), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🤖 Agent vs tracker — pacing agent validation")
    st.caption(
        "If the pacing agent's uploaded workbook also contains the agency tracker's own "
        "pre-calculated sheet (Spend till date / Pacing / Status columns), its numbers are "
        "compared row-by-row (by account+platform, tolerance 0.01) against this agent's own "
        "computed values."
    )
    _pacing_result = st.session_state.get("pacing_agent_result")
    if _pacing_result is None:
        st.info("No pacing agent run yet — go to **Pacing & Monitoring** and run it on a workbook "
                "that includes a tracker sheet.")
    else:
        validation = _pacing_result.get("tracker_validation")
        if validation is None:
            st.info("The uploaded pacing workbook had no detected tracker sheet to validate against.")
        elif validation["status"] == "no_tracker_columns":
            st.warning("A tracker-like sheet was detected but its Account/Platform columns couldn't be identified.")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Rows matching exactly", validation["matches"])
            c2.metric("Rows with a difference", len(validation["differences"]))
            if validation["differences"]:
                for diff in validation["differences"]:
                    with st.container(border=True):
                        st.markdown(f"**{diff['account']} / {diff['platform']}**")
                        for d in diff["diffs"]:
                            reason = f" — {d['reason']}" if d["reason"] else ""
                            st.markdown(f"- **{d['field']}**: tracker = `{d['tracker_value']}`, "
                                        f"agent = `{d['agent_value']}`{reason}")
            else:
                st.success("Every matched row agrees with the tracker within tolerance.")

    st.divider()
    st.subheader("📈 Monitoring — detector evaluation")
    if _pacing_result is None or not _pacing_result.get("incidents") and _pacing_result.get("labels_evaluation", {}).get("status") == "no_labels":
        st.info("No monitoring incidents or labelled replay yet — run **Pacing & Monitoring** with a Performance "
                "sheet (and optionally an Incidents/Labels sheet) to evaluate the detectors.")
    else:
        labels_eval = _pacing_result.get("labels_evaluation") or {"status": "no_labels", "by_type": {}}
        if labels_eval["status"] == "no_labels":
            st.caption(f"{len(_pacing_result.get('incidents', []))} incident(s) detected — no Incidents/Labels "
                       "sheet was uploaded, so no precision/recall is reported (would be fabricated otherwise).")
        else:
            st.caption("Evaluated on labelled replay — precision/recall per anomaly type against the uploaded "
                       "Incidents/Labels sheet.")
            eval_rows = [{"anomaly_type": t, **v} for t, v in labels_eval["by_type"].items()
                         if v["true_positives"] or v["false_positives"] or v["false_negatives"]]
            if eval_rows:
                st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No labelled incidents of any detector type to evaluate against.")
            if labels_eval["missed"]:
                st.warning(f"{len(labels_eval['missed'])} labelled incident(s) missed:")
                st.dataframe(pd.DataFrame(labels_eval["missed"]), use_container_width=True, hide_index=True)
            if labels_eval["false_positives"]:
                st.warning(f"{len(labels_eval['false_positives'])} detector flag(s) not in the labelled replay:")
                st.dataframe(pd.DataFrame(labels_eval["false_positives"]), use_container_width=True, hide_index=True)

# =============================================================================
# 8. Copilot
# =============================================================================
with _tab_map[TAB_CHAT]:
    _guided_demo_banner(TAB_CHAT)
    st.subheader("Ask the copilot about findings")
    st.caption(
        "Routes to the deployed AgentCore runtime first; if that call fails "
        "for any reason, falls back to the same agent running locally. Each "
        "reply is tagged with which path actually served it — shown in the "
        "banner above too."
    )

    _quick_prompts = [
        "What failed in pre-launch QA?",
        "Which campaigns are overpacing?",
        "Any tracking issues?",
        "What needs my approval?",
        "Summarise today for my manager",
    ]
    _qp_cols = st.columns(len(_quick_prompts))
    for _qp_col, _qp_text in zip(_qp_cols, _quick_prompts):
        if _qp_col.button(_qp_text, key=f"quickprompt-{_qp_text}"):
            st.session_state["queued_prompt"] = _qp_text
            st.rerun()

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

    prompt = st.chat_input("e.g. What setup errors were found this campaign?") or st.session_state.pop("queued_prompt", None)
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
            def _render_findings_chart():
                counts = sandbox_findings["error_type"].value_counts().reset_index()
                counts.columns = ["error_type", "count"]
                fig = px.bar(
                    counts, x="error_type", y="count", color="error_type",
                    color_discrete_map=ERROR_COLOR_MAP,
                )
                fig.update_traces(marker_line_width=0)
                fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="")
                return fig

            findings_fig = _run_safely(_render_findings_chart, friendly="Chart unavailable.")
            if findings_fig is not None:
                st.plotly_chart(findings_fig, use_container_width=True)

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
                with st.container(border=True):
                    st.markdown(
                        f"**#{item['queue_id']}** · finding #{item['finding_id']} · {status_chip(item['status'])}",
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
