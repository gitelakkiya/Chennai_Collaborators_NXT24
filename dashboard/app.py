import sys
import os

AGENT_DIR = os.path.join(os.path.dirname(__file__), "..", "app", "agent")
sys.path.insert(0, os.path.abspath(AGENT_DIR))

import streamlit as st
import plotly.express as px

import pandas as pd

from db import get_conn, init_schema
import synthetic_data
from specialists import qa, monitoring, governance, evaluation, upload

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


def campaign_days() -> int:
    conn = get_conn()
    rows = conn.execute("SELECT MIN(start_date) AS s, MAX(end_date) AS e FROM media_plan").fetchdf()
    conn.close()
    if rows.empty or rows.iloc[0]["s"] is None:
        return 0
    return (rows.iloc[0]["e"] - rows.iloc[0]["s"]).days + 1


st.title("Campaign QA & Monitoring Copilot")

with st.sidebar:
    st.header("1. Media plan")

    plan_file = st.file_uploader("Upload media plan CSV", type="csv", key="plan_upload")
    if plan_file is not None:
        try:
            plan_df = pd.read_csv(plan_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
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

    with st.expander("Expected media plan columns"):
        st.code(", ".join(upload.MEDIA_PLAN_COLUMNS.keys()))

    st.divider()
    st.header("2. Daily performance")

    perf_file = st.file_uploader("Upload daily performance CSV", type="csv", key="perf_upload")
    if perf_file is not None:
        try:
            perf_df = pd.read_csv(perf_file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            perf_df = None

        if perf_df is not None:
            check = upload.validate_daily_performance_csv(perf_df)
            if check["status"] == "ok":
                st.success(f"File looks good — {check['rows']} row(s) ready to load.")
                if st.button("Load this performance data", type="primary"):
                    result = upload.load_daily_performance_csv(perf_df)
                    if result["status"] == "loaded":
                        st.success(f"Loaded {result['rows']} performance rows.")
                        st.rerun()
                    else:
                        st.error(f"{len(result['issues'])} problem(s) found:")
                        st.dataframe(result["issues"], use_container_width=True)
            else:
                st.error(f"{len(check['issues'])} problem(s) found — fix the file and re-upload:")
                st.dataframe(check["issues"], use_container_width=True)

    with st.expander("Expected performance columns"):
        st.code(", ".join(upload.DAILY_PERFORMANCE_COLUMNS.keys()))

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

if not has_plan():
    st.info("No media plan loaded yet. Generate a sample campaign from the sidebar to get started.")
    st.stop()

tab_overview, tab_qa, tab_monitor, tab_governance, tab_eval, tab_chat = st.tabs(
    ["Overview", "Pre-Launch QA", "Daily Monitoring", "Governance Queue", "Evaluation", "Copilot Chat"]
)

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
        if result["status"] == "ok":
            st.success(f"All {result['line_items_checked']} line items passed structural QA.")
        else:
            st.warning(f"{len(result['issues'])} issue(s) found across {result['line_items_checked']} line items.")
            st.dataframe(result["issues"], use_container_width=True)

# ---- Daily Monitoring ----------------------------------------------------------
with tab_monitor:
    st.subheader("Replay daily performance")
    days = campaign_days()
    day_offset = st.slider("Day (0 = campaign start)", 0, max(days - 1, 0), 0)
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

    @st.cache_resource
    def _get_orchestrator():
        from model.load import load_model
        from agents import SPECIALIST_TOOLS
        from strands import Agent
        return Agent(
            model=load_model(),
            system_prompt=(
                "You are the Campaign QA and Monitoring Copilot. Answer questions "
                "about the loaded campaign's findings, approval queue, and detection "
                "accuracy. Use dashboard_snapshot for current state and delegate to "
                "the matching specialist tool for anything deeper."
            ),
            tools=SPECIALIST_TOOLS,
        )

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for role, text in st.session_state["chat_history"]:
        with st.chat_message(role):
            st.write(text)

    prompt = st.chat_input("e.g. What setup errors were found this campaign?")
    if prompt:
        st.session_state["chat_history"].append(("user", prompt))
        with st.chat_message("user"):
            st.write(prompt)
        agent = _get_orchestrator()
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = str(agent(prompt))
            st.write(response)
        st.session_state["chat_history"].append(("assistant", response))
