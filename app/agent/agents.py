"""Specialist agents, each exposed to the orchestrator as a single callable tool
(the "agents-as-tools" multi-agent pattern). Each specialist owns its own
low-level tools and system prompt; the orchestrator never calls the low-level
tools directly.
"""
from strands import Agent, tool

from model.load import load_model, load_explain_model
from specialists import provided_data, pacing_engine, synthetic_monitoring, real_governance, grounded_chat, evaluation_real


# ---- Phase 3: real-data governance tools (brief's named tool set) ----------
# PROJECT_BRIEF.md names these directly on the orchestrator: qa_check,
# pacing_check, anomaly_detect, recommend_action, explain_finding,
# submit_for_approval, log_decision. These wrap the same deterministic
# engines used by the Real Data QA/Monitoring tabs — rules decide, the LLM
# only explains or recommends (never decides pass/fail itself).

@tool
def qa_check() -> dict:
    """Ingest the real client files and run the 48-rule pre-launch QA
    checklist against every matched media plan line (Workflow 1)."""
    return provided_data.ingest_provided_files()


@tool
def pacing_check() -> dict:
    """Apply the pacing doc's own formula/thresholds to real DSP delivery vs
    the media plan's budget and flight dates, for every matched line
    (Workflow 2, pacing half). Requires qa_check to have run first."""
    return pacing_engine.run_pacing_check()


@tool
def anomaly_detect() -> dict:
    """Generate SYNTHETIC daily delivery history and detect anomalies with a
    rolling z-score + Isolation Forest (Workflow 2, anomaly half). Requires
    qa_check to have run first."""
    return synthetic_monitoring.run_monitoring()


@tool
def recommend_action(io_id: str, anomaly_type: str) -> dict:
    """Get a fresh Sonnet-generated likely cause + recommended action for one
    grouped monitoring finding, identified by its Io Id and anomaly type
    (e.g. 'spend_spike'). Requires anomaly_detect to have run first."""
    from db import get_conn

    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM monitoring_findings WHERE io_id = ? AND anomaly_type = ?",
        [io_id, anomaly_type],
    ).fetchdf()
    conn.close()
    if row.empty:
        return {"status": "not_found", "io_id": io_id, "anomaly_type": anomaly_type}
    finding = row.iloc[0].to_dict()
    import json as _json
    finding["evidence_days"] = _json.loads(finding["evidence_days"])
    return synthetic_monitoring.recommend_action(finding)


@tool
def explain_finding(queue_id: str) -> str:
    """Explain one approval-queue item (QA fail or monitoring finding) in
    one or two plain-language sentences for a non-technical reviewer, using
    the cheapest model (Haiku) since this only explains — it never decides.
    """
    items = real_governance.list_queue()
    item = next((i for i in items if i["queue_id"] == queue_id), None)
    if item is None:
        return f"No queue item found with id {queue_id}."

    from specialists.llm_resilience import call_with_retry

    agent = Agent(
        model=load_explain_model(),
        system_prompt=(
            "You explain campaign QA/monitoring findings to a non-technical "
            "stakeholder in 1-2 plain sentences. No jargon, no markdown."
        ),
    )
    prompt = (
        f"Source: {item['source']}. Line item: {item['line_item']}. "
        f"Finding: {item['finding']}. Evidence: {item['evidence']}. "
        f"Proposed change: {item['proposed_change']}. Risk tier: {item['risk_tier']}."
    )
    try:
        return str(call_with_retry(agent, prompt))
    except Exception:
        return (
            f"{item['finding']} (plain-language explanation unavailable right now — "
            "the model is being throttled or timed out; the finding details above are unaffected)."
        )


@tool
def submit_for_approval() -> dict:
    """Push every current QA fail and monitoring finding into the single
    approval queue as a proposed action (source, line item, finding,
    evidence, proposed change, expected impact, risk tier). Idempotent — a
    human's prior decision on an item is never overwritten. Nothing is
    applied without a human decision via log_decision."""
    return real_governance.submit_all_proposals(actor="copilot")


@tool
def log_decision(queue_id: str, approve: bool, reason: str) -> dict:
    """Record a human's Approve/Reject decision on an approval-queue item,
    with a mandatory reason, and write it to the DynamoDB audit log. Only
    call this on an explicit human instruction relayed through chat — never
    decide on your own. Approving only marks the item 'Approved - ready to
    apply'; nothing is pushed to the live DSP."""
    return real_governance.decide(queue_id, approve, reason)


@tool
def run_demo_second_plan() -> dict:
    """Run the generic (any-layout) pipeline end to end against the bundled
    demo 'second media plan' + DSP export — a different column layout/
    currency/date format than the real client files, used to demonstrate
    that the generic pipeline works on ANY media plan, not just the one
    client's. Fills the approval queue the same way qa_check/run_full_review
    does for the real files, tagged with its own run_id (see
    list_pipeline_runs)."""
    from specialists import generic_pipeline

    return generic_pipeline.run_demo_second_plan()


@tool
def list_pipeline_runs() -> list:
    """List every ingestion run recorded so far — the original real-client-
    files run plus every generic (any-layout) upload run — with its file
    names and status. Use this when asked what data/runs are loaded, or to
    find a run_id to reference when answering a run-scoped question."""
    return real_governance.list_runs()


@tool
def run_full_review() -> dict:
    """Run both workflows end to end for the real client files — QA ingest
    and match, pacing, synthetic anomaly detection — and fill the approval
    queue from the results. Equivalent to calling qa_check, pacing_check,
    anomaly_detect, and submit_for_approval in sequence."""
    return real_governance.run_full_review()


# ---- Grounded chat (Copilot Chat) -------------------------------------------
# Grounded ONLY in QA findings, monitoring findings, the approval queue, and
# the audit log — never general knowledge. Every answer cites the finding/
# queue/audit id it came from, or says there's not enough evidence.

@tool
def chat_lookup(question: str) -> str:
    """Answer a simple, direct lookup question about a QA finding, monitoring
    finding, approval-queue item, or audit-log entry (e.g. 'what's the status
    of queue item X', 'what did rule 27 fail on'). Grounded only in the
    currently loaded findings/queue/audit log; cites the id behind the
    answer, or says there's not enough evidence. Uses the cheap model (Haiku)
    since this is retrieval, not reasoning."""
    return grounded_chat.grounded_lookup(question)


@tool
def chat_reasoning(question: str) -> str:
    """Answer a question that requires comparing, summarizing, or explaining
    across multiple QA findings / monitoring findings / approval-queue items
    / audit-log entries (e.g. 'why is this flagged senior approval',
    'summarize all underdelivering lines'). Grounded only in the currently
    loaded findings/queue/audit log; cites the id behind every claim, or says
    there's not enough evidence. Uses the reasoning model (Sonnet)."""
    return grounded_chat.grounded_reasoning(question)


# ---- N11 benchmark: autonomous pacing + deterministic monitoring agent ----
# Additive tools, independent of the QA/old-synthetic-monitoring tools above.
# Operate on whatever the Pacing & Monitoring tab most recently saved for a
# run_id via specialists/pacing_monitoring_store.py (upload or manual entry)
# — "ingest once, tools read the DB after", same pattern as
# qa_check_provided_files/run_full_review.

@tool
def run_pacing(run_id: str = "pacing-agent") -> dict:
    """Recompute the autonomous agency-tracker pacing table (deterministic
    formula, no LLM) for the Setup/Performance/manual data most recently
    saved from the Pacing & Monitoring tab for this run_id. Requires that
    tab's "Run pacing & monitoring" to have run at least once for this
    run_id first."""
    from specialists import agency_pacing, pacing_monitoring_store

    cached = pacing_monitoring_store.load_input(run_id)
    if cached is None:
        return {"status": "no_data",
                "message": f"No pacing input saved for run_id={run_id!r} — "
                           "run it from the Pacing & Monitoring tab first."}
    result = agency_pacing.compute_pacing_table(
        cached["setup_df"], cached["performance_df"], as_of=cached["as_of"], manual_rows=cached["manual_rows"])
    pacing_monitoring_store.save_output(run_id, "pacing", result)
    return result


@tool
def detect_monitoring_anomalies(run_id: str = "pacing-agent") -> list:
    """Run the deterministic rolling-baseline anomaly detectors (spend
    spike/drop, tracking failure, CTR/CPA anomalies) against the daily
    performance data most recently saved for this run_id, grouped into one
    incident per campaign+anomaly-type with severity and money at risk."""
    from datetime import date as _date

    from specialists import agency_pacing, monitoring_agent, pacing_monitoring_store

    cached = pacing_monitoring_store.load_input(run_id)
    if cached is None:
        return []
    setup_rows = agency_pacing.merge_manual_rows(
        agency_pacing.normalize_setup(cached["setup_df"]), cached["manual_rows"] or [])
    incidents = monitoring_agent.detect_monitoring_anomalies(
        setup_rows, cached["performance_df"], cached["as_of"] or _date.today())
    pacing_monitoring_store.save_output(run_id, "incidents", incidents)
    return incidents


@tool
def recommend_monitoring_actions(run_id: str = "pacing-agent") -> list:
    """Build evidence-based recommendations (deterministic cause + a
    concrete numeric action, expected vs actual, evidence, expected
    impact) for every monitoring incident most recently detected for this
    run_id. Requires detect_monitoring_anomalies to have run first."""
    from specialists import monitoring_agent, pacing_monitoring_store

    incidents = pacing_monitoring_store.load_output(run_id, "incidents") or []
    return monitoring_agent.build_monitoring_recommendations(incidents)


@tool
def evaluate_anomalies_vs_answer_key() -> dict:
    """Score real anomaly_detect findings against the SYNTHETIC planted
    answer key: precision, recall, misses with reasons, false positives with
    reasons. Labeled 'evaluated on synthetic labelled data' since the
    underlying daily history is generated. Requires anomaly_detect to have
    run first."""
    return evaluation_real.evaluate_anomalies_against_answer_key()


@tool
def evaluate_qa_vs_known_categories() -> dict:
    """Map every real QA fail to its closest known error category from the
    Expected Errors & Incidents sheet. This is a category mapping, NOT a
    scored evaluation — that sheet has no per-rule ground truth, so no
    precision/recall is reported for it. Requires qa_check to have run
    first."""
    return evaluation_real.evaluate_qa_against_categories()


SPECIALIST_TOOLS = [
    # Phase 3: real-data path, named directly on the orchestrator per PROJECT_BRIEF.md
    qa_check,
    pacing_check,
    anomaly_detect,
    recommend_action,
    explain_finding,
    submit_for_approval,
    log_decision,
    run_full_review,
    run_demo_second_plan,
    list_pipeline_runs,
    chat_lookup,
    chat_reasoning,
    evaluate_anomalies_vs_answer_key,
    evaluate_qa_vs_known_categories,
    # N11 benchmark: autonomous pacing + deterministic monitoring agent (additive)
    run_pacing,
    detect_monitoring_anomalies,
    recommend_monitoring_actions,
]
