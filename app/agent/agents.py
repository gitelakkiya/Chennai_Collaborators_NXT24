"""Specialist agents, each exposed to the orchestrator as a single callable tool
(the "agents-as-tools" multi-agent pattern). Each specialist owns its own
low-level tools and system prompt; the orchestrator never calls the low-level
tools directly.
"""
from strands import Agent, tool

from model.load import load_model, load_explain_model
from specialists import qa, monitoring, governance, evaluation, provided_data, pacing_engine, synthetic_monitoring, real_governance, grounded_chat, evaluation_real
from specialists.data_tools import generate_campaign_data, get_dashboard_snapshot


# ---- QA specialist ---------------------------------------------------------

@tool
def qa_check_media_plan() -> dict:
    """Run structural validation checks on the currently loaded (synthetic) media plan."""
    return qa.run_pre_launch_qa()


@tool
def qa_check_provided_files() -> dict:
    """Ingest the real client files in agentcore/data/provided/ (media plan,
    DSP SDF export, QA checklist, pacing doc), match every media plan line to
    a DSP insertion order with a confidence score and method a human can
    verify, then run the real 48-rule QA checklist against every matched
    pair. Persists the match table and findings so they can be reviewed
    later. Use this for the real client data, not the synthetic demo path.
    """
    return provided_data.ingest_provided_files()


qa_agent = Agent(
    model=load_model(),
    system_prompt=(
        "You are the Pre-Launch QA specialist for a campaign QA copilot. "
        "For the real client files, use qa_check_provided_files — it matches "
        "media plan lines to DSP insertion orders (reporting match confidence "
        "and method for human verification) and runs the real QA checklist, "
        "honestly reporting 'cant_check' wherever a rule has no supporting "
        "data in either file. For the synthetic demo path, use "
        "qa_check_media_plan instead. Summarize issues clearly, grouped by "
        "line item, always show match confidence next to any finding derived "
        "from a match, and state whether the plan is safe to launch."
    ),
    tools=[qa_check_media_plan, qa_check_provided_files],
)


@tool
def qa_specialist(request: str) -> str:
    """Delegate a pre-launch media plan QA question or validation request to
    the QA specialist agent. Use this before a campaign goes live.
    """
    return str(qa_agent(request))


# ---- Monitoring specialist --------------------------------------------------

@tool
def monitoring_replay_day(day_offset: int) -> dict:
    """Replay a single day (0-indexed from campaign start) of performance data
    against the plan and detect setup errors for that day."""
    return monitoring.replay_day(day_offset)


@tool
def monitoring_replay_range(num_days: int) -> dict:
    """Replay multiple days sequentially from campaign start, day by day."""
    return monitoring.replay_all_days(num_days)


@tool
def pacing_check_provided_files() -> dict:
    """Apply the pacing doc's own formula and thresholds (read live from
    Pacing Sheet_Test.xlsx) to real DSP delivery vs the media plan's budget
    and flight dates, for every line item Phase 1 matched. Reports budget,
    flight dates, spend to date, expected spend to date, pacing ratio, and
    status (On pace / Caution / Underdelivering), labeled as an agreed rule
    from the pacing doc. Requires qa_check_provided_files to have run first.
    """
    return pacing_engine.run_pacing_check()


@tool
def detect_anomalies_synthetic() -> dict:
    """Generate SYNTHETIC 30-day daily delivery history (spend, impressions,
    clicks, conversions, CTR, CPA) per matched line item — the provided files
    have no real day-by-day history, only snapshots — with 5 labeled
    anomalies planted (spend spike, underdelivery, tracking failure, unusual
    CPA, unusual CTR) and an answer key saved. Detects anomalies with a
    rolling-baseline z-score plus Isolation Forest, groups repeats into one
    finding per line item (first seen, last seen, count), and attaches a
    Sonnet-generated likely cause + recommended action to each finding. Does
    NOT queue anything for approval. Requires qa_check_provided_files to have
    run first (reuses its matches).
    """
    return synthetic_monitoring.run_monitoring()


monitoring_agent = Agent(
    model=load_model(),
    system_prompt=(
        "You are the Monitoring specialist for a campaign QA copilot. For the "
        "real client data, use pacing_check_provided_files (always cite it as "
        "'Agreed rule: pacing doc' and show the formula/thresholds) and "
        "detect_anomalies_synthetic (always label its output SYNTHETIC — it is "
        "generated history, not real delivery data — and report each finding "
        "with first/last seen, count, likely cause, and recommended action; "
        "never say anything was approved or changed, only recommended). For "
        "the synthetic demo path, use monitoring_replay_day/range instead. "
        "Summarize findings clearly, grouped by line item."
    ),
    tools=[monitoring_replay_day, monitoring_replay_range, pacing_check_provided_files, detect_anomalies_synthetic],
)


@tool
def monitoring_specialist(request: str) -> str:
    """Delegate a daily performance replay / anomaly-detection request to the
    Monitoring specialist agent.
    """
    return str(monitoring_agent(request))


# ---- Governance specialist ---------------------------------------------------

@tool
def governance_propose(finding_id: int) -> dict:
    """Propose a governance action for a finding and add it to the approval queue."""
    return governance.propose_change(finding_id)


@tool
def governance_decide(queue_id: int, approve: bool) -> dict:
    """Approve or reject a pending governance queue item."""
    return governance.decide(queue_id, approve)


@tool
def governance_list_queue(status: str = "") -> list:
    """List approval queue items, optionally filtered by status (pending/approved/rejected)."""
    return governance.list_queue(status or None)


governance_agent = Agent(
    model=load_model(),
    system_prompt=(
        "You are the Governance specialist for a campaign QA copilot. "
        "Proposed fixes for detected setup errors must go through you before "
        "anything changes live. Use governance_propose to queue a fix for a "
        "given finding_id, governance_list_queue to inspect the queue, and "
        "governance_decide to record a human approval/rejection decision. "
        "Never claim a change is live — only report queue status."
    ),
    tools=[governance_propose, governance_decide, governance_list_queue],
)


@tool
def governance_specialist(request: str) -> str:
    """Delegate an approval-queue request (propose/list/approve/reject a
    governance action for a finding) to the Governance specialist agent.
    """
    return str(governance_agent(request))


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


# ---- Evaluation specialist ---------------------------------------------------

@tool
def evaluation_score_detection() -> dict:
    """Compare detected findings against known ground-truth injected errors
    and score detection precision/recall/F1."""
    return evaluation.evaluate_detection_accuracy()


evaluation_agent = Agent(
    model=load_model(),
    system_prompt=(
        "You are the Evaluation specialist for a campaign QA copilot. Use "
        "evaluation_score_detection to compare detected setup errors against "
        "known ground truth and explain detection accuracy in plain language: "
        "what was caught, what was missed (false negatives), and any false "
        "alarms (false positives)."
    ),
    tools=[evaluation_score_detection],
)


@tool
def evaluation_specialist(request: str) -> str:
    """Delegate a detection-accuracy / evaluation question to the Evaluation
    specialist agent.
    """
    return str(evaluation_agent(request))


# ---- Data tool (available directly to the orchestrator, not a sub-agent) ---

@tool
def generate_sample_campaign(num_line_items: int = 6) -> dict:
    """Generate a brand new random sample media plan and daily performance
    history (with intentionally injected setup errors) to QA and monitor."""
    return generate_campaign_data(num_line_items)


@tool
def dashboard_snapshot() -> dict:
    """Get a snapshot of current plan, findings, and approval queue state for
    answering copilot chat questions."""
    return get_dashboard_snapshot()


SPECIALIST_TOOLS = [
    generate_sample_campaign,
    dashboard_snapshot,
    qa_specialist,
    monitoring_specialist,
    governance_specialist,
    evaluation_specialist,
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
