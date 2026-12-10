"""Specialist agents, each exposed to the orchestrator as a single callable tool
(the "agents-as-tools" multi-agent pattern). Each specialist owns its own
low-level tools and system prompt; the orchestrator never calls the low-level
tools directly.
"""
from strands import Agent, tool

from model.load import load_model
from specialists import qa, monitoring, governance, evaluation, provided_data, pacing_engine, synthetic_monitoring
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
]
