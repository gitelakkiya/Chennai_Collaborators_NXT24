"""Step 6.1: Copilot Chat grounded ONLY in what's actually in the DB/queue/audit
log right now — QA findings, monitoring findings, the approval queue, and the
audit log. Every answer must cite the finding/queue/audit ID it's based on,
and say "Not enough evidence in the loaded findings/queue/audit log to answer
that." when the loaded data doesn't support an answer, rather than guessing or
pulling in general knowledge.

Two entry points, matched to the brief's "Haiku for simple lookups, Sonnet for
reasoning" split:
- grounded_lookup: direct lookups ("what's the status of qa::27::...?") -> Haiku.
- grounded_reasoning: anything that requires comparing/summarizing/explaining
  across multiple findings -> Sonnet.
"""
from model.load import load_model, load_explain_model

GROUNDING_SYSTEM_RULES = (
    "You are the Campaign QA Copilot's chat assistant. You may ONLY use the "
    "CONTEXT block below — QA findings, monitoring findings, the approval "
    "queue, and the audit log, as currently loaded. Never use outside "
    "knowledge about advertising, this client, or any campaign. "
    "Every claim you make must cite the specific id it came from in "
    "parentheses, e.g. (qa::27::MP-row12), (mon::spend_spike::1032592603), "
    "(queue_id: mon::unusual_cpa::1032592606), (pacing::Acme::DV360), "
    "(monagent::spend_spike::Acme::DV360::2026-01-08), or (audit_id: <uuid>). "
    "If the CONTEXT does not contain enough information to answer the "
    "question, reply with exactly: 'Not enough evidence in the loaded "
    "findings/queue/audit log to answer that.' Do not speculate beyond the "
    "CONTEXT to fill a gap."
)


def _qa_context() -> str:
    from db import get_conn

    conn = get_conn()
    df = conn.execute("SELECT * FROM provided_qa_findings").fetchdf()
    conn.close()
    if df.empty:
        return "QA FINDINGS: none loaded (run qa_check first)."
    lines = ["QA FINDINGS (id = qa::<rule_id>::<mp_row_id>):"]
    for _, r in df.iterrows():
        fid = f"qa::{r['rule_id']}::{r['mp_row_id']}"
        lines.append(
            f"- ({fid}) status={r['status']} level={r['level']} rule={r['description']!r} "
            f"evidence={r['evidence']!r} fix={r['fix']!r} io_id={r['io_id']}"
        )
    return "\n".join(lines)


def _monitoring_context() -> str:
    from db import get_conn

    conn = get_conn()
    df = conn.execute("SELECT * FROM monitoring_findings").fetchdf()
    conn.close()
    if df.empty:
        return "MONITORING FINDINGS: none loaded (run anomaly_detect first)."
    lines = ["MONITORING FINDINGS (SYNTHETIC data; id = mon::<anomaly_type>::<io_id>):"]
    for _, r in df.iterrows():
        fid = f"mon::{r['anomaly_type']}::{r['io_id']}"
        lines.append(
            f"- ({fid}) {r['description']!r} first_seen={r['first_seen']} last_seen={r['last_seen']} "
            f"count={r['occurrence_count']} likely_cause={r.get('likely_cause', '')!r} "
            f"recommended_action={r.get('recommended_action', '')!r}"
        )
    return "\n".join(lines)


def _queue_context() -> str:
    from specialists import real_governance

    items = real_governance.list_queue()
    if not items:
        return "APPROVAL QUEUE: empty (run submit_for_approval first)."
    lines = ["APPROVAL QUEUE (id = queue_id):"]
    for i in items:
        lines.append(
            f"- (queue_id: {i['queue_id']}) status={i['status']} source={i['source']} "
            f"line_item={i['line_item']} finding={i['finding']!r} risk_tier={i['risk_tier']} "
            f"reason={i.get('reason', '')!r}"
        )
    return "\n".join(lines)


def _audit_context() -> str:
    from specialists import real_governance

    items = real_governance.list_audit_log()
    if not items:
        return "AUDIT LOG: empty."
    lines = ["AUDIT LOG (id = audit_id):"]
    for i in items:
        lines.append(
            f"- (audit_id: {i['audit_id']}) {i['timestamp']} actor={i['actor']} "
            f"finding_id={i['finding_id']} decision={i['decision']!r} reason={i.get('reason', '')!r}"
        )
    return "\n".join(lines)


def _pacing_monitoring_context() -> str:
    """N11 benchmark: the autonomous pacing agent's rows and the
    deterministic monitoring agent's incidents, most recently saved for
    the active run_id — lets Copilot answer "which campaigns are
    overpacing?", "any tracking issues?", "why was X flagged?" grounded
    in the same real numbers the Pacing & Monitoring tab shows."""
    from specialists import pacing_monitoring_store

    run_id = "pacing-agent"
    pacing = pacing_monitoring_store.load_output(run_id, "pacing")
    incidents = pacing_monitoring_store.load_output(run_id, "incidents")
    if not pacing and not incidents:
        return "PACING & MONITORING: none loaded (run the Pacing & Monitoring tab's 'Run pacing & monitoring' first)."

    lines = []
    if pacing:
        lines.append("PACING ROWS (id = pacing::<account>::<platform>):")
        for r in pacing.get("rows", []):
            fid = f"pacing::{r['account']}::{r.get('platform')}"
            lines.append(
                f"- ({fid}) status={r['status']} pacing={r.get('pacing')} "
                f"spend_till_date={r.get('spend_till_date')} forecasted_spend={r.get('forecasted_spend')} "
                f"underdelivery_risk={r.get('underdelivery_risk')} overspend_risk={r.get('overspend_risk')}"
            )
    if incidents:
        lines.append("MONITORING INCIDENTS (id = monagent::<type>::<account>::<platform>::<first_date>):")
        for i in incidents:
            fid = f"monagent::{i['anomaly_type']}::{i['account']}::{i.get('platform')}::{i['first_date']}"
            lines.append(
                f"- ({fid}) type={i['anomaly_type']} severity={i['severity']} "
                f"dates={i['first_date']}..{i['last_date']} peak_value={i.get('peak_value')} "
                f"baseline={i.get('baseline_median')} money_at_risk={i.get('money_at_risk')}"
            )
    return "\n".join(lines)


def build_grounding_context() -> str:
    return "\n\n".join([
        _qa_context(), _monitoring_context(), _pacing_monitoring_context(), _queue_context(), _audit_context(),
    ])


_UNAVAILABLE_MESSAGE = (
    "The AI explanation is temporarily unavailable (the model is being throttled or timed "
    "out after retries). The underlying QA findings, monitoring findings, approval queue, "
    "and audit log are unaffected — please try the question again in a moment."
)


def grounded_lookup(question: str) -> str:
    """Simple, direct lookup against QA findings / monitoring findings /
    approval queue / audit log — e.g. 'what's the status of queue item X',
    'what did rule 27 fail on'. Uses Haiku since this is retrieval, not
    reasoning. Retries on throttle/timeout, then falls back to a plain
    unavailable message — never a raw exception/stack trace."""
    from strands import Agent

    from specialists.llm_resilience import call_with_retry

    agent = Agent(model=load_explain_model(), system_prompt=GROUNDING_SYSTEM_RULES)
    prompt = f"CONTEXT:\n{build_grounding_context()}\n\nQUESTION: {question}"
    try:
        return str(call_with_retry(agent, prompt))
    except Exception:
        return _UNAVAILABLE_MESSAGE


def grounded_reasoning(question: str) -> str:
    """Comparative or explanatory questions that require reasoning across
    multiple findings/queue items/audit entries — e.g. 'why is this line
    flagged senior approval', 'summarize all underdelivering lines'. Uses
    Sonnet since this is reasoning, not plain retrieval. Retries on
    throttle/timeout, then falls back to a plain unavailable message —
    never a raw exception/stack trace."""
    from strands import Agent

    from specialists.llm_resilience import call_with_retry

    agent = Agent(model=load_model(), system_prompt=GROUNDING_SYSTEM_RULES)
    prompt = f"CONTEXT:\n{build_grounding_context()}\n\nQUESTION: {question}"
    try:
        return str(call_with_retry(agent, prompt))
    except Exception:
        return _UNAVAILABLE_MESSAGE
