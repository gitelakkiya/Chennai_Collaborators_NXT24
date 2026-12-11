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
    "CONTEXT to fill a gap. Never mention internal tool, function, or "
    "endpoint names (e.g. run_full_review, qa_check, generate_sample_campaign) "
    "to the user — describe what to do in plain language instead."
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


def grounded_lookup(question: str, context: str | None = None) -> str:
    """Simple, direct lookup against QA findings / monitoring findings /
    approval queue / audit log — e.g. 'what's the status of queue item X',
    'what did rule 27 fail on'. Uses Haiku since this is retrieval, not
    reasoning. Retries on throttle/timeout, then falls back to a plain
    unavailable message — never a raw exception/stack trace.

    context, when given, is used verbatim instead of rebuilding it from this
    process's own DB — the caller (the dashboard, or main.py's entrypoint
    acting on a payload the dashboard sent) may be a different process than
    the one that actually has the loaded data (e.g. the AgentCore runtime
    has its own, separate DuckDB from the local dashboard's)."""
    from strands import Agent

    from specialists.llm_resilience import call_with_retry

    agent = Agent(model=load_explain_model(), system_prompt=GROUNDING_SYSTEM_RULES)
    prompt = f"CONTEXT:\n{context if context is not None else build_grounding_context()}\n\nQUESTION: {question}"
    try:
        return str(call_with_retry(agent, prompt))
    except Exception:
        return _UNAVAILABLE_MESSAGE


def grounded_reasoning(question: str, context: str | None = None) -> str:
    """Comparative or explanatory questions that require reasoning across
    multiple findings/queue items/audit entries — e.g. 'why is this line
    flagged senior approval', 'summarize all underdelivering lines'. Uses
    Sonnet since this is reasoning, not plain retrieval. Retries on
    throttle/timeout, then falls back to a plain unavailable message —
    never a raw exception/stack trace.

    context, when given, is used verbatim instead of rebuilding it from this
    process's own DB — see grounded_lookup's docstring."""
    from strands import Agent

    from specialists.llm_resilience import call_with_retry

    agent = Agent(model=load_model(), system_prompt=GROUNDING_SYSTEM_RULES)
    prompt = f"CONTEXT:\n{context if context is not None else build_grounding_context()}\n\nQUESTION: {question}"
    try:
        return str(call_with_retry(agent, prompt))
    except Exception:
        return _UNAVAILABLE_MESSAGE


# ---- Compact, run-scoped context for Copilot requests (dashboard-built) ---
# The dashboard builds this itself and sends it with every Copilot request —
# to AgentCore AND to the local fallback — because the deployed AgentCore
# runtime has its own, separate DuckDB (resets on cold start) and otherwise
# has no way to see what's actually loaded in the dashboard right now.

MAX_CONTEXT_CHARS = 12000
NO_DATA_MESSAGE = (
    "No data loaded yet — upload files in Upload & Mapping / Pacing & "
    "Monitoring, or turn on Guided demo → Load demo data."
)


def _qa_fails_and_gaps(run_id: str) -> tuple[list[dict], list[dict]]:
    from db import get_conn

    conn = get_conn()
    findings = conn.execute(
        "SELECT * FROM provided_qa_findings WHERE run_id = ?", [run_id]
    ).fetchdf()
    conn.close()
    fails = findings[findings["status"] == "fail"] if not findings.empty else findings
    gaps = findings[findings["status"] == "cant_check"] if not findings.empty else findings
    gap_summary = (
        gaps.groupby(["rule_id", "description"])["mp_row_id"].nunique()
        .reset_index(name="lines_affected").to_dict("records")
    ) if not gaps.empty else []
    return fails.to_dict("records"), gap_summary


def _pacing_rows_and_incidents() -> tuple[list[dict], list[dict]]:
    from specialists import pacing_monitoring_store

    run_id = "pacing-agent"
    pacing = pacing_monitoring_store.load_output(run_id, "pacing")
    incidents = pacing_monitoring_store.load_output(run_id, "incidents")
    rows = pacing.get("rows", []) if isinstance(pacing, dict) else []
    return rows, incidents or []


def _queue_items() -> list[dict]:
    from specialists import real_governance

    try:
        return real_governance.list_queue()
    except Exception:
        return []


def _audit_entries(limit: int = 20) -> list[dict]:
    from specialists import real_governance

    try:
        items = real_governance.list_audit_log()
    except Exception:
        return []
    return items[-limit:]


def has_any_loaded_data(qa_run_id: str) -> bool:
    """True if there's anything at all to ground a Copilot answer in — QA
    fails/gaps, pacing rows, monitoring incidents, or a non-empty approval
    queue. Used to short-circuit straight to NO_DATA_MESSAGE without ever
    calling a model (faster, cheaper, and avoids any risk of the model
    inventing an answer when there's nothing loaded)."""
    fails, gaps = _qa_fails_and_gaps(qa_run_id)
    rows, incidents = _pacing_rows_and_incidents()
    return bool(fails or gaps or rows or incidents or _queue_items())


def build_active_context(qa_run_id: str) -> str:
    """A compact, run-scoped grounding context for the ACTIVE QA run and the
    pacing agent's most recent run: QA fails with ids + a data-gaps summary
    (not the full pass list), pacing rows with status, monitoring incidents
    with ids, approval-queue items with status, and the last 20 audit
    entries — capped at MAX_CONTEXT_CHARS so a Copilot request never ships
    an unbounded payload."""
    fails, gap_summary = _qa_fails_and_gaps(qa_run_id)
    pacing_rows, incidents = _pacing_rows_and_incidents()
    queue = _queue_items()
    audit = _audit_entries()

    sections = []

    if not fails and not gap_summary:
        sections.append(f"QA ({qa_run_id}): no fails or data gaps loaded.")
    else:
        lines = [f"QA FAILS ({qa_run_id}, id = qa::<rule_id>::<mp_row_id>):"]
        for r in fails:
            fid = f"qa::{r['rule_id']}::{r['mp_row_id']}"
            lines.append(f"- ({fid}) rule={r['description']!r} evidence={r['evidence']!r} fix={r['fix']!r}")
        if gap_summary:
            lines.append("QA DATA GAPS (summary, not a full list):")
            for g in gap_summary:
                lines.append(f"- rule {g['rule_id']} ({g['description']!r}): "
                              f"{g['lines_affected']} line(s) can't be checked")
        sections.append("\n".join(lines))

    if not pacing_rows and not incidents:
        sections.append("PACING & MONITORING: none loaded.")
    else:
        lines = []
        if pacing_rows:
            lines.append("PACING ROWS (id = pacing::<account>::<platform>):")
            for r in pacing_rows:
                fid = f"pacing::{r['account']}::{r.get('platform')}"
                lines.append(f"- ({fid}) status={r['status']} pacing={r.get('pacing')} "
                              f"spend_till_date={r.get('spend_till_date')} "
                              f"forecasted_spend={r.get('forecasted_spend')}")
        if incidents:
            lines.append("MONITORING INCIDENTS (id = monagent::<type>::<account>::<platform>::<first_date>):")
            for i in incidents:
                fid = f"monagent::{i['anomaly_type']}::{i['account']}::{i.get('platform')}::{i['first_date']}"
                lines.append(f"- ({fid}) severity={i['severity']} dates={i['first_date']}..{i['last_date']} "
                              f"money_at_risk={i.get('money_at_risk')}")
        sections.append("\n".join(lines))

    if not queue:
        sections.append("APPROVAL QUEUE: empty.")
    else:
        lines = ["APPROVAL QUEUE (id = queue_id):"]
        for q in queue:
            lines.append(f"- (queue_id: {q['queue_id']}) status={q['status']} source={q['source']} "
                          f"line_item={q['line_item']} risk_tier={q['risk_tier']}")
        sections.append("\n".join(lines))

    if not audit:
        sections.append("AUDIT LOG: empty.")
    else:
        lines = ["AUDIT LOG (last 20, id = audit_id):"]
        for a in audit:
            lines.append(f"- (audit_id: {a['audit_id']}) {a['timestamp']} "
                          f"decision={a['decision']!r} reason={a.get('reason', '')!r}")
        sections.append("\n".join(lines))

    context = "\n\n".join(sections)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n...(truncated)"
    return context


# ---- Deterministic "summarise today" + a best-effort Haiku polish --------

def _money_at_risk(item: dict) -> float:
    """Best-effort parse of a dollar amount out of a free-text
    expected_impact string. Never raises — a missing/malformed amount (e.g.
    "", ",", ".", "abc") just sorts as 0.0 instead of crashing the caller."""
    import re

    m = re.search(r"\d[\d,]*(?:\.\d+)?", str(item.get("expected_impact", "") if item else ""))
    if not m:
        return 0.0
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return 0.0


def build_deterministic_summary(qa_run_id: str) -> str:
    """Counts, the top 3 issues by money at risk, and approval counts —
    computed directly from the loaded data, no LLM involved. This is always
    shown verbatim if the Haiku polish step below fails or times out, so
    "Summarise today for my manager" can never come back empty."""
    from specialists import real_governance

    fails, gap_summary = _qa_fails_and_gaps(qa_run_id)
    pacing_rows, incidents = _pacing_rows_and_incidents()
    queue = _queue_items()

    high = sum(1 for i in incidents if i.get("severity") == "High")
    medium = sum(1 for i in incidents if i.get("severity") == "Medium")
    low = sum(1 for i in incidents if i.get("severity") == "Low")
    pending = sum(1 for q in queue if q["status"] == real_governance.STATUS_PENDING)
    approved = sum(1 for q in queue if q["status"] == real_governance.STATUS_APPROVED)
    rejected = sum(1 for q in queue if q["status"] == real_governance.STATUS_REJECTED)

    top_issues = sorted(incidents, key=lambda i: -(i.get("money_at_risk") or 0))[:3]

    lines = [
        f"QA: {len(fails)} fail(s), {len(gap_summary)} rule(s) with data gaps.",
        f"Pacing & Monitoring: {len(pacing_rows)} campaign(s) tracked, "
        f"{len(incidents)} incident(s) (High {high} / Medium {medium} / Low {low}).",
        f"Approvals: {pending} pending, {approved} approved, {rejected} rejected.",
    ]
    if top_issues:
        lines.append("Top issues by money at risk:")
        for i in top_issues:
            lines.append(f"- {i['account']} / {i.get('platform') or '-'}: {i['anomaly_type'].replace('_', ' ')}, "
                         f"money at risk {i.get('money_at_risk')} "
                         f"(monagent::{i['anomaly_type']}::{i['account']}::{i.get('platform')}::{i['first_date']})")
    else:
        lines.append("No monitoring incidents with money at risk right now.")
    return "\n".join(lines)


def summarize_for_manager(qa_run_id: str, timeout_s: float = 20.0) -> tuple[str, str]:
    """"Summarise today for my manager": build the deterministic summary
    first, then give Haiku up to timeout_s to polish the wording (max 400
    tokens) into manager-friendly prose. On any failure or timeout, the
    deterministic summary itself is returned — never a "couldn't produce a
    summary" message. Returns (text, path_used)."""
    import concurrent.futures

    deterministic = build_deterministic_summary(qa_run_id)

    def _polish():
        from strands import Agent

        from model.load import load_summary_polish_model

        agent = Agent(
            model=load_summary_polish_model(),
            system_prompt=(
                "Rewrite the following campaign status summary as 3-5 short, "
                "clear sentences for a manager update. Do not invent, add, or "
                "drop any number, id, or fact — only rephrase what's given. "
                "Never mention internal tool or function names."
            ),
        )
        return str(agent(deterministic))

    # Not a `with` block: ThreadPoolExecutor.__exit__ calls shutdown(wait=True),
    # which would block until the polish call finishes anyway — defeating the
    # timeout below if Bedrock is slow/hung. shutdown(wait=False) lets this
    # function return on time regardless of how long the background call takes.
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_polish)
    try:
        result = future.result(timeout=timeout_s)
        executor.shutdown(wait=False)
        return result, "deterministic summary, Haiku-polished"
    except Exception:
        executor.shutdown(wait=False)
        return deterministic, "deterministic summary (polish unavailable)"
