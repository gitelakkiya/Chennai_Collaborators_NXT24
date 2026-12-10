from functools import lru_cache

from strands import Agent
from strands.agent.conversation_manager.null_conversation_manager import NullConversationManager
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from model.load import load_model
from parse import parse_payload
from memory.session import get_memory_session_manager
from db import init_schema
from agents import SPECIALIST_TOOLS
from specialists import grounded_chat

DEFAULT_SYSTEM_PROMPT = (
    "You are the Campaign QA and Monitoring Copilot, an orchestrator that "
    "coordinates specialist agents across a campaign's lifecycle:\n"
    "1. Pre-launch QA — validate an uploaded media plan (delegate to qa_specialist)\n"
    "2. Monitoring — replay daily performance day by day to detect setup errors "
    "(delegate to monitoring_specialist)\n"
    "3. Governance (synthetic demo path) — route proposed fixes through an "
    "approval queue (delegate to governance_specialist)\n"
    "4. Evaluation — score detection accuracy against known issues (delegate to "
    "evaluation_specialist)\n"
    "5. Copilot chat — ANY chat message that isn't an explicit instruction to "
    "run one of the specific actions above (run a review, approve/reject an "
    "item, generate sample data) is a chat question and MUST be answered by "
    "delegating to chat_lookup or chat_reasoning, grounded ONLY in the "
    "currently loaded QA findings, monitoring findings, approval queue, and "
    "audit log — this includes questions that look unrelated to campaigns "
    "(general knowledge, off-topic small talk), since those tools are the "
    "ones that correctly say there's not enough evidence. For a direct lookup "
    "(status of an item, what a specific rule found), delegate to chat_lookup "
    "(Haiku). For anything needing comparison, summary, or explanation across "
    "multiple findings/queue items/audit entries, delegate to chat_reasoning "
    "(Sonnet). NEVER answer a chat question yourself, from outside knowledge, "
    "or without a finding/queue/audit id citation — always delegate to "
    "chat_lookup or chat_reasoning. dashboard_snapshot is only for a raw state "
    "dump, not for answering a specific findings question.\n\n"
    "For the REAL client files (agentcore/data/provided/), use the top-level "
    "tools directly instead of the synthetic-demo specialists: qa_check, "
    "pacing_check, anomaly_detect, recommend_action, explain_finding, "
    "submit_for_approval, log_decision — or run_full_review to do the first "
    "three plus submit_for_approval in one call. Rules decide pass/fail/pacing/"
    "anomaly status deterministically; you only explain or recommend. Nothing "
    "is ever applied without a human decision via log_decision (mandatory "
    "reason, never call it unless a human explicitly instructs you to approve "
    "or reject a specific queue item) — approved items are only ever marked "
    "'Approved - ready to apply', never pushed to the live DSP. Every proposal "
    "and decision is written to the DynamoDB audit log automatically.\n\n"
    "If no campaign data is loaded yet, tell the user exactly: 'No data loaded "
    "yet - upload files in Upload & Mapping / Pacing & Monitoring, or turn on "
    "Guided demo -> Load demo data.' Never mention an internal tool or function "
    "name (generate_sample_campaign, run_full_review, qa_check, etc.) to the "
    "user — describe actions in plain language instead. Always delegate domain "
    "work to the matching tool rather than answering from your own knowledge.\n\n"
    "To demonstrate the generic (any-layout) pipeline on a SECOND, differently-"
    "shaped media plan + DSP export (different columns, currency, date format "
    "than the real client files), use run_demo_second_plan — this is the tool "
    "for any request mentioning 'the second plan', 'second media plan', or "
    "'demo second plan'; do not confuse it with generate_sample_campaign "
    "(which creates a brand-new random synthetic plan, not this fixed demo "
    "fixture). Use list_pipeline_runs to see the run_id it produced."
)

init_schema()

# Define a collection of tools used by the model
tools = list(SPECIALIST_TOOLS)

def _make_conversation_manager():
    return NullConversationManager()

@lru_cache(maxsize=128)
def _get_agent(session_id: str, actor_id: str) -> Agent:
    """Given a session_id and actor_id, return or construct the corresponding Strands agent.
    Note: caching helps avoid repeated identity fetches on non-bedrock model loads
    and supports in-memory session management for local dev."""
    return Agent(
        model=load_model(),
        session_manager=get_memory_session_manager(session_id, actor_id),
        conversation_manager=_make_conversation_manager(),
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        tools=tools,
    )

def grounded_chat_response(payload: dict, prompt) -> str | None:
    """If the caller (the dashboard) sent a "context" field, this is a
    Copilot chat request that already carries its own grounded context —
    answer directly from grounded_chat, bypassing the general orchestrator
    agent entirely, and return the answer text. Returns None for every
    other payload shape (no context field, or a message-history payload),
    so the caller falls through to the normal agent/tool-calling path.

    This exists because the deployed AgentCore runtime has its own,
    separate DuckDB (reset on cold start) — without a caller-supplied
    context, the orchestrator's own chat_lookup/chat_reasoning tools would
    read that empty DB and report nothing loaded, even when the dashboard
    that made the request has real data. Bypassing the orchestrator here
    also means the answer can never surface one of its internal tool
    names, and skips the extra tool-call round trip that caused
    "Summarise today for my manager" to time out."""
    if not isinstance(payload, dict) or not isinstance(prompt, str):
        return None
    context = payload.get("context")
    if not isinstance(context, str):
        return None
    mode = payload.get("mode")
    answer_fn = grounded_chat.grounded_lookup if mode == "lookup" else grounded_chat.grounded_reasoning
    return answer_fn(prompt, context)


def create_app():
    app = BedrockAgentCoreApp()
    log = app.logger

    @app.entrypoint
    async def invoke(payload, context):
        log.info("Invoking Agent.....")

        session_id = getattr(context, "session_id", None) or "default-session"
        prompt, actor_id = parse_payload(payload)

        grounded_answer = grounded_chat_response(payload, prompt)
        if grounded_answer is not None:
            log.info(f"Answering a context-carrying Copilot request directly (session_id={session_id})")
            yield {"event": {"contentBlockDelta": {"delta": {"text": grounded_answer}}}}
            return

        log.info(f"Invoking with session_id={session_id} and actor_id={actor_id}")
        agent = _get_agent(session_id, actor_id)

        async for event in agent.stream_async(prompt):
            if not isinstance(event, dict) or "event" not in event:
                continue
            cbs = event["event"].get("contentBlockStart")
            if cbs is not None and not cbs.get("start"):
                continue
            yield event

    return app

app = create_app()
if __name__ == "__main__":
    app.run()
