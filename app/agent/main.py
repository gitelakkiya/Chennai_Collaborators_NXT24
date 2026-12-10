from functools import lru_cache

from strands import Agent
from strands.agent.conversation_manager.null_conversation_manager import NullConversationManager
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from model.load import load_model
from parse import parse_payload
from memory.session import get_memory_session_manager
from db import init_schema
from agents import SPECIALIST_TOOLS

DEFAULT_SYSTEM_PROMPT = (
    "You are the Campaign QA and Monitoring Copilot, an orchestrator that "
    "coordinates specialist agents across a campaign's lifecycle:\n"
    "1. Pre-launch QA — validate an uploaded media plan (delegate to qa_specialist)\n"
    "2. Monitoring — replay daily performance day by day to detect setup errors "
    "(delegate to monitoring_specialist)\n"
    "3. Governance — route proposed fixes through an approval queue (delegate to "
    "governance_specialist)\n"
    "4. Evaluation — score detection accuracy against known issues (delegate to "
    "evaluation_specialist)\n"
    "5. Copilot chat — answer questions about findings using dashboard_snapshot "
    "for current state\n\n"
    "If no campaign data is loaded yet, offer to call generate_sample_campaign "
    "to create a random sample media plan + daily performance history to work "
    "with. Always delegate domain work to the matching specialist tool rather "
    "than answering from your own knowledge."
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

def create_app():
    app = BedrockAgentCoreApp()
    log = app.logger

    @app.entrypoint
    async def invoke(payload, context):
        log.info("Invoking Agent.....")

        session_id = getattr(context, "session_id", None) or "default-session"
        prompt, actor_id = parse_payload(payload)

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
