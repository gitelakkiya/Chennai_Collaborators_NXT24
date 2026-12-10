"""Phase 3 deploy: call the orchestrator running on Bedrock AgentCore Runtime,
with the local in-process Strands agent as an automatic fallback if the
AgentCore call fails for any reason (not deployed yet, cold-start timeout,
network issue). The dashboard shows which path actually served the request.
"""
import json
import os
import uuid

import boto3
import yaml
from botocore.config import Config

AGENTCORE_CONFIG = os.path.join(os.path.dirname(__file__), ".bedrock_agentcore.yaml")
AGENTCORE_REGION = "us-west-2"
# run_full_review does QA + pacing + anomaly detection + a Sonnet call per
# monitoring finding — comfortably over boto3's 60s default read timeout.
_CLIENT_CONFIG = Config(read_timeout=280, connect_timeout=10)
# runtimeSessionId has a minimum length of 33 chars; a bare uuid4 (36 chars)
# clears it, but pad explicitly so any future caller-supplied id is safe too.
_MIN_SESSION_ID_LEN = 33

PATH_AGENTCORE = "AgentCore runtime"
PATH_LOCAL = "local fallback"


def get_agent_runtime_arn() -> str | None:
    if not os.path.exists(AGENTCORE_CONFIG):
        return None
    with open(AGENTCORE_CONFIG) as f:
        cfg = yaml.safe_load(f)
    try:
        default_agent = cfg["default_agent"]
        return cfg["agents"][default_agent]["bedrock_agentcore"]["agent_arn"]
    except (KeyError, TypeError):
        return None


def invoke_agentcore(prompt: str, session_id: str | None = None) -> str:
    """Invoke the deployed orchestrator. Raises on any failure — callers
    should catch and fall back to the local agent."""
    arn = get_agent_runtime_arn()
    if not arn:
        raise RuntimeError("No deployed AgentCore runtime ARN found in .bedrock_agentcore.yaml")

    session_id = session_id or str(uuid.uuid4())
    if len(session_id) < _MIN_SESSION_ID_LEN:
        session_id = (session_id + "-" + str(uuid.uuid4()))[:64]

    client = boto3.client("bedrock-agentcore", region_name=AGENTCORE_REGION, config=_CLIENT_CONFIG)
    response = client.invoke_agent_runtime(
        agentRuntimeArn=arn,
        runtimeSessionId=session_id,
        contentType="application/json",
        accept="application/json",
        payload=json.dumps({"prompt": prompt}).encode("utf-8"),
    )
    body = response["response"].read()
    return _extract_text(body)


def _delta_text(event: dict) -> str | None:
    """main.py's entrypoint yields raw Bedrock Converse stream events
    ({"event": {"contentBlockDelta": {"delta": {"text": "..."}}}}) — pull
    the text chunk out of one such event, if present."""
    try:
        return event["event"]["contentBlockDelta"]["delta"]["text"]
    except (KeyError, TypeError):
        return None


def _extract_text(body: bytes) -> str:
    text_as_str = body.decode("utf-8", errors="replace")

    # Single JSON object or array (non-streamed response).
    try:
        parsed = json.loads(text_as_str)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        delta = _delta_text(parsed)
        if delta is not None:
            return delta
        return parsed.get("result") or parsed.get("output") or parsed.get("message") or json.dumps(parsed)

    events = parsed if isinstance(parsed, list) else None
    if events is None:
        # Newline-delimited JSON (one stream event per line) or SSE "data: {...}" lines.
        events = []
        for line in text_as_str.splitlines():
            line = line.strip()
            if line.startswith("data:"):
                line = line[len("data:"):].strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    chunks = [t for e in events if isinstance(e, dict) for t in [_delta_text(e)] if t]
    if chunks:
        return "".join(chunks)
    return text_as_str


def invoke_orchestrator(prompt: str, local_agent_factory, session_id: str | None = None) -> tuple[str, str]:
    """Try AgentCore first, fall back to a locally-constructed agent on any
    failure. local_agent_factory is a zero-arg callable returning a Strands
    Agent (called lazily, only if the remote call fails). Returns
    (response_text, path_used) so the UI can show which one actually ran."""
    try:
        return invoke_agentcore(prompt, session_id), PATH_AGENTCORE
    except Exception:
        agent = local_agent_factory()
        return str(agent(prompt)), PATH_LOCAL
