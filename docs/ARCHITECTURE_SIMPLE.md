# Architecture — Simplified View

A one-slide version of [ARCHITECTURE.md](../ARCHITECTURE.md), for the pitch deck or a quick explanation.

![Simplified architecture diagram](architecture_simple.png)

Generated from [`make_architecture_diagram_simple.py`](make_architecture_diagram_simple.py):

```bash
pip install diagrams   # needs the `dot` binary from graphviz too
python3 docs/make_architecture_diagram_simple.py
```

**Flow:** Reviewer uses the Streamlit dashboard, which calls the deployed AgentCore Runtime via
`boto3` `bedrock-agentcore.invoke_agent_runtime(payload={"prompt": ...})`. The runtime's HTTP
entrypoint (`main.py @app.entrypoint`) parses the payload and runs it through the Copilot Agent
(Strands), which runs QA/pacing checks against DuckDB and calls Claude (Sonnet/Haiku) via
`bedrock-runtime.converse()` for reasoning and explanations. Any proposed change goes to the
approval queue and is only applied after a human decision, with everything recorded in the audit
log (DynamoDB). The agent emits spans/logs to CloudWatch (Logs + GenAI traces) for observability.

For the full AWS-service-level diagram and design rationale, see [ARCHITECTURE.md](../ARCHITECTURE.md).
