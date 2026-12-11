"""Generates docs/architecture_simple.png — a simplified, high-level view of the
Campaign QA & Monitoring Copilot architecture (fewer nodes than architecture.png,
good for a one-slide pitch deck). Run with:
    uv run python docs/make_architecture_diagram_simple.py
(needs `diagrams` + the `dot` binary from graphviz; pip install diagrams).
"""
from diagrams import Cluster, Diagram, Edge
from diagrams.aws.database import Dynamodb
from diagrams.aws.general import User
from diagrams.aws.management import Cloudwatch
from diagrams.aws.ml import Bedrock
from diagrams.generic.storage import Storage

GRAPH_ATTR = {
    "fontsize": "22",
    "bgcolor": "white",
    "pad": "0.4",
    "splines": "spline",
    "nodesep": "1.0",
    "ranksep": "1.2",
}

with Diagram(
    "Campaign QA & Monitoring Copilot — Simplified Architecture",
    filename="docs/architecture_simple",
    show=False,
    direction="LR",
    graph_attr=GRAPH_ATTR,
    outformat="png",
):
    reviewer = User("Reviewer")
    dashboard = User("Streamlit\nDashboard")

    with Cluster("Amazon Bedrock AgentCore Runtime"):
        entrypoint = Bedrock("HTTP entrypoint\nmain.py @app.entrypoint")
        agent = Bedrock("Copilot Agent\n(Strands)\nQA + pacing checks,\nrecommendations")
        entrypoint >> Edge(label="parse_payload →\nagent.stream_async(prompt)") >> agent

    models = Bedrock("Claude (Sonnet/Haiku)\nreasoning & explain")
    data = Storage("DuckDB\nplans · findings · pacing")
    governance = Dynamodb("Approval queue\n& audit log")
    logs = Cloudwatch("CloudWatch\nLogs & GenAI traces")

    reviewer >> Edge(label="review & approve/reject") >> dashboard
    dashboard >> Edge(
        label="boto3 bedrock-agentcore\ninvoke_agent_runtime(\n  payload={'prompt': ...})",
    ) >> entrypoint
    agent >> Edge(label="reasoning calls\n(bedrock-runtime converse)") >> models
    agent >> Edge(label="read/write") >> data
    agent >> Edge(label="propose change\n(needs approval)") >> governance
    governance >> Edge(label="decision", style="dashed") >> agent
    agent >> Edge(label="emits spans / logs", style="dotted", color="#616161") >> logs
