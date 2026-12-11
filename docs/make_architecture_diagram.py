"""Generates docs/architecture.png — AWS-icon architecture diagram for the
Campaign QA & Monitoring Copilot. Run with: uv run python docs/make_architecture_diagram.py
(needs `diagrams` + the `dot` binary from graphviz; pip install diagrams).
"""
from diagrams import Cluster, Diagram, Edge
from diagrams.aws.database import Dynamodb
from diagrams.aws.general import Client, User
from diagrams.aws.management import Cloudwatch
from diagrams.aws.ml import Bedrock
from diagrams.aws.security import IAMRole as IAM
from diagrams.aws.storage import S3
from diagrams.generic.storage import Storage
from diagrams.onprem.client import Client as LocalProcess

GRAPH_ATTR = {
    "fontsize": "22",
    "bgcolor": "white",
    "pad": "0.4",
    "splines": "spline",
    "nodesep": "0.9",
    "ranksep": "1.1",
}

with Diagram(
    "Campaign QA & Monitoring Copilot — AWS Architecture",
    filename="docs/architecture",
    show=False,
    direction="TB",
    graph_attr=GRAPH_ATTR,
    outformat="png",
):
    reviewer = User("Reviewer /\nApprover")

    with Cluster("Local workshop environment"):
        dashboard = Client("Streamlit dashboard\ndashboard/app.py (:8501)")
        local_fallback = LocalProcess("Local fallback\nStrands Agent\n(same tools, in-process)")
        duckdb = Storage("DuckDB campaign.duckdb\n(working store: findings,\nmatches, pacing, runs)")

    reviewer >> Edge(label="HTTPS — view findings,\napprove / reject") >> dashboard
    dashboard >> Edge(label="on invoke failure:\nconstructs Agent() locally", style="dashed", color="#9E9E9E") >> local_fallback
    local_fallback >> Edge(label="same tool calls\n(duckdb.connect)", style="dotted") >> duckdb
    dashboard >> Edge(label="direct read\n(same tables)", style="dashed") >> duckdb

    with Cluster("AWS us-west-2"):
        uploads = S3("Amazon S3\nuploaded source files\n(media plan, SDF export,\nQA checklist, pacing doc)")

        with Cluster("Amazon Bedrock AgentCore"):
            entrypoint = Bedrock("HTTP entrypoint\nmain.py @app.entrypoint\ninvoke(payload, context)")
            runtime = Bedrock("Orchestrator agent\n(Strands) — agent.stream_async(prompt)")
            memory = Bedrock("AgentCore Memory\nsemantic + episodic")
            entrypoint >> Edge(
                label="parse_payload(payload)\n→ (prompt, actor_id)",
                color="#00796B",
            ) >> runtime
            runtime >> Edge(
                label="AgentCoreMemorySessionManager\nCreateEvent / RetrieveMemoryRecords",
                color="#6A1B9A",
            ) >> memory

        with Cluster("Amazon Bedrock foundation models"):
            sonnet = Bedrock("Claude Sonnet 5.5\n(reasoning / recommend)")
            haiku = Bedrock("Claude Haiku 4.5\n(explain / lookup)")

        with Cluster("Persistent governance store"):
            approval_q = Dynamodb("campaignqa-\napproval-queue")
            audit_log = Dynamodb("campaignqa-\naudit-log")

        iam = IAM("Execution role\nbedrock:InvokeModel,\ndynamodb:*Item, s3:GetObject")
        logs = Cloudwatch("CloudWatch Logs\n& GenAI traces")

    dashboard >> Edge(
        label="boto3 bedrock-agentcore\ninvoke_agent_runtime(\n  payload={'prompt': ...})",
        color="#2E7D32",
    ) >> entrypoint

    runtime >> Edge(label="GetObject\n(ingest provided files)") >> uploads
    runtime >> Edge(label="BedrockModel.converse()\nvia bedrock-runtime", color="#1565C0") >> sonnet
    runtime >> Edge(label="load_explain_model()\n.converse()", color="#1565C0") >> haiku
    runtime >> Edge(label="duckdb.connect()\nSQL read/write", color="#EF6C00") >> duckdb

    runtime >> Edge(
        label="submit_for_approval / log_decision\n→ pending_dynamo_writes (offline queue)\n→ flush: Table.put_item() / update_item()",
        color="#C62828",
    ) >> approval_q
    runtime >> Edge(
        label="flush: audit_table.put_item()",
        color="#C62828",
    ) >> audit_log

    runtime >> Edge(style="dotted", color="#616161") >> iam
    runtime >> Edge(label="emits spans / logs", style="dotted", color="#616161") >> logs
