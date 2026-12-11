# Architecture — Campaign QA & Monitoring Copilot

Reflects the actual implementation (see [PROGRESS.md](PROGRESS.md) and [PROJECT_BRIEF.md](PROJECT_BRIEF.md)).

For a one-slide, simplified version of this diagram, see [docs/ARCHITECTURE_SIMPLE.md](docs/ARCHITECTURE_SIMPLE.md).

## AWS service diagram

![Architecture diagram with AWS service icons](docs/architecture.png)

Generated from [`docs/make_architecture_diagram.py`](docs/make_architecture_diagram.py) using the
[`diagrams`](https://diagrams.mingrammer.com/) library (official AWS icon set). Regenerate with:

```bash
pip install diagrams   # needs the `dot` binary from graphviz too
python3 docs/make_architecture_diagram.py
```

## Mermaid flow (text-diffable alternative)

```mermaid
flowchart TB
    subgraph CLIENT["Client-provided data (data/provided/)"]
        MP[Media plan .xlsx]
        SDF[DV360 SDF export .xlsx]
        QAC[QA checklist .xlsx]
        PACE[Pacing doc .xlsx]
    end

    subgraph UI["Streamlit Dashboard (local, dashboard/app.py)"]
        TABS["Tabs: Pre-launch QA · Pacing/Monitoring ·
Approval Queue · Audit Log · Copilot Chat"]
    end

    HUMAN(("Reviewer /
Approver"))

    subgraph CLIENTLIB["agentcore_client.py"]
        TRY["Try: invoke_agent_runtime()"]
        FALLBACK["Fallback: local in-process
Strands Agent"]
    end

    subgraph AWS["AWS us-west-2"]
        subgraph RUNTIME["Bedrock AgentCore Runtime (main.py, deployed via CDK/agentcore.json)"]
            ORCH["Orchestrator Agent (Strands)
Sonnet · system prompt routes work"]

            subgraph SPECIALISTS["Specialist sub-agents (agents-as-tools)"]
                QAS["qa_specialist"]
                MONS["monitoring_specialist"]
                GOVS["governance_specialist"]
                EVALS["evaluation_specialist"]
            end

            subgraph REALTOOLS["Real-data tools (named in PROJECT_BRIEF.md)"]
                QACHECK["qa_check
(deterministic rules engine)"]
                PACECHECK["pacing_check
(pacing-doc formula)"]
                ANOM["anomaly_detect
(rolling z-score + Isolation Forest)"]
                RECO["recommend_action (Sonnet)"]
                EXPL["explain_finding (Haiku)"]
                SUBMIT["submit_for_approval"]
                LOGDEC["log_decision"]
            end

            subgraph CHAT["Grounded copilot chat"]
                LOOKUP["chat_lookup (Haiku)
direct lookups"]
                REASON["chat_reasoning (Sonnet)
cross-finding reasoning"]
            end
        end

        subgraph MODELS["Amazon Bedrock"]
            SONNET["Claude Sonnet 5.5
reasoning, recommendations, chat"]
            HAIKU["Claude Haiku 4.5
cheap explain/lookup steps"]
        end

        MEM["AgentCore Memory
semantic facts /users/.../facts
episodic /episodes/.../..."]

        subgraph DDB["Amazon DynamoDB"]
            APPQ["campaignqa-approval-queue"]
            AUDIT["campaignqa-audit-log"]
        end
    end

    subgraph LOCAL["Local / container storage"]
        DUCK[("DuckDB campaign.duckdb
media_plan · qa findings · matches ·
pacing results · synthetic history ·
runs · mapping profiles")]
        PENDING[("pending_dynamo_writes
offline queue, flushed to DynamoDB
when it's reachable")]
    end

    MP --> DUCK
    SDF --> DUCK
    QAC --> DUCK
    PACE --> DUCK

    HUMAN --> TABS
    TABS --> CLIENTLIB
    TRY -->|success| RUNTIME
    TRY -.->|failure| FALLBACK
    FALLBACK -.-> ORCH

    ORCH --> QAS & MONS & GOVS & EVALS
    ORCH --> QACHECK & PACECHECK & ANOM & RECO & EXPL & SUBMIT & LOGDEC
    ORCH --> LOOKUP & REASON

    QAS & MONS & GOVS & EVALS --> SONNET
    QACHECK --> DUCK
    PACECHECK --> DUCK
    ANOM --> DUCK
    RECO --> SONNET
    EXPL --> HAIKU
    LOOKUP --> HAIKU
    REASON --> SONNET
    LOOKUP -.grounds on.-> DUCK
    REASON -.grounds on.-> DUCK

    SUBMIT --> DUCK
    SUBMIT --> PENDING
    LOGDEC --> PENDING
    PENDING -->|ensure_tables + flush| APPQ
    PENDING -->|ensure_tables + flush| AUDIT

    ORCH <--> MEM

    TABS -.->|direct read, same tables| DUCK
    TABS -.->|queue/audit view| APPQ
    TABS -.->|queue/audit view| AUDIT
```

## Key design points

- **Rules decide, LLMs explain.** `qa_check`, `pacing_check`, and `anomaly_detect` are deterministic (checklist rules, the pacing doc's own formula, z-score + Isolation Forest). Sonnet/Haiku are only called to recommend an action (`recommend_action`) or explain a finding in plain language (`explain_finding`, `chat_lookup`, `chat_reasoning`) — never to decide pass/fail or pacing status themselves.
- **Human approval is a hard gate.** `submit_for_approval` only ever queues proposals; `log_decision` requires a human instruction with a mandatory reason and marks an item "Approved - ready to apply" — nothing is ever pushed to the live DSP.
- **Two-tier storage.** DuckDB (file-backed, ships inside the runtime container) is the working store for all ingestion/QA/pacing/monitoring state. DynamoDB holds the two durable, cross-session records the brief requires — the approval queue and the audit log — written through an offline-safe local queue (`pending_dynamo_writes`) so a transient DynamoDB/network issue never drops a proposal or decision.
- **Deploy/local parity.** `agentcore_client.py` always tries the deployed AgentCore Runtime first and transparently falls back to an in-process Strands agent (same tools, same code) if the call fails — the dashboard shows which path actually served each response.
- **Session memory.** AgentCore Memory (semantic `/users/{actor}/facts` + episodic `/episodes/{actor}/{session}`) is wired into the orchestrator's `session_manager`, so it's optional (`main.py` runs with no memory manager if `MEMORY_AGENTMEMORY_ID` isn't set) and scoped per actor/session.
