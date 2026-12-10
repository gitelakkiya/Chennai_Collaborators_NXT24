# Campaign QA & Monitoring Copilot - NXT24 Challenge N11

## Goal
A combined campaign assistant that (1) checks pre-launch DSP configuration against the client media plan and the agreed QA checklist, and (2) monitors pacing and performance, then recommends evidence-based corrective actions under human approval. Move routine QA toward exception review.

## Inputs (data/provided/)
1. Client media plan (MP) - expected setup, budgets, flights
2. DSP export - actual configuration + delivery/performance
3. QA checklist - agreed setup & tracking rules
4. Pacing doc - agreed pacing formula, thresholds and rules

## Workflow 1 - Pre-launch QA
MP (expected) vs DSP export (actual), matched on a stable ID, checked against every QA checklist item.
Output per line item x rule: Pass / Fail / Can't check, expected, actual, evidence (file + row/column), severity, suggested fix.
Rules decide deterministically. LLM only explains.

## Workflow 2 - Pacing & performance monitoring
Apply the pacing doc's own formula/thresholds to DSP delivery vs MP budget and flight dates.
Detect: spend spikes, underdelivery, tracking failures, unusual CPA/CTR vs baseline.
Group repeats into one finding per line item (first/last seen, count).
Recommend actions (budget shift, bid change, pause, tracking fix) with evidence and expected impact.

## Agent design
- Orchestrator agent (Strands on Bedrock AgentCore) with tools:
  - qa_check (deterministic rules engine)
  - pacing_check (pacing doc formula)
  - anomaly_detect (rolling baseline z-score + Isolation Forest = ML component)
  - recommend_action (Sonnet)
  - explain_finding (Haiku)
  - submit_for_approval / log_decision
- Copilot chat grounded ONLY in findings, recommendations and audit log. If evidence is missing, say so.

## Governance (scored heavily)
- Nothing changes without human approval. Every recommendation goes to an approval queue (Approve / Reject + mandatory reason).
- Approval tiers (assumption until mentor confirms): standard changes = 1 approver; high-impact (budget change >20%, pause, flight change) = flagged "senior approval required".
- Audit log (DynamoDB): timestamp, actor, input file version, finding, evidence, recommendation, decision, reason.
- Label sources: "Agreed rule" (from provided docs) vs "Copilot-suggested check". Label observed vs projected values.
- Show "Can't check" honestly when data is missing.

## Must-haves (from brief)
- Cover both pre-launch QA and performance monitoring
- Stable IDs across plans, settings and performance
- Demonstrate known setup errors and labelled anomalies
- Show expected values, actual values and supporting evidence
- Keep proposed changes subject to agreed approval rules

## Deliverables
Pre-launch QA report, monitoring + action feed, audit log, working prototype, one-page recommendation (use, impact, limitations), source code, architecture diagram, scalability roadmap, pitch deck. All in repo before code freeze.

## Judging criteria to design for
- Live end-to-end demo with real output; human checkpoint working live
- Handling messy/unexpected inputs (missing columns, bad dates, unmatched IDs, duplicates) - warn, never crash
- Explain how the agent works and its advantage over manual QA
- Human oversight at the right stage; access controls, security, responsible AI, audit trails
- AI engineering: architecture, framework choice, cost efficiency, error handling, scalability
- +5 for building on AWS

## Technical constraints
- AWS region us-west-2 only (Amazon Quick is us-east-1). No Opus models. No Bedrock API keys.
- Models: Claude Haiku 4.5 for cheap/simple steps, Claude Sonnet for reasoning. Smallest model that works. Short prompts, set max_tokens, cache repeated calls.
- Storage: S3 (uploads), DynamoDB (audit log, approval queue). UI: Streamlit.
- Use only provided/synthetic data. No client data.
- Commit after every phase. Account is deleted after the event - repo is the only backup.
