# Progress — Campaign QA & Monitoring Copilot (NXT24 Challenge N11)

Status as of commit `178ccd0` (Phase 3 + AgentCore deploy complete). See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) for the full brief.

## What's built and working

### Phase 1 — Pre-launch QA (`app/agent/specialists/provided_data.py`)
- Ingests all 4 real files from `agentcore/data/provided/`: media brief (messy, header/footer rows, no ID column), DV360 SDF export (InsertionOrders/LineItems/AdGroups/AdGroupAds), the real 48-item QA checklist, and the pacing doc.
- **MP ↔ DSP matcher**: the media plan has no stable ID of its own, so each purchased line is scored against every DSP insertion order on budget closeness (55%), name-keyword overlap (30%), and flight-date match (15%). Every match reports a confidence score and a human-readable method string naming the exact signals, so a person can verify it before trusting any finding built on it. $0-budget MP lines (unpurchased options) are excluded from matching, not scored as failures.
- Verified against real data: 40 MP lines → 3 purchased → 2 matched (85%/76% confidence) + 1 correctly unmatched (51%, below the 55% threshold — no DSP record exists for it).
- **48-rule QA engine**: every real checklist rule is either evaluated deterministically against MP/SDF fields or returned as `cant_check` with the specific data gap (e.g. "SDF export has no Campaign-level sheet"). Found genuine setup issues in the test data: missing brand safety/bid strategy/inventory-source settings, and a Bumper insertion order whose ad group is actually configured as "Responsive" format.
- Dashboard "Real Data QA" tab reads as an exception review: fails lead (grouped one card per rule, all affected lines inside), data gaps collapse to one row per rule (not per line) framed as "what would unlock this check", passes collapse to a count + expandable list, four summary tiles (Fails/Passes/Data gaps/Unmatched MP lines).
- IDs (Io Id, Line Item Id, Ad Group Id, Ad Id, Campaign Id) are cast to strings at ingestion, not display time — no `.0` artifacts anywhere. Blanks render as "Not set (blank in SDF/media plan)", never the literal `nan`.

### Phase 2 — Pacing & monitoring
- **Pacing** (`pacing_engine.py`): recomputes the pacing doc's own formula live — `Flight Duration = End − Start + 1`, `Expected Pacing = MIN(1, (Today − Start) / Duration)`, `Actual Pacing = Spend / Budget`, `Pacing Ratio = Actual / Expected` — against real DSP budget/flight dates and real spend-to-date pulled from the pacing doc's Sweden sheet, for every Phase-1-matched line. Thresholds (>0.90 On pace, 0.85–0.90 Caution, <0.85 Underdelivering) are read from the pacing doc's own conditional formatting, not invented. Both real matched lines currently come back "On pace" (~0.94 ratio). Shown on screen labeled "Agreed rule: pacing doc" with the formula/thresholds visible, not just applied silently.
- **Anomaly detection** (`synthetic_monitoring.py`): no provided file has day-by-day history (only snapshots), so this generates 30 days of SYNTHETIC daily spend/impressions/clicks/conversions/CTR/CPA per matched line, consistent with its real budget and flight, with one planted example of each requested anomaly type (spend spike, underdelivery, tracking failure, unusual CPA, unusual CTR) and a saved answer key. Detection combines a rolling-baseline z-score (7-day window, excludes the current day from its own baseline) with an Isolation Forest pass (the ML component) and groups repeats into one finding per line item (first seen, last seen, count) rather than one finding per flagged day. **Verified 5/5 planted anomalies caught** against the answer key, with a small number of extra flags from natural noise/Isolation Forest sensitivity (expected, not a bug).
- Each grouped finding gets a Sonnet-generated likely cause + recommended action (verified against live Bedrock), falling back to a deterministic template if the model call fails, so the action feed never goes blank.
- Dashboard "Real Data Monitoring" tab: pacing table with status colors, per-line-item charts (actual metric + rolling baseline band ±2.5σ + anomalies marked with star/label), and action-feed cards showing expected (clean-baseline, non-anomalous days) vs actual (averaged over the flagged days), evidence, likely cause, recommended action. No approvals wired yet — explicitly deferred.

### Phase 3 — Governance + AgentCore deployment
- **Unified approval queue** (`real_governance.py`, DynamoDB `campaignqa-approval-queue`): every QA fail and every grouped monitoring finding becomes one proposal (source, line item, finding, evidence, proposed change, expected impact, risk tier). Idempotent by a deterministic `queue_id` (e.g. `qa::10::MP-row35`, `mon::spend_spike::1032592603`) so re-running QA/monitoring never overwrites a human's prior decision.
- **Risk tiering**: "Senior approval required" for budget changes >20% (computed from the actual clean-baseline deviation for spend-affecting anomalies, not guessed), pause/disable actions, or flight-date-changing QA rules; everything else is "Standard" (1 approver).
- **Approve/Reject**: mandatory reason, never applies anything — approved items are only ever marked "Approved - ready to apply". Every proposal and decision writes to a DynamoDB audit log (`campaignqa-audit-log`): timestamp, actor, source file, finding, evidence, proposed action, decision, reason.
- Dashboard: new "Approval Queue" tab (pending cards with Approve/Reject + reason, decided-items table) and "Audit Log" tab (filterable by decision, CSV export).
- **Orchestrator tools**: added the brief's named tool set directly on the orchestrator — `qa_check`, `pacing_check`, `anomaly_detect`, `recommend_action`, `explain_finding` (Haiku — cheap, plain-language only), `submit_for_approval`, `log_decision` — plus `run_full_review` that runs QA → pacing → anomaly detection → submit in one call.
- **Deployed to Bedrock AgentCore Runtime** (`direct_code_deploy`, no Docker): `app/agent` → `campaignqa_orchestrator`, ARN in `app/agent/.bedrock_agentcore.yaml`. Two deploy-only bugs found and fixed (neither showed up in local dev): DuckDB couldn't write to the read-only `/var/task` (fixed via `CAMPAIGN_DB_PATH` env var pointing at `/tmp`), and the real client files live in a sibling `agentcore/` folder that isn't packaged by AgentCore (fixed by bundling a copy at `app/agent/data/provided/` with a resolver that prefers it when present). Also had to grant the execution role DynamoDB access (it only had Bedrock/S3 by default) and raise boto3's read timeout past 60s for the multi-step `run_full_review` call.
- **Local-fallback routing** (`agentcore_client.py`): the dashboard's Copilot Chat and "Run full review" button try the deployed AgentCore runtime first and fall back to constructing the same Strands agent locally on any failure (not deployed, cold-start timeout, network issue) — each reply is tagged "via AgentCore runtime" or "via local fallback" so it's never ambiguous which one actually ran.
- **Verified end to end against the live deployed runtime** (not just locally): `agentcore invoke` with "Run a full review..." produced the same 7 QA fails / 3 pacing lines / 9 monitoring findings (5/5 planted anomalies caught) as the local path, and filled the approval queue to 16 items via `submit_for_approval`.

## What's committed

| Commit | What |
|---|---|
| `055a6c4` | PROJECT_BRIEF.md + initial scaffold (pre-existing synthetic-demo agent/dashboard) |
| `5a3063b` | Phase 1: ingestion, MP↔DSP matcher, 48-rule QA engine |
| `527df8f` | Phase 1 UI rework: exception-review report |
| `aba3ff2` | Phase 1 polish: readable blanks, string IDs, grouped fail cards |
| `c2880c8` | Phase 2: pacing engine + synthetic anomaly detection + action feed |
| `1e6e4c6` | Add PROGRESS.md |
| `8c29cee` | Phase 3: unified approval queue, DynamoDB audit log, governance tools |
| `178ccd0` | Deploy orchestrator to Bedrock AgentCore, local-agent fallback in the UI |

The 4 real provided files are committed under `agentcore/data/provided/` (local dev) and duplicated under `app/agent/data/provided/` (bundled for AgentCore deployment, since only `app/agent` gets packaged) — per the brief, this repo is the only backup once the AWS account is deleted.

## Key decisions

- **MP↔DSP matching heuristic**: budget closeness (55%) + name-keyword overlap (30%) + flight-date match (15%), threshold 0.55 to accept a match. Chosen because the media plan has zero ID columns — budget is the single most discriminating real-world signal available (unique per line in the test data), keywords/dates are corroborating, not primary. **Not yet confirmed with the mentor** — if the real media plan format changes to include an ID, this whole heuristic becomes unnecessary and should be replaced with a direct ID join.
- **Rule labels**: every QA/pacing finding carries a `source` of either "Agreed rule" (from the actual checklist/pacing doc files) or would be "Copilot-suggested check" (not currently used in Phase 1/2 — all 48 checklist rules and the pacing formula come straight from the provided files, so nothing invented needed that label yet). This distinction matters more once Phase 3 adds anything Copilot infers beyond the literal files.
- **Pacing from the pacing doc, recomputed live, not read from cache**: the Excel file's cached formula values depend on whatever date Excel last calculated them at (confirmed: cached "Expected Pacing" matched a `TODAY()` of 2026-12-09, one day stale vs. this environment's actual "today" of 2026-12-10). We re-derive expected/actual/ratio from budget, flight dates, and spend-to-date every run instead of trusting the stored formula output.
- **Synthetic daily history, clearly labeled**: no provided file has delivery history, only point-in-time snapshots, so Phase 2's anomaly detection runs on generated data. It is labeled SYNTHETIC in function names, docstrings, DB column (`is_synthetic`), and every dashboard surface (tab caption, chart titles, action-feed captions) — never presented as if it were real.
- **"Can't check" is a first-class result, never silently dropped.** Both the QA engine and pacing engine report it explicitly with the specific reason (missing field, no Campaign-level sheet, no matched DSP record), per the brief's governance requirement to show missing data honestly.
- **Risk tiers from the brief's own assumption, made concrete with real numbers where possible**: rather than guess "is this high-impact," spend-affecting monitoring findings compute the actual % deviation from the line's own clean baseline and compare to the 20% threshold; QA fixes that touch budget/flight-date rules or any proposed action mentioning "pause" are flagged senior conservatively even without a computed number.
- **AgentCore-first with a visible local fallback, not a silent one**: the brief didn't require this, but since a live deploy can always have a cold start or transient failure, the dashboard always shows which path served each response rather than hiding the distinction. The fallback reconstructs the *same* Strands agent with the *same* tools locally — it isn't a degraded stand-in.
- **Deploy-time bugs were found by actually deploying, not by code review**: local dev never exercises the read-only `/var/task` filesystem or the fact that only `app/agent` gets packaged, so both issues (DB path, missing data files) were invisible until the first real `agentcore deploy`. Lesson for future phases: don't trust "works locally" as evidence it'll work deployed.

## Open issues / not yet confirmed

- **Mentor hasn't confirmed** the MP↔DSP matching heuristic or the "no real daily history exists, so anomalies are synthetic" approach — both were flagged for parallel confirmation when Phase 1 was proposed; no update received yet as of this commit.
- No evaluation of the real QA/pacing findings against a ground truth exists yet (Phase 2's anomaly detection *does* have one, via the synthetic answer key — Phase 1's QA findings don't, since there's no "expected failures" ground truth file provided).
- Daily Monitoring / Governance Queue / Evaluation tabs in the dashboard still only serve the old synthetic-generic demo path (`synthetic_data.py`, generic `media_plan`/`daily_performance` tables) — not yet unified with the real-data path.
- The deployed AgentCore runtime's DuckDB lives in `/tmp`, so it resets on cold start — each fresh session needs `run_full_review` (or `qa_check`) called again before pacing/monitoring/governance tools have anything to act on. Fine for a demo, worth a persistent store (S3 or RDS-free alternative) before any real production use.
- Memory (semantic/episodic) was disabled for this deploy (`-dm` flag) to keep the deploy loop fast within the timebox — not wired up at all yet.
- `uv` and `agentcore` are not on `$PATH` by default in this environment; every run so far has required `export PATH="$HOME/.local/bin:$PATH"` first. The `agentcore` CLI used is the pip-installable `bedrock-agentcore-starter-toolkit` (via `uvx --from bedrock-agentcore-starter-toolkit agentcore ...`) — the newer npm `@aws/agentcore` CLI is installed globally but crashes on this environment's Node 18 (needs Node 20+ for a regex feature it uses).

## Next phases

1. **Copilot chat grounded in findings**: the chat tool now routes through AgentCore/local-fallback, but still answers from whatever's in the (possibly fresh/empty) DuckDB at call time rather than being told explicitly to say "no evidence yet" — tighten that grounding.
2. **Unify the two dashboard paths**: fold Daily Monitoring/Governance/Evaluation into the real-data tables now that real governance exists, instead of maintaining parallel synthetic and real flows.
3. **Persistent storage for the deployed runtime**: `/tmp` DuckDB resets per cold start; move findings/pacing/monitoring state to something that survives (S3-backed, or keep it DynamoDB like the queue/audit log already are).
4. **Deliverables for code freeze**: one-page recommendation, architecture diagram, scalability roadmap, pitch deck — none started yet.
