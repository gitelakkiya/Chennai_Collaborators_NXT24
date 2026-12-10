# Progress — Campaign QA & Monitoring Copilot (NXT24 Challenge N11)

Status as of commit `c2880c8` (Phase 2 complete). See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) for the full brief.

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

## What's committed

| Commit | What |
|---|---|
| `055a6c4` | PROJECT_BRIEF.md + initial scaffold (pre-existing synthetic-demo agent/dashboard) |
| `5a3063b` | Phase 1: ingestion, MP↔DSP matcher, 48-rule QA engine |
| `527df8f` | Phase 1 UI rework: exception-review report |
| `aba3ff2` | Phase 1 polish: readable blanks, string IDs, grouped fail cards |
| `c2880c8` | Phase 2: pacing engine + synthetic anomaly detection + action feed |

The 4 real provided files are committed under `agentcore/data/provided/` — per the brief, this repo is the only backup once the AWS account is deleted.

## Key decisions

- **MP↔DSP matching heuristic**: budget closeness (55%) + name-keyword overlap (30%) + flight-date match (15%), threshold 0.55 to accept a match. Chosen because the media plan has zero ID columns — budget is the single most discriminating real-world signal available (unique per line in the test data), keywords/dates are corroborating, not primary. **Not yet confirmed with the mentor** — if the real media plan format changes to include an ID, this whole heuristic becomes unnecessary and should be replaced with a direct ID join.
- **Rule labels**: every QA/pacing finding carries a `source` of either "Agreed rule" (from the actual checklist/pacing doc files) or would be "Copilot-suggested check" (not currently used in Phase 1/2 — all 48 checklist rules and the pacing formula come straight from the provided files, so nothing invented needed that label yet). This distinction matters more once Phase 3 adds anything Copilot infers beyond the literal files.
- **Pacing from the pacing doc, recomputed live, not read from cache**: the Excel file's cached formula values depend on whatever date Excel last calculated them at (confirmed: cached "Expected Pacing" matched a `TODAY()` of 2026-12-09, one day stale vs. this environment's actual "today" of 2026-12-10). We re-derive expected/actual/ratio from budget, flight dates, and spend-to-date every run instead of trusting the stored formula output.
- **Synthetic daily history, clearly labeled**: no provided file has delivery history, only point-in-time snapshots, so Phase 2's anomaly detection runs on generated data. It is labeled SYNTHETIC in function names, docstrings, DB column (`is_synthetic`), and every dashboard surface (tab caption, chart titles, action-feed captions) — never presented as if it were real.
- **"Can't check" is a first-class result, never silently dropped.** Both the QA engine and pacing engine report it explicitly with the specific reason (missing field, no Campaign-level sheet, no matched DSP record), per the brief's governance requirement to show missing data honestly.

## Open issues / not yet confirmed

- **Mentor hasn't confirmed** the MP↔DSP matching heuristic or the "no real daily history exists, so anomalies are synthetic" approach — both were flagged for parallel confirmation when Phase 1 was proposed; no update received yet as of this commit.
- Approval tiers (standard vs. senior-approval-required for budget change >20%/pause/flight change) are still just an assumption from the brief, not wired into any code yet.
- DynamoDB audit log (the brief's actual target for governance/audit) doesn't exist yet — everything is in local DuckDB so far, which is fine for the local dev/demo path but not the deployed architecture.
- No evaluation of the real QA/pacing findings against a ground truth exists yet (Phase 2's anomaly detection *does* have one, via the synthetic answer key — Phase 1's QA findings don't, since there's no "expected failures" ground truth file provided).
- Daily Monitoring / Governance Queue / Evaluation tabs in the dashboard still only serve the old synthetic-generic demo path (`synthetic_data.py`, generic `media_plan`/`daily_performance` tables) — not yet unified with the real-data path.
- `uv` is not on `$PATH` by default in this environment; every run so far has required `export PATH="$HOME/.local/bin:$PATH"` first.

## Next phases

1. **Phase 3 — Governance**: approval queue (Approve/Reject + mandatory reason) for both QA fixes and monitoring recommended actions, approval tiers (standard vs. senior), DynamoDB-backed audit log (timestamp, actor, input file version, finding, evidence, recommendation, decision, reason) replacing/augmenting the local DuckDB tables.
2. **Copilot chat grounded in findings**: wire the orchestrator's chat tool to answer only from persisted findings/pacing/monitoring/audit data, explicitly saying so when evidence is missing — not yet done for the real-data path (today's chat tool only sees the synthetic-demo tables via `dashboard_snapshot`).
3. **Unify the two dashboard paths**: fold Daily Monitoring/Governance/Evaluation into the real-data tables once governance exists, instead of maintaining parallel synthetic and real flows.
4. **Deliverables for code freeze**: one-page recommendation, architecture diagram, scalability roadmap, pitch deck — none started yet.
