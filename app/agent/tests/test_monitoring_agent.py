"""Regression tests for the deterministic performance-monitoring agent
(specialists/monitoring_agent.py): daily metrics with missing optional data,
each anomaly detector against a known-answer fixture, consecutive-day
incident grouping, severity/money-at-risk, recommendations, and
precision/recall evaluation against a labelled replay.
"""
from datetime import date

import pandas as pd
import pytest

from specialists import agency_pacing, monitoring_agent as monitoring

AS_OF = date(2026, 1, 20)


def _campaign(account="Acme", platform="DV360", **kw):
    row = {"account": account, "platform": platform, "io_id": None, "market": "SE",
           "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 31), "total_budget": 3100.0}
    row.update(kw)
    return row


def _perf(rows):
    return pd.DataFrame(rows)


def test_compute_daily_metrics_handles_missing_optional_columns():
    df = agency_pacing.normalize_spend(_perf([
        {"market": "SE", "day": date(2026, 1, 1), "account": "Acme", "cost": 100.0, "platform": "DV360"},
    ]))
    metrics = monitoring.compute_daily_metrics(df)
    assert metrics.iloc[0]["ctr"] is None
    assert metrics.iloc[0]["cpc"] is None
    assert metrics.iloc[0]["cpa"] is None


def test_spend_spike_detected_and_grouped_into_one_incident():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    spikes = [i for i in incidents if i["anomaly_type"] == "spend_spike"]
    assert len(spikes) == 1
    assert spikes[0]["days_affected"] == 2
    assert spikes[0]["first_date"] == date(2026, 1, 8)
    assert spikes[0]["last_date"] == date(2026, 1, 9)
    assert spikes[0]["money_at_risk"] > 0


def test_spend_drop_detected_when_cost_falls_well_below_baseline():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows.append({"market": "SE", "day": date(2026, 1, 8), "account": "Acme", "cost": 10.0, "platform": "DV360"})
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    drops = [i for i in incidents if i["anomaly_type"] == "spend_drop"]
    assert len(drops) == 1
    assert drops[0]["peak_value"] == 10.0


def test_zero_spend_on_a_live_flight_is_flagged_as_a_drop():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows.append({"market": "SE", "day": date(2026, 1, 8), "account": "Acme", "cost": 0.0, "platform": "DV360"})
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    assert any(i["anomaly_type"] == "spend_drop" and i["peak_value"] == 0.0 for i in incidents)


def test_insufficient_baseline_history_produces_no_false_flags():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 3)]
    rows.append({"market": "SE", "day": date(2026, 1, 3), "account": "Acme", "cost": 900.0, "platform": "DV360"})
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    assert incidents == []


def test_tracking_failure_flagged_when_clicks_normal_but_conversions_drop_to_zero():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360",
              "impressions": 10000, "clicks": 100, "conversions": 10} for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360",
              "impressions": 10000, "clicks": 100, "conversions": 0} for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    failures = [i for i in incidents if i["anomaly_type"] == "tracking_failure"]
    assert len(failures) == 1
    assert failures[0]["days_affected"] == 2


def test_ctr_anomaly_flagged_on_a_large_ctr_drop_vs_baseline():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360",
              "impressions": 10000, "clicks": 200} for d in range(1, 8)]  # 2% CTR baseline
    rows.append({"market": "SE", "day": date(2026, 1, 8), "account": "Acme", "cost": 100.0, "platform": "DV360",
                  "impressions": 10000, "clicks": 50})  # 0.5% CTR — a 75% drop
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    assert any(i["anomaly_type"] == "ctr_anomaly" for i in incidents)


def test_cpa_anomaly_flagged_on_a_large_cpa_spike_vs_baseline():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360",
              "conversions": 10} for d in range(1, 8)]  # CPA 10 baseline
    rows.append({"market": "SE", "day": date(2026, 1, 8), "account": "Acme", "cost": 100.0, "platform": "DV360",
                  "conversions": 2})  # CPA 50 — 5x baseline
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    assert any(i["anomaly_type"] == "cpa_anomaly" for i in incidents)


def test_ctr_anomaly_falls_back_to_target_ctr_with_short_history():
    rows = [{"market": "SE", "day": date(2026, 1, 1), "account": "Acme", "cost": 100.0, "platform": "DV360",
              "impressions": 10000, "clicks": 50}]  # 0.5% CTR, way below a 3% target
    incidents = monitoring.detect_monitoring_anomalies(
        [_campaign(target_ctr=0.03)], _perf(rows), AS_OF)
    assert any(i["anomaly_type"] == "ctr_anomaly" for i in incidents)


def test_underdelivery_incident_built_from_pacing_rows_not_a_separate_detector():
    setup = pd.DataFrame([{
        "account": "SlowBurn", "platform": "DV360", "start_date": date(2026, 1, 1),
        "end_date": date(2026, 1, 10), "total_budget": 1000.0,
    }])
    spend = pd.DataFrame([
        {"market": "SE", "day": date(2026, 1, d), "account": "SlowBurn", "cost": 20.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    pacing = agency_pacing.compute_pacing_table(setup, spend, as_of=date(2026, 1, 6))
    incidents = monitoring.build_underdelivery_incidents(pacing["rows"])
    assert len(incidents) == 1
    assert incidents[0]["anomaly_type"] == "underdelivery"
    assert incidents[0]["money_at_risk"] > 0


def test_recommendations_include_cause_action_and_expected_impact():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    recs = monitoring.build_monitoring_recommendations(incidents)
    assert len(recs) == 1
    assert "baseline" in recs[0]["cause"].lower() or "likely cause" in recs[0]["cause"].lower()
    assert "Acme" in recs[0]["proposed_change"]
    assert "money at risk" in recs[0]["expected_impact"].lower()


def test_evaluate_against_labels_computes_precision_and_recall():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    labels = pd.DataFrame([
        {"account": "Acme", "date": "2026-01-08", "anomaly_type": "spend_spike"},
        {"account": "Acme", "date": "2026-01-09", "anomaly_type": "spend_spike"},
        {"account": "Beta", "date": "2026-01-15", "anomaly_type": "cpa_anomaly"},  # a miss — never detected
    ])
    result = monitoring.evaluate_against_labels(incidents, labels)
    assert result["status"] == "evaluated on labelled replay"
    assert result["by_type"]["spend_spike"]["precision"] == pytest.approx(1.0)
    assert result["by_type"]["spend_spike"]["recall"] == pytest.approx(1.0)
    assert len(result["missed"]) == 1
    assert result["missed"][0]["account"] == "beta"


def test_evaluate_against_labels_with_no_labels_is_explicit_not_fabricated():
    result = monitoring.evaluate_against_labels([], None)
    assert result["status"] == "no_labels"
    assert result["by_type"] == {}


# ---- Phase 4: recommendations -> Approval Queue -> audit log, idempotent --

def test_monitoring_agent_recommendations_submit_to_queue_tagged_source_monitoring(fake_dynamo):
    from specialists import real_governance
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    recs = monitoring.build_monitoring_recommendations(incidents)

    result = real_governance.submit_monitoring_agent_proposals("run-1", recs)
    assert result["newly_queued"] == 1
    queue = real_governance.list_queue(run_id="run-1")
    assert len(queue) == 1
    assert queue[0]["source"] == "Monitoring"
    assert queue[0]["risk_tier"] in ("Standard", "Senior approval required")


def test_resubmitting_monitoring_agent_recommendations_does_not_duplicate(fake_dynamo):
    from specialists import real_governance
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    recs = monitoring.build_monitoring_recommendations(incidents)

    real_governance.submit_monitoring_agent_proposals("run-1", recs)
    second = real_governance.submit_monitoring_agent_proposals("run-1", recs)
    assert second["newly_queued"] == 0
    assert second["already_queued"] == 1
    assert len(fake_dynamo.Table(real_governance.APPROVAL_TABLE).items) == 1


def test_cap_or_pause_recommendation_requires_senior_approval(fake_dynamo):
    from specialists import real_governance
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360",
              "conversions": 10} for d in range(1, 8)]
    rows.append({"market": "SE", "day": date(2026, 1, 8), "account": "Acme", "cost": 100.0, "platform": "DV360",
                  "conversions": 2})
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    recs = monitoring.build_monitoring_recommendations(incidents)
    assert any("cap" in r["proposed_change"].lower() or "pause" in r["proposed_change"].lower() for r in recs)

    real_governance.submit_monitoring_agent_proposals("run-2", recs)
    queue = real_governance.list_queue(run_id="run-2")
    assert queue[0]["risk_tier"] == "Senior approval required"


def test_monitoring_recommendation_to_queue_to_decision_to_audit_log(fake_dynamo):
    """Full N11 governance loop for a monitoring-agent recommendation:
    detect -> recommend -> queue (Source: Monitoring) -> human decision
    (mandatory reason) -> a new audit-log entry, never auto-applied."""
    from specialists import real_governance
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)
    recs = monitoring.build_monitoring_recommendations(incidents)

    real_governance.submit_monitoring_agent_proposals("run-audit", recs)
    queue_item = real_governance.list_queue(run_id="run-audit")[0]
    assert queue_item["status"] == real_governance.STATUS_PENDING

    before_audit = len(real_governance.list_audit_log(run_id="run-audit"))
    decision = real_governance.decide(queue_item["queue_id"], approve=True, reason="Confirmed, raising cap.")
    assert decision["status"] == "ok"

    after = real_governance.list_queue(run_id="run-audit")[0]
    assert after["status"] == real_governance.STATUS_APPROVED  # marked ready, never auto-applied

    audit = real_governance.list_audit_log(run_id="run-audit")
    assert len(audit) == before_audit + 1
    decision_entry = next(a for a in audit if a["decision"] == real_governance.STATUS_APPROVED)
    assert decision_entry["finding_id"] == queue_item["queue_id"]
    assert decision_entry["reason"] == "Confirmed, raising cap."


# ---- Money-at-risk breakdown: dedup across Pacing/Monitoring, QA deltas ---

def test_overspend_risk_incident_labeled_distinctly_from_daily_spend_spike():
    """Regression for a mislabeling bug: a pacing-derived overspend-risk row
    must not be labeled "spend_spike" (the real daily-level detector's
    type) — the two need distinct labels so a combined breakdown can tell
    them apart."""
    setup = pd.DataFrame([{
        "account": "FastBurn", "platform": "DV360", "start_date": date(2026, 1, 1),
        "end_date": date(2026, 1, 10), "total_budget": 1000.0,
    }])
    spend = pd.DataFrame([
        {"market": "SE", "day": date(2026, 1, d), "account": "FastBurn", "cost": 400.0, "platform": "DV360"}
        for d in range(1, 4)
    ])
    pacing = agency_pacing.compute_pacing_table(setup, spend, as_of=date(2026, 1, 3))
    incidents = monitoring.build_underdelivery_incidents(pacing["rows"])
    assert len(incidents) == 1
    assert incidents[0]["anomaly_type"] == "overspend_risk"


def test_money_at_risk_breakdown_dedups_pacing_and_monitoring_for_same_io():
    """A row that's both Over/Underpacing (a "Pacing" recommendation) and
    therefore also surfaced via build_underdelivery_incidents (a
    "Monitoring" incident) is the same dollar risk told twice — the
    breakdown must list both for transparency but count the money only
    once."""
    setup = pd.DataFrame([{
        "account": "SlowBurn", "platform": "DV360", "start_date": date(2026, 1, 1),
        "end_date": date(2026, 1, 10), "total_budget": 1000.0,
    }])
    spend = pd.DataFrame([
        {"market": "SE", "day": date(2026, 1, d), "account": "SlowBurn", "cost": 20.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    pacing = agency_pacing.compute_pacing_table(setup, spend, as_of=date(2026, 1, 6))
    incidents = monitoring.build_underdelivery_incidents(pacing["rows"])

    entries = monitoring.build_money_at_risk_breakdown([], pacing["rows"], incidents)
    sources = {e["source"] for e in entries}
    assert sources == {"Pacing", "Monitoring"}

    pacing_entry = next(e for e in entries if e["source"] == "Pacing")
    monitoring_entry = next(e for e in entries if e["source"] == "Monitoring")
    assert pacing_entry["counted"] is True
    assert monitoring_entry["counted"] is False
    assert pacing_entry["amount"] == monitoring_entry["amount"]

    # The duplicate is listed but not summed — the same risk counted once.
    assert monitoring.money_at_risk_total(entries) == pacing_entry["amount"]


def test_money_at_risk_breakdown_counts_non_overlapping_monitoring_incident():
    """A genuine daily spend-spike incident (not derived from an
    Over/Underpacing pacing row) has no Pacing counterpart to dedup
    against, so it must be counted."""
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 8)]
    rows += [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 400.0, "platform": "DV360"}
             for d in (8, 9)]
    incidents = monitoring.detect_monitoring_anomalies([_campaign()], _perf(rows), AS_OF)

    entries = monitoring.build_money_at_risk_breakdown([], [], incidents)
    assert all(e["counted"] for e in entries)
    assert monitoring.money_at_risk_total(entries) == sum(e["amount"] for e in entries)


def test_money_at_risk_breakdown_qa_uses_delta_not_full_budget():
    """A QA budget-mismatch fail (expected/actual are the full planned vs
    actual budget figures) must contribute only the difference between
    them, never either full number — avoiding a "full spend counted
    instead of the over/under amount" bug."""
    qa_fails = [{"rule_id": 10, "io_id": "IO-1", "expected": "5000", "actual": "4500"}]
    entries = monitoring.build_money_at_risk_breakdown(qa_fails, [], [])
    assert len(entries) == 1
    assert entries[0]["source"] == "QA"
    assert entries[0]["amount"] == 500.0  # the delta, not 5000 or 4500
    assert entries[0]["counted"] is True


def test_money_at_risk_breakdown_skips_qa_fails_without_parseable_currency():
    """A QA fail whose expected/actual are non-money text (e.g. a status
    or setting name) must not be guessed at as a dollar amount."""
    qa_fails = [{"rule_id": 9, "io_id": "IO-2", "expected": "Active", "actual": "Paused"}]
    entries = monitoring.build_money_at_risk_breakdown(qa_fails, [], [])
    assert entries == []
