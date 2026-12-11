"""Regression tests for the real provided files (Phase 1): matches, QA
pass/fail/can't-check counts, pacing status, and anomaly detection accuracy
must stay stable — any change in these numbers means either the source files
changed or a real regression was introduced.
"""
from datetime import date

from specialists import pacing_engine, provided_data, synthetic_monitoring


def test_media_plan_and_matches():
    r = provided_data.run_provided_pre_launch_qa()
    assert r["media_plan_lines"] == 40
    assert r["media_plan_lines_purchased"] == 3
    assert r["dsp_insertion_orders"] == 2

    matched = {m["mp_row_id"]: m["io_id"] for m in r["matches"] if m["io_id"]}
    assert matched == {"MP-row35": "1032592603", "MP-row38": "1032592606"}


def test_qa_findings_counts_and_known_fails():
    """Both matched line items are TrueView (Type='TrueView' in the real
    SDF export) — rules 22/27/38 (inventory source / brand safety / bid
    strategy) must be evaluated against the TrueView-specific columns
    (TrueView Inventory Source Targeting / TrueView Category Exclusions
    Targeting + Inventory Mode / TrueView Bid Strategy Type), which are
    genuinely filled in for both lines, not the generic LineItem columns
    (which are blank for a TrueView line item by design, not a real gap).
    Only rule 48 (MP-row35's 'Bumper' format vs. its ad group's
    'Responsive' Video Ad Format) is a real mismatch."""
    r = provided_data.run_provided_pre_launch_qa()
    assert r["findings_by_status"] == {"cant_check": 93, "pass": 50, "fail": 1}

    fails = {(f["rule_id"], f["mp_row_id"]) for f in r["findings"] if f["status"] == "fail"}
    assert fails == {(48, "MP-row35")}


def test_unmatched_line_reported_not_dropped():
    r = provided_data.run_provided_pre_launch_qa()
    unmatched = [m for m in r["matches"] if m["planned_budget"] > 0 and not m["io_id"]]
    assert len(unmatched) == 1
    assert unmatched[0]["mp_row_id"] == "MP-row64"
    assert unmatched[0]["confidence"] < provided_data.MATCH_CONFIDENCE_THRESHOLD


def test_pacing_status_for_matched_lines():
    """Pinned to a fixed as_of date within the real IOs' flight window
    (spend-to-date in the provided pacing doc is static, so pacing status
    otherwise drifts as real-world "today" advances past the flight)."""
    mp_df = provided_data.load_media_plan()
    dsp = provided_data.load_dsp_export()
    matches = provided_data.match_media_plan_to_dsp(mp_df, dsp["io"]).to_dict("records")
    pacing = {
        p["mp_row_id"]: p["status"]
        for p in pacing_engine.compute_pacing(matches, dsp["io"], as_of=date(2026, 12, 5))
    }
    assert pacing["MP-row35"] == "On pace"
    assert pacing["MP-row38"] == "On pace"
    assert pacing["MP-row64"] == "Can't check"


def test_synthetic_anomaly_detection_catches_all_planted():
    mp_df = provided_data.load_media_plan()
    dsp = provided_data.load_dsp_export()
    matches = provided_data.match_media_plan_to_dsp(mp_df, dsp["io"]).to_dict("records")
    daily_df, answer_key_df = synthetic_monitoring.generate_synthetic_daily_history(matches, dsp["io"], mp_df)
    findings = synthetic_monitoring.detect_anomalies(daily_df)
    evaluation = synthetic_monitoring.evaluate_detection(findings, answer_key_df)

    assert evaluation["planted"] == 5
    assert evaluation["caught"] == 5
    assert evaluation["missed"] == 0


def test_ingest_persists_to_duckdb():
    result = provided_data.ingest_provided_files()
    assert result["findings_saved"] == 144  # 7 fail + 34 pass + 103 cant_check

    from db import get_conn
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM provided_qa_findings WHERE run_id = 'provided-files'").fetchone()[0]
    conn.close()
    assert n == 144
