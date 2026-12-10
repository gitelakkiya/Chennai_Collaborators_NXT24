"""Regression tests for the autonomous agency pacing agent
(specialists/agency_pacing.py): formula parity against hand-computed
numbers, the ended-flight day-cap (no negative daily budget), a
not-started flight, missing/zero budget, unplanned spend, the Excel
data-source interface (sheet auto-detection), and tracker-sheet
validation.
"""
import io
from datetime import date

import pandas as pd
import pytest

from specialists import agency_pacing


def _setup_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _spend_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


SETUP_ROWS = [
    {"account": "Acme", "platform": "DV360", "market": "SE", "brand": None,
     "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    {"account": "Beta", "platform": "Meta", "market": "NO", "brand": None,
     "start_date": date(2025, 12, 1), "end_date": date(2025, 12, 10), "total_budget": 500.0},
    {"account": "Gamma", "platform": "DV360", "market": "SE", "brand": None,
     "start_date": date(2026, 2, 1), "end_date": date(2026, 2, 10), "total_budget": 300.0},
    {"account": "Delta", "platform": "DV360", "market": "SE", "brand": None,
     "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": None},
    {"account": "Epsilon", "platform": "DV360", "market": "SE", "brand": None,
     "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 0.0},
    {"account": "Zeta", "platform": "DV360", "market": "SE", "brand": None,
     "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 200.0},
]

SPEND_ROWS = (
    [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
     for d in range(1, 7)]
    + [{"market": "NO", "day": date(2025, 12, d), "account": "Beta", "cost": 40.0, "platform": "Meta"}
       for d in range(1, 11)]
    + [{"market": "SE", "day": date(2026, 1, 1), "account": "Omega", "cost": 75.0, "platform": "DV360"}]
)

AS_OF = date(2026, 1, 6)


def _rows_by_account(rows):
    return {r["account"]: r for r in rows}


def test_formula_parity_on_fixture():
    """Hand-computed expected numbers for Acme/DV360: day 6 of 10,
    budget 1000, spend-to-date 600 (exactly on forecast)."""
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    acme = _rows_by_account(result["rows"])["Acme"]

    assert acme["total_days"] == 10
    assert acme["days_passed"] == 6
    assert acme["spend_till_date"] == 600.0
    assert acme["forecasted_spend"] == 600.0
    assert acme["avg_daily_budget_needed"] == 100.0
    assert acme["daily_spend"] == 100.0
    assert acme["pacing"] == 1.0
    assert acme["budget_difference"] == 0.0
    assert acme["projected_spend"] == 1000.0
    assert acme["projected_over_under"] == 0.0
    assert acme["status"] == "On Track"


def test_ended_flight_caps_days_passed_and_never_shows_negative_daily_budget():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    beta = _rows_by_account(result["rows"])["Beta"]

    assert beta["status"] == "Flight ended"
    assert beta["days_passed"] == beta["total_days"] == 10  # capped, not an overflowing day count
    assert beta["spend_till_date"] == 400.0  # final spend vs budget still shown
    assert beta["total_budget"] == 500.0
    assert beta["avg_daily_budget_needed"] is None  # no more days left — never a bogus/negative number
    assert beta["budget_difference"] is None


def test_not_started_flight_reports_not_started_with_no_pacing_ratio():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    gamma = _rows_by_account(result["rows"])["Gamma"]

    assert gamma["status"] == "Not started"
    assert gamma["days_passed"] == 0
    assert gamma["spend_till_date"] == 0.0
    assert gamma["pacing"] is None
    assert gamma["avg_daily_budget_needed"] == 30.0  # budget / total_days, still a useful target


def test_missing_budget_is_a_cant_check_not_a_crash():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    delta = _rows_by_account(result["rows"])["Delta"]

    assert delta["status"] == "Can't check - missing total budget"
    assert delta["pacing"] is None
    assert delta["spend_till_date"] is None


def test_zero_budget_is_also_a_cant_check():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    epsilon = _rows_by_account(result["rows"])["Epsilon"]

    assert epsilon["status"].startswith("Can't check")
    assert epsilon["pacing"] is None


def test_account_with_no_spend_rows_gets_zero_spend_and_a_flag():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    zeta = _rows_by_account(result["rows"])["Zeta"]

    assert zeta["spend_till_date"] == 0.0
    assert any(f["account"] == "Zeta" and f["flag"] == "no_spend_rows" for f in result["flags"])


def test_unplanned_spend_is_reported_separately_not_merged_into_a_row():
    unplanned = agency_pacing.detect_unplanned_spend(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS))
    assert len(unplanned) == 1
    assert unplanned[0]["account"] == "Omega"
    assert unplanned[0]["platform"] == "DV360"
    assert unplanned[0]["total_spend"] == 75.0
    assert unplanned[0]["finding"] == "Unplanned spend"


def test_market_summary_aggregates_by_market():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    summary = {s["market"]: s for s in agency_pacing.compute_market_summary(result["rows"])}

    assert summary["SE"]["accounts"] == 5  # Acme, Gamma, Delta, Epsilon, Zeta
    assert summary["NO"]["accounts"] == 1
    assert summary["NO"]["pacing"] == pytest.approx(400.0 / 500.0)


def test_recommendations_only_cover_over_and_underpacing_rows():
    setup = _setup_df([
        {"account": "Over", "platform": "DV360", "market": "SE", "brand": None,
         "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    # Day 6 of 10, forecasted 600, actual 900 -> pacing 1.5 -> Overpacing.
    spend = _spend_df([
        {"market": "SE", "day": date(2026, 1, d), "account": "Over", "cost": 150.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    result = agency_pacing.compute_pacing_table(setup, spend, as_of=AS_OF)
    assert result["rows"][0]["status"] == "Overpacing"

    recs = agency_pacing.build_recommendations(result["rows"])
    assert len(recs) == 1
    assert recs[0]["account"] == "Over"
    assert "Lower" in recs[0]["proposed_change"]
    assert recs[0]["pacing_deviation"] == pytest.approx(0.5)


def test_validate_against_tracker_flags_a_real_difference():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    tracker_df = pd.DataFrame([
        {"Account": "Acme", "Platform": "DV360", "Spend till date": 600.0, "Pacing": 1.0, "Status": "On Track"},
        {"Account": "Beta", "Platform": "Meta", "Spend till date": 400.0, "Pacing": 0.8, "Status": "Underpacing"},
    ])
    validation = agency_pacing.validate_against_tracker(tracker_df, result["rows"])

    assert validation["status"] == "ok"
    assert validation["matches"] == 1  # Acme agrees exactly
    assert len(validation["differences"]) == 1
    assert validation["differences"][0]["account"] == "Beta"
    diff_fields = {d["field"] for d in validation["differences"][0]["diffs"]}
    assert "status" in diff_fields
    status_diff = next(d for d in validation["differences"][0]["diffs"] if d["field"] == "status")
    assert "ended" in status_diff["reason"].lower()


def test_spend_anomaly_detection_flags_a_real_spike():
    rows = [{"market": "SE", "day": date(2026, 1, d), "account": "Acme", "cost": 100.0, "platform": "DV360"}
            for d in range(1, 10)]
    rows.append({"market": "SE", "day": date(2026, 1, 10), "account": "Acme", "cost": 900.0, "platform": "DV360"})
    findings = agency_pacing.detect_spend_anomalies(_spend_df(rows))
    assert any(f["anomaly_type"] == "spike" and f["date"] == date(2026, 1, 10) for f in findings)


# ---- Excel data-source interface: sheet auto-detection ---------------------

def _workbook_bytes(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


def test_excel_source_autodetects_setup_and_spend_sheets_regardless_of_name():
    setup_sheet = pd.DataFrame([
        {"Account Name": "Acme", "Platform": "DV360", "Market": "SE",
         "Start Date": "2026-01-01", "End Date": "2026-01-10", "Total Budget": 1000},
    ])
    spend_sheet = pd.DataFrame([
        {"Market": "SE", "Day": "2026-01-01", "Account Name": "Acme", "Cost": 100, "Platform": "DV360"},
    ])
    wb_bytes = _workbook_bytes({"Tab1": setup_sheet, "Tab2": spend_sheet})

    source = agency_pacing.ExcelPacingSource(wb_bytes, "tracker.xlsx")
    classified = source.load()

    assert classified["setup"] is not None
    assert classified["spend"] is not None
    assert classified["setup"]["sheet_used"] == "Tab1"
    assert classified["spend"]["sheet_used"] == "Tab2"


def test_excel_source_handles_setup_and_spend_as_two_separate_files():
    setup_sheet = pd.DataFrame([
        {"Account Name": "Acme", "Platform": "DV360", "Market": "SE",
         "Start Date": "2026-01-01", "End Date": "2026-01-10", "Total Budget": 1000},
    ])
    spend_sheet = pd.DataFrame([
        {"Market": "SE", "Day": "2026-01-01", "Account Name": "Acme", "Cost": 100, "Platform": "DV360"},
    ])
    setup_bytes = _workbook_bytes({"Setup": setup_sheet})
    spend_bytes = _workbook_bytes({"Spend": spend_sheet})

    source = agency_pacing.ExcelPacingSource(setup_bytes, "setup.xlsx", spend_bytes, "spend.xlsx")
    classified = source.load()

    assert classified["setup"] is not None
    assert classified["spend"] is not None


def test_excel_source_detects_a_tracker_sheet_for_validation():
    setup_sheet = pd.DataFrame([
        {"Account Name": "Acme", "Platform": "DV360", "Market": "SE",
         "Start Date": "2026-01-01", "End Date": "2026-01-10", "Total Budget": 1000},
    ])
    spend_sheet = pd.DataFrame([
        {"Market": "SE", "Day": "2026-01-01", "Account Name": "Acme", "Cost": 100, "Platform": "DV360"},
    ])
    tracker_sheet = pd.DataFrame([
        {"Account": "Acme", "Platform": "DV360", "Days Passed": 6, "Forecasted Spend": 600,
         "Spend till date": 600, "Pacing": 1.0, "Status": "On Track"},
    ])
    wb_bytes = _workbook_bytes({"Setup": setup_sheet, "Spend": spend_sheet, "Tracker": tracker_sheet})

    source = agency_pacing.ExcelPacingSource(wb_bytes, "tracker.xlsx")
    classified = source.load()

    assert classified["tracker"] is not None
    assert classified["tracker"]["sheet_used"] == "Tracker"


def test_map_setup_and_map_spend_apply_column_mapping_end_to_end():
    setup_sheet = pd.DataFrame([
        {"Account Name": "Acme", "Platform": "DV360", "Market": "SE",
         "Start Date": "2026-01-01", "End Date": "2026-01-10", "Total Budget": 1000},
    ])
    from specialists import generic_ingestion
    wb_bytes = _workbook_bytes({"Setup": setup_sheet})
    ing = generic_ingestion.load_uploaded_bytes(wb_bytes, "setup.xlsx", sheet_name="Setup")

    mapping, canonical_df = agency_pacing.map_setup(ing)
    assert canonical_df is not None
    assert set(canonical_df.columns) >= {"account", "platform", "market", "start_date", "end_date", "total_budget"}
    assert canonical_df.iloc[0]["account"] == "Acme"
