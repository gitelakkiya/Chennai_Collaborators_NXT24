"""Regression tests for the autonomous agency pacing agent
(specialists/agency_pacing.py): formula parity against hand-computed
numbers, the ended-flight day-cap (no negative daily budget), a
not-started flight, missing/zero budget, unplanned spend, the Excel
data-source interface (sheet auto-detection), and tracker-sheet
validation.
"""
import io
import os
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
    """Gamma has no spend rows and hasn't started — Days/Forecasted/planned
    daily budget are always computable from required fields alone, but the
    spend-dependent bundle (Spend till date, Avg Spend needed, Pacing, ...)
    stays '-' (None), not a fabricated 0, since no spend data exists."""
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    gamma = _rows_by_account(result["rows"])["Gamma"]

    assert gamma["status"] == "Not started"
    assert gamma["flight_status"] == "Not started"
    assert gamma["days_passed"] == 0
    assert gamma["planned_daily_budget"] == 30.0  # budget / total_days — always available
    assert gamma["spend_available"] is False
    assert gamma["spend_till_date"] is None
    assert gamma["pacing"] is None
    assert gamma["avg_daily_budget_needed"] is None


def test_missing_budget_is_skipped_not_a_crash():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    assert "Delta" not in _rows_by_account(result["rows"])
    skipped = {s["account"]: s for s in result["skipped"]}
    assert skipped["Delta"]["status"] == "Skipped - missing total budget"


def test_zero_budget_is_also_skipped():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    assert "Epsilon" not in _rows_by_account(result["rows"])
    skipped = {s["account"]: s for s in result["skipped"]}
    assert skipped["Epsilon"]["status"].startswith("Skipped - missing total budget")


def test_account_with_no_spend_rows_shows_dash_not_zero_and_flags():
    """No spend rows for Zeta means NO spend data, not zero spend — the
    dashboard renders this as '-', so the computed value must be None."""
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    zeta = _rows_by_account(result["rows"])["Zeta"]

    assert zeta["spend_available"] is False
    assert zeta["spend_till_date"] is None
    assert zeta["status"] == "Live"  # flight-status fallback when spend is unavailable
    assert any(f["account"] == "Zeta" and f["flag"] == "no_spend_data" for f in result["flags"])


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

    assert summary["SE"]["accounts"] == 3  # Acme, Gamma, Zeta (Delta/Epsilon skipped — missing/zero budget)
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


# ---- Partial data: required-vs-optional fields, platform-optional matching,
# a missing spend sheet entirely, manual entry, and merge/validation --------

def test_setup_file_with_only_the_four_required_columns_still_computes():
    """No Platform/Market/Brand columns at all — only Campaign/Start/End/
    Budget — must still build a full row (no crash, no spurious skip)."""
    setup = _setup_df([
        {"account": "Solo", "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    result = agency_pacing.compute_pacing_table(setup, None, as_of=AS_OF)
    assert result["skipped"] == []
    row = result["rows"][0]
    assert row["account"] == "Solo"
    assert row["platform"] is None
    assert row["total_days"] == 10
    assert row["days_passed"] == 6
    assert row["planned_daily_budget"] == 100.0
    assert row["forecasted_spend"] == 600.0
    assert row["spend_available"] is False
    assert row["spend_till_date"] is None


def test_spend_file_missing_platform_column_still_matches_on_account_name():
    setup = _setup_df([
        {"account": "Solo", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    spend_no_platform = _spend_df([
        {"market": "SE", "day": date(2026, 1, d), "account": "Solo", "cost": 100.0}
        for d in range(1, 7)
    ])  # no "platform" column in the source data at all
    import pandas as pd
    spend_no_platform["platform"] = None  # apply_mapping would add this all-null column too

    result = agency_pacing.compute_pacing_table(setup, spend_no_platform, as_of=AS_OF)
    row = result["rows"][0]
    assert row["spend_available"] is True
    assert row["spend_till_date"] == 600.0


def test_spend_sheet_absent_entirely_computes_dates_only():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), None, as_of=AS_OF)
    assert len(result["rows"]) == 4  # Acme, Beta, Gamma, Zeta (Delta/Epsilon skipped — missing/zero budget)
    for row in result["rows"]:
        assert row["spend_available"] is False
        assert row["spend_till_date"] is None
        assert row["total_days"] is not None
        assert row["forecasted_spend"] is not None
    assert agency_pacing.detect_unplanned_spend(_setup_df(SETUP_ROWS), None) == []


def test_manual_only_run_with_no_file_uploaded():
    manual_raw = [
        {"Campaign": "HandEntered", "Start Date": "2026-01-01", "End Date": "2026-01-10",
         "Total Budget": 1000, "Platform": "Meta", "Spend till date": 600, "Daily Spend": 100},
    ]
    valid, errors = agency_pacing.validate_manual_rows(manual_raw)
    assert errors == []
    assert len(valid) == 1

    result = agency_pacing.compute_pacing_table(None, None, as_of=AS_OF, manual_rows=valid)
    assert len(result["rows"]) == 1
    row = result["rows"][0]
    assert row["account"] == "HandEntered"
    assert row["source"] == "Manual"
    assert row["spend_available"] is True
    assert row["spend_till_date"] == 600.0
    assert row["daily_spend"] == 100.0
    assert row["pacing"] == 1.0
    assert row["status"] == "On Track"


def test_manual_and_uploaded_rows_merge_manual_wins_on_duplicate():
    setup = _setup_df([
        {"account": "Acme", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 10), "total_budget": 1000.0},
        {"account": "OnlyUploaded", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 10), "total_budget": 500.0},
    ])
    manual_raw = [
        # Same account+platform as "Acme" above — manual's budget must win.
        {"Campaign": "Acme", "Platform": "DV360", "Start Date": "2026-01-01", "End Date": "2026-01-10",
         "Total Budget": 2000},
        {"Campaign": "OnlyManual", "Start Date": "2026-01-01", "End Date": "2026-01-10", "Total Budget": 300},
    ]
    valid, errors = agency_pacing.validate_manual_rows(manual_raw)
    assert errors == []

    result = agency_pacing.compute_pacing_table(setup, None, as_of=AS_OF, manual_rows=valid)
    by_account = _rows_by_account(result["rows"])
    assert len(result["rows"]) == 3  # Acme (merged), OnlyUploaded, OnlyManual
    assert by_account["Acme"]["total_budget"] == 2000.0  # manual won
    assert by_account["Acme"]["source"] == "Manual"
    assert by_account["OnlyUploaded"]["source"] == "Uploaded"
    assert by_account["OnlyManual"]["source"] == "Manual"


def test_invalid_manual_row_end_before_start_is_rejected_not_silently_run():
    manual_raw = [
        {"Campaign": "Backwards", "Start Date": "2026-01-10", "End Date": "2026-01-01", "Total Budget": 1000},
    ]
    valid, errors = agency_pacing.validate_manual_rows(manual_raw)
    assert valid == []
    assert len(errors) == 1
    assert errors[0]["account"] == "Backwards"
    assert any("Start Date" in e for e in errors[0]["errors"])


# ---- Regression: manual-entry dtype crash, and robust column/date
# detection for the real-world "Adidas" bug (header alias + date format
# not recognized, wrongly reported as "missing") -----------------------

def test_manual_entry_with_timestamp_and_nat_values_never_crashes():
    """st.data_editor's DateColumn hands back pandas Timestamp/NaT, not
    plain strings — validate_manual_rows must cope with both without
    raising (the dashboard crash was a StreamlitAPIException from a badly
    typed editor DataFrame, but the underlying validation must also be
    NaT-safe since an empty added row starts out all-NaT)."""
    manual_raw = [
        {"Campaign": "Nike", "Start Date": pd.Timestamp("2026-01-01"),
         "End Date": pd.Timestamp("2026-01-10"), "Total Budget": 1000.0},
        # A freshly-added, still-blank data_editor row.
        {"Campaign": None, "Start Date": pd.NaT, "End Date": pd.NaT, "Total Budget": None},
    ]
    valid, errors = agency_pacing.validate_manual_rows(manual_raw)
    assert len(valid) == 1
    assert valid[0]["account"] == "Nike"
    assert valid[0]["start_date"] == date(2026, 1, 1)
    assert len(errors) == 1
    assert errors[0]["account"] is None


def test_setup_column_alias_campaign_end_is_recognized_not_skipped():
    """Real bug: a Setup sheet with headers 'Campaign', 'Start', 'Campaign
    End', 'Total Budget' was skipped as 'missing end date' even though the
    column existed — 'Campaign End' wasn't a recognized alias for
    end_date. Covers map_setup -> normalize_setup end to end."""
    from specialists import generic_ingestion
    setup_sheet = pd.DataFrame([
        {"Campaign": "Adidas", "Start": "2026-01-01", "Campaign End": "2026-01-10", "Total Budget": 1000},
    ])
    wb_bytes = _workbook_bytes({"Setup": setup_sheet})
    ing = generic_ingestion.load_uploaded_bytes(wb_bytes, "setup.xlsx", sheet_name="Setup")

    mapping, canonical_df = agency_pacing.map_setup(ing)
    assert canonical_df is not None

    result = agency_pacing.compute_pacing_table(canonical_df, None, as_of=date(2026, 1, 6))
    assert result["skipped"] == []
    assert result["rows"][0]["account"] == "Adidas"
    assert result["rows"][0]["end_date"] == date(2026, 1, 10)


def test_setup_date_in_day_month_name_year_format_is_parsed():
    """'31 Dec 2026' / 'Dec 31 2026' style dates (no slashes) must parse,
    not fall through to a skipped 'missing end date'."""
    setup = _setup_df([
        {"account": "Puma", "start_date": "1 Jan 2026", "end_date": "31 Jan 2026", "total_budget": 1000.0},
    ])
    result = agency_pacing.compute_pacing_table(setup, None, as_of=date(2026, 1, 6))
    assert result["skipped"] == []
    assert result["rows"][0]["end_date"] == date(2026, 1, 31)


def test_setup_single_date_range_column_is_split_into_start_and_end():
    """A Setup sheet with one 'Flight' column holding both dates must be
    split into start_date/end_date rather than treated as missing both."""
    from specialists import generic_ingestion
    setup_sheet = pd.DataFrame([
        {"Campaign": "Reebok", "Flight": "01/12/2026 - 31/12/2026", "Total Budget": 1000},
    ])
    wb_bytes = _workbook_bytes({"Setup": setup_sheet})
    ing = generic_ingestion.load_uploaded_bytes(wb_bytes, "setup.xlsx", sheet_name="Setup")

    mapping, canonical_df = agency_pacing.map_setup(ing)
    assert canonical_df is not None
    rows = agency_pacing.normalize_setup(canonical_df)
    assert rows[0]["start_date"] is not None
    assert rows[0]["end_date"] is not None
    assert rows[0]["end_date"] > rows[0]["start_date"]


def test_skipped_row_shows_the_raw_value_that_failed_to_parse():
    """A row whose end-date cell holds real but unparseable gibberish must
    be skipped with the raw value surfaced, not a bare 'missing end date'
    that implies the column itself was empty."""
    setup = _setup_df([
        {"account": "Gibberish Co", "start_date": "2026-01-01", "end_date": "not-a-date", "total_budget": 1000.0},
    ])
    result = agency_pacing.compute_pacing_table(setup, None, as_of=date(2026, 1, 6))
    assert result["rows"] == []
    skipped = result["skipped"][0]
    assert "could not parse" in skipped["status"].lower()
    assert "not-a-date" in skipped["status"]
    assert skipped["raw_value"] == "not-a-date"


# ---- Phase 1 (N11 benchmark): stable IDs, target CPA/CTR, incidents sheet

def test_id_join_matches_performance_rows_even_if_account_name_differs():
    """When both Setup and Performance carry a stable io_id, join on that —
    not account name — so a renamed/retagged campaign still matches."""
    setup = _setup_df([
        {"account": "Acme Co.", "io_id": "IO-1", "platform": "DV360",
         "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    spend = _spend_df([
        {"market": "SE", "day": date(2026, 1, d), "account": "Acme (renamed)", "io_id": "IO-1",
         "cost": 100.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    result = agency_pacing.compute_pacing_table(setup, spend, as_of=AS_OF)
    assert result["joined_on"] == "ID"
    row = result["rows"][0]
    assert row["spend_available"] is True
    assert row["spend_till_date"] == 600.0


def test_name_join_used_when_no_id_present():
    result = agency_pacing.compute_pacing_table(_setup_df(SETUP_ROWS), _spend_df(SPEND_ROWS), as_of=AS_OF)
    assert result["joined_on"] == "name"


def test_target_cpa_and_ctr_pass_through_to_the_row():
    setup = _setup_df([
        {"account": "Acme", "platform": "DV360", "target_cpa": 25.0, "target_ctr": "2%",
         "start_date": date(2026, 1, 1), "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    result = agency_pacing.compute_pacing_table(setup, None, as_of=AS_OF)
    row = result["rows"][0]
    assert row["target_cpa"] == 25.0
    assert row["target_ctr"] == pytest.approx(0.02)


def test_underdelivery_and_overspend_risk_flags():
    setup = _setup_df([
        {"account": "SlowBurn", "platform": "DV360", "start_date": date(2026, 1, 1),
         "end_date": date(2026, 1, 10), "total_budget": 1000.0},
    ])
    # Day 6 of 10: forecasted 600, actual only 120 -> projected end spend well under 95% of budget.
    spend = _spend_df([
        {"market": "SE", "day": date(2026, 1, d), "account": "SlowBurn", "cost": 20.0, "platform": "DV360"}
        for d in range(1, 7)
    ])
    result = agency_pacing.compute_pacing_table(setup, spend, as_of=AS_OF)
    row = result["rows"][0]
    assert row["status"] == "Underpacing"
    assert row["underdelivery_risk"] is True
    assert row["overspend_risk"] is False


PACING_SHEET_TEST_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "provided", "Pacing Sheet_Test.xlsx")


def test_real_pacing_sheet_test_file_maps_and_computes_correctly():
    """Regression for a real organiser file (Pacing Sheet_Test.xlsx):
    'Flight Spend' used to get wrongly mapped to end_date (stealing the
    alias meant for 'Flight End Date'), collapsing the 'Sweden' tracker
    sheet's 3 IOs into garbage dates. This exercises the whole upload path
    end to end — sheet auto-detection (skipping the empty 'Austria' sheet
    and the non-tracker 'Look Up - Do Not Edit'/'Pacing Tracker - Links'
    sheets), exact-match column mapping, the file's own =TODAY() header
    cell as the reporting date, and the Setup-sheet snapshot spend_to_date
    (there's no separate daily Spend sheet) — against the organiser's own
    expected numbers."""
    with open(PACING_SHEET_TEST_PATH, "rb") as f:
        file_bytes = f.read()
    filename = os.path.basename(PACING_SHEET_TEST_PATH)

    report_date = agency_pacing.detect_report_date_from_header(file_bytes, filename)
    assert report_date == date(2026, 12, 8), "=TODAY() cached value minus a day"

    source = agency_pacing.ExcelPacingSource(file_bytes, filename)
    classified = source.load()
    assert classified["setup"]["sheet_used"] == "Sweden"
    assert classified["setup"]["row_count"] == 3
    assert classified["spend"] is None, "no separate daily Spend sheet in this file"

    mapping, setup_canonical = agency_pacing.map_setup(classified["setup"])
    by_field = {m["canonical_field"]: m["matched_column"] for m in mapping}
    assert by_field["start_date"] == "Flight Start Date"
    assert by_field["end_date"] == "Flight End Date"
    assert by_field["total_budget"] == "Budgets (Flight Budget)"
    assert by_field["spend_to_date"] == "Flight Spend"
    assert setup_canonical is not None

    result = agency_pacing.compute_pacing_table(setup_canonical, None, as_of=report_date)
    assert len(result["rows"]) == 3, "one row per IO, never aggregated by advertiser"
    assert result["flags"] == [], "spend_to_date snapshot must count as spend available"
    assert result["is_snapshot_file"] is True

    by_io = {str(r["io_id"]): r for r in result["rows"]}
    assert set(by_io) == {"1032592606", "1032314852", "1032592603"}

    passed = sum(1 for r in result["rows"] if r["days_passed"] == 16 and r["total_days"] == 28)
    assert passed == 3, "16 of 28 days passed for every IO"

    expected = {
        "1032592606": (142904, 250000, 1.00, "On Track"),
        "1032314852": (92611, 165001, 0.98, "On Track"),
        "1032592603": (57107, 100000, 1.00, "On Track"),
    }
    for io_id, (spend, budget, pacing, status) in expected.items():
        row = by_io[io_id]
        assert round(row["spend_till_date"]) == spend
        assert round(row["total_budget"]) == budget
        assert round(row["pacing"], 2) == pacing
        assert row["status"] == status


def test_incidents_sheet_is_auto_detected_and_mapped():
    incidents_sheet = pd.DataFrame([
        {"Campaign": "Acme", "Date": "2026-01-05", "Anomaly Type": "spend_spike"},
    ])
    wb_bytes = _workbook_bytes({"Labels": incidents_sheet})
    source = agency_pacing.ExcelPacingSource(wb_bytes, "labels.xlsx")
    classified = source.load()
    assert classified["incidents"] is not None
    assert classified["incidents"]["sheet_used"] == "Labels"

    mapping, canonical_df = agency_pacing.map_incidents(classified["incidents"])
    assert canonical_df is not None
    assert canonical_df.iloc[0]["account"] == "Acme"
    assert canonical_df.iloc[0]["anomaly_type"] == "spend_spike"
