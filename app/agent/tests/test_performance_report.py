"""Regression tests for the DV360 summary performance report feature
(specialists/performance_report.py): parsing the real organiser file
(Raw report.xlsx), the IO-number+format join against the real pacing
sheet (Pacing Sheet_Test.xlsx), eCPM-vs-goal/CTR/CPC/CPA KPIs, coverage
gaps, and re-running the pacing formula with the report's newer spend.
"""
import os
from datetime import date

from specialists import agency_pacing, performance_report

RAW_REPORT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "Raw report.xlsx")
PACING_SHEET_TEST_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "provided", "Pacing Sheet_Test.xlsx")


def _load_report():
    with open(RAW_REPORT_PATH, "rb") as f:
        return performance_report.parse_raw_report_bytes(f.read(), os.path.basename(RAW_REPORT_PATH))


def _load_pacing_setup_rows():
    with open(PACING_SHEET_TEST_PATH, "rb") as f:
        pacing_bytes = f.read()
    filename = os.path.basename(PACING_SHEET_TEST_PATH)
    source = agency_pacing.ExcelPacingSource(pacing_bytes, filename)
    classified = source.load()
    _, setup_canonical = agency_pacing.map_setup(classified["setup"])
    return agency_pacing.normalize_setup(setup_canonical)


def test_parses_data_sheet_skipping_total_row_and_footer():
    report = _load_report()
    assert report["sheet_used"] == "Data"
    assert len(report["rows"]) == 2, "Total row (blank IO name) and footer metadata must not become data rows"
    names = {r["io_full_name"] for r in report["rows"]}
    assert names == {
        "SE_ClientA_Xcat_OLV_RTB_125472_PG_48_Non-skip",
        "SE_ClientA_Xcat_OLV_RTB_125477_PG_48_Bumper",
    }


def test_reads_report_time_and_date_range_from_footer():
    report = _load_report()
    assert report["report_time"] == "2026/12/10 04:39 GMT"
    assert report["date_range_start"] == date(2026, 11, 23)
    assert report["date_range_end"] == date(2026, 12, 9)


def test_join_key_extracted_from_io_number_and_format():
    report = _load_report()
    by_name = {r["io_full_name"]: r for r in report["rows"]}
    non_skip = by_name["SE_ClientA_Xcat_OLV_RTB_125472_PG_48_Non-skip"]
    assert (non_skip["io_number"], non_skip["format"]) == ("125472", "Non-skip")
    assert non_skip["join_key"] == "125472+Non-skip"


def test_join_matches_by_io_number_and_format_despite_different_names_and_flags_amx_missing():
    """AMX (125474) is in the pacing sheet but not in this report — must be
    flagged as a coverage gap, not silently dropped or crash the join."""
    report = _load_report()
    setup_rows = _load_pacing_setup_rows()
    kpi_rows = performance_report.compute_kpis(report["rows"])
    join = performance_report.join_with_pacing_setup(kpi_rows, setup_rows)

    matched_keys = {m["join_key"] for m in join["matched"]}
    assert matched_keys == {"125472+Non-skip", "125477+Bumper"}
    assert join["missing_from_pacing"] == []

    missing_keys = {m["join_key"] for m in join["missing_from_report"]}
    assert missing_keys == {"125474+AMX"}


def test_kpis_match_the_organisers_expected_numbers():
    report = _load_report()
    kpi_rows = performance_report.compute_kpis(report["rows"])
    by_join_key = {r["join_key"]: r for r in kpi_rows}

    non_skip = by_join_key["125472+Non-skip"]
    assert non_skip["ecpm"] == 121.37
    assert non_skip["ecpm_vs_goal_pct"] == 1.1
    assert non_skip["ecpm_status"] == "Within goal"
    assert non_skip["ctr_pct"] == 0.067
    assert non_skip["cpa"] == 272.5
    assert non_skip["view_through_note"] is False

    bumper = by_join_key["125477+Bumper"]
    assert bumper["ecpm"] == 63.91
    assert bumper["ecpm_vs_goal_pct"] == -14.8
    assert "note" in bumper["ecpm_status"].lower()
    assert bumper["ctr_pct"] == 0.023
    assert bumper["cpa"] == 133.0
    assert bumper["view_through_note"] is True, "conversions (456) > clicks (222) is a note, not an anomaly"


def test_pacing_recomputed_with_the_reports_newer_spend_as_of_its_own_end_date():
    """The report's Date Range ends 2026-12-09, a day newer than the pacing
    sheet's own TODAY()-derived as-of (2026-12-08) — the existing pacing
    formula (unmodified) is re-run with the report's spend/date."""
    report = _load_report()
    setup_rows = _load_pacing_setup_rows()
    kpi_rows = performance_report.compute_kpis(report["rows"])
    join = performance_report.join_with_pacing_setup(kpi_rows, setup_rows)
    by_join_key = {m["join_key"]: m for m in join["matched"]}

    for join_key, expected_status in (("125472+Non-skip", "On Track"), ("125477+Bumper", "On Track")):
        m = by_join_key[join_key]
        row = performance_report.pacing_with_report_spend(m["setup"], m["report"], report["date_range_end"])
        assert round(row["pacing"], 2) == 1.00
        assert row["status"] == expected_status
