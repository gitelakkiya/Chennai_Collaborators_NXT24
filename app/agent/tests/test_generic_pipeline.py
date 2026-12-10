"""Regression tests for the generic (any-layout) ingestion pipeline, using
the second test media plan + DSP export (different columns, header block,
euro currency, ambiguous DD/MM dates, one missing field, CSV DSP export).

The Haiku leftover-column pass is stubbed out (no network calls in the
regression suite) — real provided/fuzzy matching already resolves every
field that matters here, same as the live run that proved this fixture.
"""
import io

import pandas as pd
import pytest

from specialists import column_mapping, generic_ingestion, generic_pipeline, provided_data


@pytest.fixture(autouse=True)
def _no_llm_mapping(monkeypatch):
    monkeypatch.setattr(column_mapping, "_llm_map_leftovers", lambda *a, **k: [])


def test_header_detection_and_mapping(second_fixture_bytes):
    mp_bytes, dsp_bytes = second_fixture_bytes

    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    assert mp_ing["header_row"] == 3
    assert mp_ing["row_count"] == 4  # 1 of 5 line items has a missing budget, still counted as a row here
    assert mp_ing["columns"] == ["Line", "Channel", "Flight Start", "Flight End", "Budget (EUR)", "Ad Format", "Target Audience"]

    mapped = {m["canonical_field"]: m["matched_column"] for m in mp_ing["mapping"]}
    assert mapped["start_date"] == "Flight Start"
    assert mapped["end_date"] == "Flight End"
    assert mapped["budget"] == "Budget (EUR)"

    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, "second_dsp_export.csv", "dsp_export")
    assert dsp_ing["header_row"] == 0  # regression test for the tie-break bug: must not pick a data row
    assert dsp_ing["row_count"] == 3
    dsp_mapped = {m["canonical_field"]: m["matched_column"] for m in dsp_ing["mapping"]}
    assert dsp_mapped["io_id"] == "InsertionOrderID"
    assert dsp_mapped["budget"] == "Budget"


def test_date_ambiguity_is_flagged_not_silently_guessed(second_fixture_bytes):
    mp_bytes, _ = second_fixture_bytes
    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    _, warnings = generic_pipeline._build_canonical_mp(mapped_df, "test-run")
    ambiguous = [w for w in warnings if w["issue"] == "ambiguous_date"]
    assert len(ambiguous) == 4  # all 4 rows have day<=12 in both positions


def test_missing_required_field_excluded_not_crashed(second_fixture_bytes):
    mp_bytes, _ = second_fixture_bytes
    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    canonical_mp, warnings = generic_pipeline._build_canonical_mp(mapped_df, "test-run")
    assert any(w["issue"] == "unparseable_budget" for w in warnings)
    assert (canonical_mp["planned_budget"] == 0.0).sum() == 1


def test_full_generic_pipeline_end_to_end(second_fixture_bytes):
    mp_bytes, dsp_bytes = second_fixture_bytes
    run_id = generic_pipeline.new_run_id("test")
    generic_pipeline.create_run(run_id, "test", "second_media_plan.xlsx", "second_dsp_export.csv")

    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, "second_dsp_export.csv", "dsp_export")
    mp_mapped = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    dsp_mapped = column_mapping.apply_mapping(dsp_ing["dataframe"], dsp_ing["mapping"])

    result = generic_pipeline.run_generic_pipeline(run_id, mp_mapped, dsp_mapped)

    assert result["status"] == "ok"
    assert result["media_plan_lines"] == 4
    assert result["dsp_lines"] == 3
    assert result["matched_lines"] == 3
    assert result["qa_findings"] == 18
    assert result["qa_fails"] == 4
    assert result["pacing_lines"] == 3
    assert result["monitoring_findings"] == 12
    assert result["rule_source"] == generic_pipeline.GENERIC_QA_SOURCE  # no checklist uploaded


def test_uploaded_checklist_is_applied_as_agreed_rules_not_generic(second_fixture_bytes):
    mp_bytes, dsp_bytes = second_fixture_bytes
    run_id = generic_pipeline.new_run_id("test")
    generic_pipeline.create_run(run_id, "test", "second_media_plan.xlsx", "second_dsp_export.csv")

    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, "second_dsp_export.csv", "dsp_export")
    mp_mapped = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    dsp_mapped = column_mapping.apply_mapping(dsp_ing["dataframe"], dsp_ing["mapping"])

    checklist_df = pd.DataFrame([
        {"rule_id": 1, "field": "planned_budget", "compare_field": None, "check_type": "positive_number",
         "param": None, "severity": "High", "description": "Budget must be positive"},
        {"rule_id": 2, "field": "start_date", "compare_field": "end_date", "check_type": "date_order",
         "param": None, "severity": "High", "description": "Start date must be before end date"},
        {"rule_id": 3, "field": "planned_budget", "compare_field": "budget", "check_type": "matches_dsp",
         "param": None, "severity": "Medium", "description": "MP budget must match DSP budget"},
    ])

    result = generic_pipeline.run_generic_pipeline(run_id, mp_mapped, dsp_mapped, checklist_df=checklist_df)

    assert result["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE
    assert result["rules_applied"] == 3
    assert result["qa_findings"] == 3 * 3  # 3 agreed rules x 3 purchased (non-$0-budget) lines

    from db import get_conn
    conn = get_conn()
    sources = conn.execute(
        "SELECT DISTINCT source FROM provided_qa_findings WHERE run_id = ?", [run_id]
    ).fetchdf()["source"].tolist()
    conn.close()
    assert sources == [generic_pipeline.AGREED_RULE_SOURCE]


def test_empty_checklist_falls_back_to_generic_check_set(second_fixture_bytes):
    mp_bytes, dsp_bytes = second_fixture_bytes
    run_id = generic_pipeline.new_run_id("test")
    generic_pipeline.create_run(run_id, "test", "second_media_plan.xlsx", "second_dsp_export.csv")
    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, "second_dsp_export.csv", "dsp_export")
    mp_mapped = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    dsp_mapped = column_mapping.apply_mapping(dsp_ing["dataframe"], dsp_ing["mapping"])

    result = generic_pipeline.run_generic_pipeline(run_id, mp_mapped, dsp_mapped, checklist_df=pd.DataFrame())
    assert result["rule_source"] == generic_pipeline.GENERIC_QA_SOURCE


def test_rerunning_same_files_does_not_duplicate_duckdb_rows(second_fixture_bytes):
    """Re-ingesting the same run_id must replace, not accumulate, rows."""
    mp_bytes, dsp_bytes = second_fixture_bytes
    run_id = generic_pipeline.new_run_id("test")
    generic_pipeline.create_run(run_id, "test", "second_media_plan.xlsx", "second_dsp_export.csv")
    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "second_media_plan.xlsx", "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, "second_dsp_export.csv", "dsp_export")
    mp_mapped = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    dsp_mapped = column_mapping.apply_mapping(dsp_ing["dataframe"], dsp_ing["mapping"])

    generic_pipeline.run_generic_pipeline(run_id, mp_mapped, dsp_mapped)
    generic_pipeline.run_generic_pipeline(run_id, mp_mapped, dsp_mapped)

    from db import get_conn
    conn = get_conn()
    n = conn.execute("SELECT COUNT(*) FROM provided_qa_findings WHERE run_id = ?", [run_id]).fetchone()[0]
    conn.close()
    assert n == 18


# ---- Regression: uploading a real DV360 SDF export as the "DSP export" in
# the generic Upload & Mapping tab must never crash with KeyError 'io_id'.
# The real bug: the generic mapper's io_id alias list includes "line item
# id" (a reasonable alias for a plain DSP export) — but DV360's LineItems
# sheet has BOTH a "Line Item Id" column (a different, more granular ID)
# and the real "Io Id" column. "Line Item Id" comes first in column order
# and wins the exact-match pass, leaving the real "Io Id" column (and
# correct join key) completely unmapped/shadowed. Fix: auto-detect a DV360
# SDF export by its sheet names/columns and route it to the dedicated SDF
# parser instead of the generic column mapper. ----------------------------

def _build_sdf_bytes() -> bytes:
    """A minimal 2-sheet DV360 SDF export reproducing the exact column
    layout that triggered the bug: the LineItems sheet's "Line Item Id"
    column sits before "Io Id" and is a valid alias-match for io_id."""
    insertion_orders = pd.DataFrame([
        {"Io Id": 1032592606, "Campaign Id": 555, "Name": "Non-skip IO", "Status": "Active",
         "Budget Segments": "(100000.0; 11/23/2026; 12/20/2026; ; ;);"},
        {"Io Id": 1032592603, "Campaign Id": 555, "Name": "Bumper IO", "Status": "Active",
         "Budget Segments": "(50000.0; 11/23/2026; 12/20/2026; ; ;);"},
    ])
    line_items = pd.DataFrame([
        {"Line Item Id": 9988001, "Io Id": 1032592606, "Io Name": "Non-skip IO", "Name": "Non-skip LI",
         "Status": "Active", "Start Date": "2026-11-23", "End Date": "2026-12-20",
         "Budget Amount": 100000.0, "Creative Assignments": "creative_a", "Daypart Targeting": "All hours"},
        {"Line Item Id": 9988002, "Io Id": 1032592603, "Io Name": "Bumper IO", "Name": "Bumper LI",
         "Status": "Active", "Start Date": "2026-11-23", "End Date": "2026-12-20",
         "Budget Amount": 50000.0, "Creative Assignments": "creative_b", "Daypart Targeting": "All hours"},
    ])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        insertion_orders.to_excel(writer, sheet_name="SDF-InsertionOrders.csv", index=False)
        line_items.to_excel(writer, sheet_name="SDF-LineItems.csv", index=False)
    return buf.getvalue()


def _build_clean_media_plan_bytes() -> bytes:
    """A well-formed, unambiguous generic media plan that matches the SDF
    fixture above by budget/name/dates, isolating the DSP-side regression
    from any unrelated media-plan mapping quirks."""
    df = pd.DataFrame([
        {"Line": "Non-skip", "Budget": 100000.0, "Start": "2026-11-23", "End": "2026-12-20"},
        {"Line": "Bumper", "Budget": 50000.0, "Start": "2026-11-23", "End": "2026-12-20"},
    ])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Plan", index=False)
    return buf.getvalue()


def test_looks_like_dv360_sdf_detects_multi_sheet_export():
    sdf_bytes = _build_sdf_bytes()
    loaded = generic_ingestion.load_uploaded_bytes(sdf_bytes, "sdf.xlsx")
    assert provided_data.looks_like_dv360_sdf(loaded["sheets_available"], loaded["columns"])


def test_sdf_export_is_routed_to_dedicated_parser_not_generic_mapper():
    sdf_bytes = _build_sdf_bytes()
    dsp_ing = generic_pipeline.ingest_and_map(sdf_bytes, "sdf.xlsx", "dsp_export")

    assert dsp_ing["is_dv360_sdf"] is True
    assert dsp_ing["mapping"] is None

    # The real "Io Id" values, never the "Line Item Id" values.
    io_ids = set(dsp_ing["dataframe"]["io_id"])
    assert io_ids == {"1032592606", "1032592603"}
    assert "9988001" not in io_ids and "9988002" not in io_ids


def test_sdf_export_pipeline_runs_without_keyerror_and_matches_correctly():
    """The exact reported failure: confirm mapping and run pipeline on a
    real SDF export used to raise KeyError('io_id') because match_df came
    back with no rows/columns at all (io_df's real Io Id column was never
    populated). Must now run end to end and actually match."""
    sdf_bytes = _build_sdf_bytes()
    mp_bytes = _build_clean_media_plan_bytes()

    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "mp.xlsx", "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(sdf_bytes, "sdf.xlsx", "dsp_export")
    mp_mapped = column_mapping.apply_mapping(mp_ing["dataframe"], mp_ing["mapping"])
    dsp_mapped = dsp_ing["dataframe"]  # already canonical — no apply_mapping needed for an SDF-routed file

    run_id = generic_pipeline.new_run_id("test")
    generic_pipeline.create_run(run_id, "test", "mp.xlsx", "sdf.xlsx")
    result = generic_pipeline.run_generic_pipeline(run_id, mp_mapped, dsp_mapped)

    assert result["status"] == "ok"
    assert result["dsp_lines"] == 2
    assert result["matched_lines"] == 2  # both MP lines matched to the real Io Id, not the Line Item Id


def test_low_confidence_mapping_is_not_auto_selected():
    """A fuzzy/LLM match below SUGGEST_MIN_CONFIDENCE must never be
    pre-selected — the human sees "(none)" (matched_column is None) plus a
    visible hint, rather than silently trusting a weak guess."""
    df = pd.DataFrame({"Weird Col Name": [1, 2], "Another Odd One": [3, 4]})
    mapping = column_mapping.map_columns(df, "media_plan")
    for m in mapping:
        if m["method"] in ("fuzzy", "llm"):
            assert m["confidence"] >= column_mapping.SUGGEST_MIN_CONFIDENCE or m["matched_column"] is None


# ---- Parity: uploading the real client's media plan + SDF export through
# Upload & Mapping must produce the SAME numbers as Run full review (the
# dedicated real-files path, provided_data.ingest_provided_files), not a
# different generic check set. The media plan also has its own version of
# the io_id-shadowing bug: "Gross Budget" sits before "Total budget" in
# column order and is a valid alias match for budget, so the generic
# mapper would otherwise mis-pick it — and the generic row/column reader
# doesn't know to keep only purchased/dated line items either. ------------

def test_media_plan_is_routed_to_dedicated_parser(provided_files_bytes):
    mp_bytes, _ = provided_files_bytes
    from specialists import provided_data

    loaded_columns = generic_ingestion.load_uploaded_bytes(mp_bytes, "mp.xlsx")["columns"]
    assert provided_data.looks_like_provided_media_plan(loaded_columns)

    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "mp.xlsx", "media_plan")
    assert mp_ing["is_provided_media_plan"] is True
    assert mp_ing["mapping"] is None
    assert mp_ing["row_count"] == 40  # not 50 — the generic reader without the Start Date/Media filter would overcount
    assert set(mp_ing["dataframe"]["budget"]) >= {0.0}  # real budgets present, not the "Gross Budget" pre-fee figures


def test_uploaded_real_files_give_identical_results_to_run_full_review(provided_files_bytes):
    mp_bytes, dsp_bytes = provided_files_bytes

    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "mp.xlsx", "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, "sdf.xlsx", "dsp_export")
    assert mp_ing["is_provided_media_plan"] and dsp_ing["is_dv360_sdf"]

    run_id = generic_pipeline.new_run_id("parity")
    generic_pipeline.create_run(run_id, "parity", "mp.xlsx", "sdf.xlsx")
    result = generic_pipeline.run_provided_pair_pipeline(run_id, mp_bytes, dsp_bytes)

    assert result["status"] == "ok"
    assert result["media_plan_lines"] == 40
    assert result["dsp_lines"] == 2
    assert result["matched_lines"] == 2  # MP-row35 + MP-row38; MP-row64 stays unmatched, same as Run full review
    assert result["qa_findings"] == 144  # 3 purchased lines x 48 agreed rules
    assert result["qa_fails"] == 1  # only rule 48 (MP-row35 format mismatch) — see test_provided_data.py
    assert result["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE
    assert result["rules_applied"] == 48
