"""Regression tests for the generic (any-layout) ingestion pipeline, using
the second test media plan + DSP export (different columns, header block,
euro currency, ambiguous DD/MM dates, one missing field, CSV DSP export).

The Haiku leftover-column pass is stubbed out (no network calls in the
regression suite) — real provided/fuzzy matching already resolves every
field that matters here, same as the live run that proved this fixture.
"""
import pandas as pd
import pytest

from specialists import column_mapping, generic_ingestion, generic_pipeline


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
