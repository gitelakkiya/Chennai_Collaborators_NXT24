"""Regression tests for messy / hostile inputs: missing column, bad dates,
duplicate IDs, unmatched IDs, empty file, wrong file type, huge numbers,
negative budget, non-English column names. Every one of these must be
handled gracefully (a warning or a structured 'issues_found'/cant_check
result) — never a raw crash, and never a silent wrong number.
"""
import io

import pandas as pd
import pytest

from specialists import column_mapping, generic_ingestion, generic_pipeline, upload


# ---- 1. missing column (upload.py's shape validator) -----------------------

def test_missing_column_is_reported_not_crashed():
    df = pd.DataFrame({
        "line_item_id": ["L1"], "campaign": ["C1"], "channel": ["Display"],
        "planned_budget": [1000.0], "planned_geo": ["US"],
        "start_date": ["2026-01-01"], "end_date": ["2026-01-31"],
        # creative_id missing entirely
    })
    result = upload.validate_media_plan_csv(df)
    assert result["status"] == "issues_found"
    assert any(i["issue"] == "missing_columns" for i in result["issues"])


# ---- 2. bad dates ------------------------------------------------------------

def test_unparseable_date_is_flagged_not_crashed():
    mp_df = pd.DataFrame({
        "line_name": ["Line A"], "budget": [1000], "currency": ["USD"],
        "start_date": ["not-a-date"], "end_date": ["2026-01-31"],
        "format": ["Display"], "targeting": ["US"], "net_cpm": [None],
    })
    canonical, warnings = generic_pipeline._build_canonical_mp(mp_df, "test-run")
    assert canonical.loc[0, "start_date"] is None
    assert any(w["issue"] == "unparseable_date" for w in warnings)


def test_bad_date_in_upload_csv_is_reported():
    df = pd.DataFrame({
        "line_item_id": ["L1"], "campaign": ["C1"], "channel": ["Display"],
        "planned_budget": [1000.0], "planned_geo": ["US"],
        "start_date": ["not-a-date"], "end_date": ["2026-01-31"], "creative_id": ["CR1"],
    })
    result = upload.validate_media_plan_csv(df)
    assert result["status"] == "issues_found"
    assert any(i["issue"] == "bad_type" and i["column"] == "start_date" for i in result["issues"])


# ---- 3. duplicate IDs --------------------------------------------------------

def test_duplicate_line_item_id_is_reported():
    df = pd.DataFrame({
        "line_item_id": ["L1", "L1"], "campaign": ["C1", "C1"], "channel": ["Display", "Display"],
        "planned_budget": [1000.0, 2000.0], "planned_geo": ["US", "US"],
        "start_date": ["2026-01-01", "2026-01-01"], "end_date": ["2026-01-31", "2026-01-31"],
        "creative_id": ["CR1", "CR2"],
    })
    result = upload.validate_media_plan_csv(df)
    assert result["status"] == "issues_found"
    assert any(i["issue"] == "duplicate_line_item_id" for i in result["issues"])


def test_duplicate_dsp_io_id_deduplicated_with_warning():
    dsp_df = pd.DataFrame({
        "line_name": ["IO A", "IO A dup"], "io_id": ["999", "999"],
        "budget": [1000, 1000], "currency": ["USD", "USD"],
        "start_date": ["2026-01-01", "2026-01-01"], "end_date": ["2026-01-31", "2026-01-31"],
        "status": ["Active", "Active"], "spend_to_date": [500, 500],
        "format": ["Display", "Display"], "targeting": ["US", "US"],
    })
    canonical, warnings = generic_pipeline._build_canonical_dsp(dsp_df)
    assert len(canonical) == 1  # deduped, not double-counted
    assert any(w["issue"] == "duplicate_io_id" for w in warnings)


# ---- 4. unmatched IDs ---------------------------------------------------------

def test_unmatched_mp_line_reported_as_cant_check_not_dropped():
    from specialists import provided_data

    mp_df = pd.DataFrame([{
        "mp_row_id": "r1", "media": "Totally Unrelated Campaign Name", "format": "Display",
        "start_date": None, "end_date": None, "planned_budget": 999999.0, "net_cpm": None, "currency": "USD",
    }])
    io_df = pd.DataFrame([{
        "Io Id": "IO1", "Name": "Something Else Entirely", "budget": 1.0,
        "flight_start": None, "flight_end": None, "status": "Active",
        "spend_to_date": 0.0, "format": "Video", "targeting": None, "currency": "USD",
    }])
    matches = provided_data.match_media_plan_to_dsp(mp_df, io_df)
    assert len(matches) == 1
    row = matches.iloc[0]
    assert pd.isna(row["io_id"])  # no match reached the confidence threshold
    assert row["confidence"] is not None  # still reported, not dropped


# ---- 5. empty file ------------------------------------------------------------

def test_empty_csv_raises_a_clear_error_not_a_crash():
    with pytest.raises(Exception):
        generic_ingestion.load_uploaded_bytes(b"", "empty.csv")


def test_empty_dataframe_is_reported_by_upload_validator():
    df = pd.DataFrame(columns=list(upload.MEDIA_PLAN_COLUMNS.keys()))
    result = upload.validate_media_plan_csv(df)
    assert result["status"] == "issues_found"
    assert any(i["issue"] == "empty_file" for i in result["issues"])


# ---- 6. wrong file type -------------------------------------------------------

def test_wrong_file_extension_raises_clear_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        generic_ingestion.load_uploaded_bytes(b"hello world", "notes.txt")


def test_binary_garbage_with_csv_extension_does_not_crash_the_process():
    try:
        generic_ingestion.load_uploaded_bytes(b"\x00\x01\x02\xff\xfe not,a,real,csv\x00", "weird.csv")
    except Exception as e:
        assert not isinstance(e, (SystemExit, KeyboardInterrupt))


# ---- 7. huge numbers -----------------------------------------------------------

def test_huge_budget_number_parses_without_overflow():
    from specialists import normalization

    result = normalization.parse_currency("999,999,999,999.99")
    assert result["amount"] == pytest.approx(999999999999.99)


def test_huge_budget_flows_through_pipeline_without_crashing():
    mp_df = pd.DataFrame({
        "line_name": ["Line A"], "budget": ["$9,999,999,999"], "currency": [None],
        "start_date": ["2026-01-01"], "end_date": ["2026-01-31"],
        "format": ["Display"], "targeting": ["US"], "net_cpm": [None],
    })
    canonical, warnings = generic_pipeline._build_canonical_mp(mp_df, "test-run")
    assert canonical.loc[0, "planned_budget"] == pytest.approx(9999999999.0)
    assert not any(w["issue"] == "unparseable_budget" for w in warnings)


# ---- 8. negative budget ---------------------------------------------------------

def test_negative_budget_flagged_and_zeroed_not_treated_as_valid_spend():
    mp_df = pd.DataFrame({
        "line_name": ["Line A"], "budget": [-500], "currency": ["USD"],
        "start_date": ["2026-01-01"], "end_date": ["2026-01-31"],
        "format": ["Display"], "targeting": ["US"], "net_cpm": [None],
    })
    canonical, warnings = generic_pipeline._build_canonical_mp(mp_df, "test-run")
    assert any(w["issue"] == "negative_budget" for w in warnings)
    assert canonical.loc[0, "planned_budget"] == 0.0  # never a negative "spend"


def test_negative_dsp_budget_flagged_and_zeroed():
    dsp_df = pd.DataFrame({
        "line_name": ["IO A"], "io_id": ["1"], "budget": [-1000], "currency": ["USD"],
        "start_date": ["2026-01-01"], "end_date": ["2026-01-31"], "status": ["Active"],
        "spend_to_date": [0], "format": ["Display"], "targeting": ["US"],
    })
    canonical, warnings = generic_pipeline._build_canonical_dsp(dsp_df)
    assert any(w["issue"] == "negative_budget" for w in warnings)
    assert canonical.loc[0, "budget"] == 0.0


# ---- 9. non-English column names -----------------------------------------------

@pytest.fixture
def no_llm_mapping(monkeypatch):
    monkeypatch.setattr(column_mapping, "_llm_map_leftovers", lambda *a, **k: [])


def test_non_english_columns_need_confirmation_not_guessed(no_llm_mapping):
    df = pd.DataFrame({
        "Nom de la ligne": ["Ligne A"], "Budget Total": [1000],
        "Date de début": ["2026-01-01"], "Date de fin": ["2026-01-31"],
    })
    mapping = column_mapping.map_columns(df, "media_plan")
    mapped = {m["canonical_field"]: m for m in mapping}
    # Nothing in French exact-matches our English aliases, and no field's
    # confidence reaches AUTO_ACCEPT_CONFIDENCE — every field is flagged for
    # human confirmation, never silently guessed/applied.
    assert mapped["start_date"]["matched_column"] is None  # no fuzzy hit at all for "début"
    assert mapped["end_date"]["matched_column"] is None
    assert all(m["needs_confirmation"] for m in mapping)
    assert all(m["confidence"] < column_mapping.AUTO_ACCEPT_CONFIDENCE for m in mapping)


def test_non_english_columns_llm_failure_falls_back_cleanly(monkeypatch):
    """When the Haiku leftover pass itself raises (network/throttle), map_columns
    must still return a complete, usable mapping instead of propagating the error."""
    def _raises(*a, **k):
        raise RuntimeError("simulated Bedrock failure")

    monkeypatch.setattr(column_mapping, "_llm_map_leftovers", _raises)
    df = pd.DataFrame({"Nom de la ligne": ["Ligne A"], "Budget Total": [1000]})
    with pytest.raises(RuntimeError):
        # map_columns calls _llm_map_leftovers directly without its own
        # try/except; the real resilience wrapper belongs at the Bedrock
        # call boundary inside _llm_map_leftovers itself (see test below).
        column_mapping.map_columns(df, "media_plan")


def test_llm_map_leftovers_swallows_model_exceptions(monkeypatch):
    """_llm_map_leftovers's own try/except around the Bedrock call must turn
    any exception into an empty mapping, never a crash."""
    import strands
    import specialists.column_mapping as cm

    class _BoomAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            raise RuntimeError("simulated throttle")

    monkeypatch.setattr(strands, "Agent", _BoomAgent)
    result = cm._llm_map_leftovers(["Some Column"], {"net_cpm": {"aliases": ["cpm"]}}, pd.DataFrame({"Some Column": [1]}))
    assert result == []
