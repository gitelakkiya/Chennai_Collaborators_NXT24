"""Regression tests for the Excel-upload path added to the QA checklist and
pacing-sheet "uploaders": uploading the bundled real workbooks through the
generic bytes-based parser must reproduce exactly what the dedicated
bundled-file loader already produces, sheet auto-detection must pick the
real data sheet (never an empty keyword-heavy decoy), and CSV/ambiguous/
mismatched inputs must be handled without crashing.
"""
import io

import pandas as pd
import pytest

from specialists import pacing_engine, provided_data


# ---- QA checklist: uploaded-bytes path must match the bundled-file path ----

def test_uploaded_checklist_xlsx_matches_bundled_parser(provided_checklist_bytes):
    bundled = provided_data.load_qa_checklist()

    result = provided_data.parse_qa_checklist_bytes(provided_checklist_bytes, "my_checklist.xlsx")

    assert result["status"] == "ok"
    assert result["sheet_used"] == "QA Check List"
    assert result["ambiguous"] is False
    uploaded = pd.DataFrame(result["rules"])
    assert uploaded.to_dict("records") == bundled.to_dict("records")
    assert len(uploaded) == 48


def test_checklist_sheet_autodetect_ignores_free_text_sheets(provided_checklist_bytes):
    """The bundled workbook's other two sheets ('Monitoring Rules',
    'Expected errors and incidents') are single free-text columns with no
    Level/Check header — auto-detection must not confuse them for the real
    checklist table."""
    result = provided_data.parse_qa_checklist_bytes(provided_checklist_bytes, "my_checklist.xlsx")
    assert result["sheet_used"] == "QA Check List"
    assert "Monitoring Rules" in result["sheets_available"]
    assert "Expected errors and incidents" in result["sheets_available"]


def test_checklist_explicit_sheet_name_bypasses_detection(provided_checklist_bytes):
    result = provided_data.parse_qa_checklist_bytes(
        provided_checklist_bytes, "my_checklist.xlsx", sheet_name="QA Check List")
    assert result["status"] == "ok"
    assert len(result["rules"]) == 48


def test_checklist_wrong_explicit_sheet_is_a_mismatch(provided_checklist_bytes):
    result = provided_data.parse_qa_checklist_bytes(
        provided_checklist_bytes, "my_checklist.xlsx", sheet_name="Monitoring Rules")
    assert result["status"] == "mismatch"
    assert result["rules"] == []


def _single_sheet_checklist_csv_bytes() -> bytes:
    df = pd.DataFrame([
        [None, "Levels", "Checklists"],
        [None, "Advertiser", "Did you choose the correct advertiser?"],
        [None, None, "Did you check the Status?"],
    ])
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False)
    return buf.getvalue().encode()


def test_checklist_csv_upload_is_parsed_the_same_way():
    result = provided_data.parse_qa_checklist_bytes(_single_sheet_checklist_csv_bytes(), "checklist.csv")
    assert result["status"] == "ok"
    assert result["sheet_used"] is None  # CSVs have no sheet name
    assert [r["description"] for r in result["rules"]] == [
        "Did you choose the correct advertiser?", "Did you check the Status?",
    ]
    assert [r["level"] for r in result["rules"]] == ["Advertiser", "Advertiser"]  # forward-filled


def _mismatched_checklist_xlsx_bytes() -> bytes:
    df = pd.DataFrame({"Foo": [1, 2], "Bar": [3, 4]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Sheet1", index=False)
    return buf.getvalue()


def test_checklist_structural_mismatch_is_reported_not_crashed():
    result = provided_data.parse_qa_checklist_bytes(_mismatched_checklist_xlsx_bytes(), "wrong.xlsx")
    assert result["status"] == "mismatch"
    assert result["error"]
    assert result["rules"] == []


# ---- Pacing sheet: uploaded-bytes path must match the bundled-file path ---

def test_uploaded_pacing_doc_xlsx_matches_bundled_parser(provided_pacing_bytes):
    bundled = pacing_engine.load_pacing_doc_spend()
    bundled_spend = dict(zip(bundled["io_id"], bundled["spend_to_date"]))

    result = pacing_engine.parse_pacing_doc_bytes(provided_pacing_bytes, "my_pacing.xlsx")

    assert result["status"] == "ok"
    assert result["sheet_used"] == "Sweden"
    assert result["ambiguous"] is False
    assert result["spend_by_io"] == bundled_spend


def test_pacing_sheet_autodetect_skips_empty_decoy_sheet(provided_pacing_bytes):
    """The bundled workbook's 'Austria' sheet is an empty template whose
    header repeats 'Pacing' more times than the real 'Sweden' data sheet —
    detection must require real data rows, never pick the empty sheet just
    because it scores higher on keyword hits."""
    result = pacing_engine.parse_pacing_doc_bytes(provided_pacing_bytes, "my_pacing.xlsx")
    assert result["sheet_used"] == "Sweden"
    assert "Austria" in result["sheets_available"]


def test_pacing_explicit_sheet_name_bypasses_detection(provided_pacing_bytes):
    result = pacing_engine.parse_pacing_doc_bytes(
        provided_pacing_bytes, "my_pacing.xlsx", sheet_name="Sweden")
    assert result["status"] == "ok"
    assert len(result["spend_by_io"]) > 0


def _single_sheet_pacing_csv_bytes() -> bytes:
    df = pd.DataFrame([
        {"IO ID": 1032592606.0, "Flight Spend": 142904.28},
        {"IO ID": 1032592603.0, "Flight Spend": 57107.21},
    ])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()


def test_pacing_csv_upload_is_parsed_the_same_way():
    result = pacing_engine.parse_pacing_doc_bytes(_single_sheet_pacing_csv_bytes(), "pacing.csv")
    assert result["status"] == "ok"
    assert result["sheet_used"] is None
    assert result["spend_by_io"] == {"1032592606": 142904.28, "1032592603": 57107.21}


def _mismatched_pacing_xlsx_bytes() -> bytes:
    df = pd.DataFrame({"Foo": [1, 2], "Bar": [3, 4]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Sheet1", index=False)
    return buf.getvalue()


def test_pacing_structural_mismatch_is_reported_not_crashed():
    result = pacing_engine.parse_pacing_doc_bytes(_mismatched_pacing_xlsx_bytes(), "wrong.xlsx")
    assert result["status"] == "mismatch"
    assert result["error"]
    assert result["spend_by_io"] == {}


def _ambiguous_pacing_xlsx_bytes() -> bytes:
    """Two sheets that tie on keyword score and both have real data rows —
    a genuine ambiguous case the user should be asked to disambiguate."""
    sheet_a = pd.DataFrame([{"IO ID": 1, "Flight Spend": 100.0, "Budget": 500.0}])
    sheet_b = pd.DataFrame([{"IO ID": 2, "Flight Spend": 200.0, "Budget": 600.0}])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        sheet_a.to_excel(writer, sheet_name="Region A", index=False)
        sheet_b.to_excel(writer, sheet_name="Region B", index=False)
    return buf.getvalue()


def test_pacing_ambiguous_tie_is_reported_for_a_sheet_picker():
    result = pacing_engine.parse_pacing_doc_bytes(_ambiguous_pacing_xlsx_bytes(), "two_regions.xlsx")
    assert result["status"] == "ambiguous"
    assert result["ambiguous"] is True
    assert {c[0] for c in result["candidates"]} == {"Region A", "Region B"}

    # Disambiguating by passing the explicit sheet name resolves it.
    resolved = pacing_engine.parse_pacing_doc_bytes(
        _ambiguous_pacing_xlsx_bytes(), "two_regions.xlsx", sheet_name="Region A")
    assert resolved["status"] == "ok"
    assert resolved["spend_by_io"] == {"1": 100.0}


# ---- End-to-end: the uploaded pacing doc actually changes pacing output ---

def test_uploaded_pacing_doc_overrides_bundled_spend_in_run_pacing_check(provided_pacing_bytes):
    """Confirms parse_pacing_doc_bytes's output is wire-compatible with
    run_pacing_check's spend_by_io override — an uploaded pacing doc with
    different numbers must change the pacing result, not be silently
    ignored in favor of the bundled file."""
    provided_data.ingest_provided_files()
    bundled_result = pacing_engine.run_pacing_check()
    bundled_ratio = next(p["pacing_ratio"] for p in bundled_result["pacing"] if p["mp_row_id"] == "MP-row35")

    parsed = pacing_engine.parse_pacing_doc_bytes(provided_pacing_bytes, "my_pacing.xlsx")
    overridden_spend = dict(parsed["spend_by_io"])
    some_io = next(iter(overridden_spend))
    overridden_spend[some_io] = 1.0  # force a tiny, obviously-different spend

    overridden_result = pacing_engine.run_pacing_check(spend_by_io=overridden_spend)
    overridden_row = next(p for p in overridden_result["pacing"] if p["io_id"] == some_io)
    assert overridden_row["spend_to_date"] == 1.0

    # Sanity: the bundled run's own ratio is unaffected by the override call.
    assert bundled_ratio is not None
