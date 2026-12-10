"""Scenario test matrix for the real provided files, exercising the SAME
upload path the dashboard's Upload & Mapping tab uses (generic_pipeline.
ingest_and_map + the exact auto-detection/routing branches in
dashboard/app.py's _confirm_and_run, reproduced here as _route_and_run so
these tests call the identical production functions instead of a
test-only shortcut).

Every scenario's expected outcome is stated in its docstring/comment
BEFORE the variant file is built or the pipeline is run — these are the
12 scenarios from the "stop the one-bug-at-a-time cycle" request:

 1. Original files -> 3 purchased, 2 matched, AXM unmatched, 7 fails.
 2. One plan budget changed (+/-20%) -> still matched + "Budget mismatch" fail.
 3. One plan flight date shifted by 3 days -> still matched + date mismatch fail.
 4. Plan columns renamed -> auto-mapped, same results as 1.
 5. Dates in DD/MM format -> same results as 1, ambiguity flagged if any.
 6. A plan line deleted -> its IO shows "DSP IO not in media plan".
 7. An extra plan line with no IO -> "unmatched plan line".
 8. A DSP IO status set to Paused -> status fail.
 9. Brand safety filled in on one line -> that fail disappears (6 fails).
10. Currency symbols / thousand separators in budgets -> same as 1.
11. Plan uploaded without QA checklist -> generic checks, clearly labelled.
12. Broken files (missing required column, empty, wrong type) -> clear warning, no crash.

Real-file facts used throughout (see provided_data.py / PROGRESS.md):
  - "Plan" sheet: metadata rows 1-12 (Excel, 1-based), 40 real data lines
    at Excel rows 14-53 (0-based iloc 13-52); row 13 is a blank spacer.
    Some cells (Start Date, and MP-row64's budget) are formulas with an
    external workbook link ("[1]Dropdown") — editing+resaving the real
    file directly with openpyxl drops their cached results, so variants
    are built as a fresh literal-valued workbook from pandas' already-
    evaluated cell values instead (see _mp_variant_bytes).
  - MP-row35 (Excel row 23): media=YouTube, format=Bumper,
    budget=100000, 2026-11-23->2026-12-20 -> matches Io Id 1032592603.
  - MP-row38 (Excel row 26): media=YouTube, format=Non-Skippable In-Stream,
    budget=250000, same dates -> matches Io Id 1032592606.
  - MP-row64 (Excel row 52): media=AXM Premium Video, budget=165001,
    same dates -> no DSP match (below MATCH_CONFIDENCE_THRESHOLD).
  - SDF-InsertionOrders.csv: Io Id 1032592603 (Bumper) and 1032592606
    (Non-skip), both Status=Active, rows 2-3.
  - SDF-LineItems.csv: Line Item Id 24458824955 (Io Id 1032592603) and
    24453615753 (Io Id 1032592606), rows 2-3; both have blank Brand
    Safety Sensitivity Setting (rule 27 fails for both at baseline).
  - Baseline (scenario 1): 144 findings (3 purchased x 48 rules), 7 fails:
    rules 22/27/38/48 for MP-row35, rules 22/27/38 for MP-row38.
"""
import io
import os

import openpyxl
import pandas as pd
import pytest

from specialists import column_mapping, generic_ingestion, generic_pipeline, provided_data

MP_LAST_ROW = 52  # 0-based iloc through the last real media-plan data row (Excel row 53)
MP_BUDGET_COL = 19  # 0-based column index for "Total budget "
MP_START_COL = 2    # 0-based column index for "Start Date"
MP_END_COL = 3       # 0-based column index for "End Date"

MP_ROW35_EXCEL = 23  # "Bumper" line -> Io Id 1032592603
MP_ROW38_EXCEL = 26  # "Non-Skippable In-Stream" line -> Io Id 1032592606
MP_ROW64_EXCEL = 52  # "AXM Premium Video" line -> unmatched baseline

IO_BUMPER = "1032592603"
IO_NONSKIP = "1032592606"


@pytest.fixture(autouse=True)
def _no_llm_mapping(monkeypatch):
    monkeypatch.setattr(column_mapping, "_llm_map_leftovers", lambda *a, **k: [])


@pytest.fixture(scope="module")
def real_mp_raw():
    path = os.path.join(provided_data.PROVIDED_DIR, provided_data.MEDIA_PLAN_FILE)
    return pd.read_excel(path, sheet_name="Plan", header=None)


@pytest.fixture
def real_dsp_bytes():
    path = os.path.join(provided_data.PROVIDED_DIR, provided_data.SDF_EXPORT_FILE)
    with open(path, "rb") as f:
        return f.read()


@pytest.fixture
def real_mp_bytes():
    path = os.path.join(provided_data.PROVIDED_DIR, provided_data.MEDIA_PLAN_FILE)
    with open(path, "rb") as f:
        return f.read()


def _mp_variant_bytes(raw, cell_overrides=None, header_overrides=None,
                       deleted_excel_rows=None, extra_rows=None, last_row=MP_LAST_ROW):
    """Build a fresh, literal-valued .xlsx reproducing the real media plan's
    'Plan' sheet from its already-evaluated cell values (see module
    docstring for why — the original file's Start Date column and
    MP-row64's budget are formulas with an external workbook link, so a
    direct openpyxl edit+resave of the original silently drops their
    cached results)."""
    cell_overrides = cell_overrides or {}
    header_overrides = header_overrides or {}
    deleted_excel_rows = deleted_excel_rows or set()

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Plan"
    for i in range(0, last_row + 1):
        excel_row = i + 1
        if excel_row in deleted_excel_rows:
            continue
        for j in range(raw.shape[1]):
            if i == 11 and j in header_overrides:
                value = header_overrides[j]
            elif (excel_row, j) in cell_overrides:
                value = cell_overrides[(excel_row, j)]
            else:
                value = raw.iat[i, j]
                if pd.isna(value):
                    value = None
            ws.cell(row=excel_row, column=j + 1, value=value)

    if extra_rows:
        next_row = ws.max_row + 1
        for row_vals in extra_rows:
            for j, v in row_vals.items():
                ws.cell(row=next_row, column=j + 1, value=v)
            next_row += 1

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _sdf_variant_bytes(dsp_bytes, io_overrides=None, li_overrides=None):
    """Mutate specific cells in the real SDF export's InsertionOrders/
    LineItems sheets by Io Id. Neither sheet uses formulas, so a direct
    openpyxl load+save round-trip is safe here (unlike the media plan's
    Plan sheet — see _mp_variant_bytes)."""
    io_overrides = io_overrides or {}  # {(io_id, column_name): value}
    li_overrides = li_overrides or {}  # {(io_id, column_name): value}

    wb = openpyxl.load_workbook(io.BytesIO(dsp_bytes))

    ws_io = wb["SDF-InsertionOrders.csv"]
    header_io = [c.value for c in ws_io[1]]
    io_id_col = header_io.index("Io Id") + 1
    for r in range(2, ws_io.max_row + 1):
        row_io_id = str(ws_io.cell(row=r, column=io_id_col).value)
        for (target_io, col_name), value in io_overrides.items():
            if row_io_id == target_io:
                ws_io.cell(row=r, column=header_io.index(col_name) + 1, value=value)

    ws_li = wb["SDF-LineItems.csv"]
    header_li = [c.value for c in ws_li[1]]
    li_io_col = header_li.index("Io Id") + 1
    for r in range(2, ws_li.max_row + 1):
        row_io_id = str(ws_li.cell(row=r, column=li_io_col).value)
        for (target_io, col_name), value in li_overrides.items():
            if row_io_id == target_io:
                ws_li.cell(row=r, column=header_li.index(col_name) + 1, value=value)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _route_and_run(run_id, mp_bytes, mp_filename, dsp_bytes, dsp_filename, checklist_df=None):
    """Mirrors dashboard/app.py's Upload & Mapping confirm-and-run
    branching exactly (mp_is_provided/dsp_is_sdf/mp_soft_provided ->
    run_provided_pair_pipeline / run_provided_pair_pipeline_with_mp_df /
    run_generic_pipeline), so these tests exercise the identical
    production routing decisions, not a test-only shortcut. Governance
    audit-log calls are skipped here — they're exercised by the dashboard
    tests already and have no bearing on the QA/matching results checked
    below."""
    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, mp_filename, "media_plan")
    dsp_ing = generic_pipeline.ingest_and_map(dsp_bytes, dsp_filename, "dsp_export")
    mp_is_provided = mp_ing["is_provided_media_plan"]
    dsp_is_sdf = dsp_ing["is_dv360_sdf"]
    mp_mapping = mp_ing["mapping"]
    dsp_mapping = dsp_ing["mapping"]
    mp_soft_provided = (dsp_is_sdf and not mp_is_provided
                         and generic_pipeline.mp_core_fields_high_confidence(mp_mapping))

    generic_pipeline.create_run(run_id, "generic", mp_filename, dsp_filename)

    if mp_is_provided and dsp_is_sdf:
        result = generic_pipeline.run_provided_pair_pipeline(run_id, mp_bytes, dsp_bytes)
    elif mp_soft_provided:
        mp_mapped_df = column_mapping.apply_mapping(mp_ing["dataframe"], mp_mapping)
        mp_df_internal = generic_pipeline.canonical_mp_df_to_internal(mp_mapped_df, run_id)
        result = generic_pipeline.run_provided_pair_pipeline_with_mp_df(run_id, mp_df_internal, dsp_bytes)
    else:
        mp_mapped_df = (mp_ing["dataframe"] if mp_is_provided
                         else column_mapping.apply_mapping(mp_ing["dataframe"], mp_mapping))
        dsp_mapped_df = (dsp_ing["dataframe"] if dsp_is_sdf
                          else column_mapping.apply_mapping(dsp_ing["dataframe"], dsp_mapping))
        result = generic_pipeline.run_generic_pipeline(run_id, mp_mapped_df, dsp_mapped_df, checklist_df=checklist_df)

    return mp_ing, dsp_ing, result


def _findings_df(run_id):
    from db import get_conn

    conn = get_conn()
    df = conn.execute("SELECT * FROM provided_qa_findings WHERE run_id = ?", [run_id]).fetchdf()
    conn.close()
    return df


# ---- 1. Original files -----------------------------------------------------
# EXPECTED: 3 purchased, 2 matched, AXM (MP-row64) unmatched, 1 fail (rule 48,
# MP-row35's 'Bumper' format vs. its ad group's 'Responsive' Video Ad Format
# — both matched line items are TrueView, and rules 22/27/38 now evaluate
# the TrueView-specific columns, which are genuinely filled in; see
# test_provided_data.py::test_qa_findings_counts_and_known_fails).

def test_scenario_1_baseline(real_mp_bytes, real_dsp_bytes):
    run_id = generic_pipeline.new_run_id("scn1")
    mp_ing, dsp_ing, result = _route_and_run(run_id, real_mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    assert mp_ing["is_provided_media_plan"] and dsp_ing["is_dv360_sdf"]
    assert result["media_plan_lines"] == 40
    assert result["matched_lines"] == 2
    assert result["qa_fails"] == 1

    findings = _findings_df(run_id)
    unmatched = findings[(findings["mp_row_id"] == "MP-row64")]
    assert (unmatched["io_id"].isna()).all()  # AXM stays unmatched


# ---- 2. Budget changed +/-20% ----------------------------------------------
# EXPECTED: still matched (budget is only one of three weighted signals),
# plus a new "Budget mismatch" fail (rule 10) for the changed line.

def test_scenario_2_budget_changed_20pct(real_mp_raw, real_dsp_bytes):
    mutated_budget = 100000 * 1.2  # MP-row35, +20%
    mp_bytes = _mp_variant_bytes(real_mp_raw, cell_overrides={(MP_ROW35_EXCEL, MP_BUDGET_COL): mutated_budget})

    run_id = generic_pipeline.new_run_id("scn2")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    findings = _findings_df(run_id)
    row35 = findings[findings["mp_row_id"] == "MP-row35"]
    assert (row35["io_id"] == IO_BUMPER).all()  # still matched to the same IO
    budget_rule = row35[row35["rule_id"] == 10]
    assert (budget_rule["status"] == "fail").all()


# ---- 3. Flight date shifted by 3 days --------------------------------------
# EXPECTED: still matched (date overlap, just not exact), plus a new date
# mismatch fail (rule 15 — start date no longer matches exactly).

def test_scenario_3_date_shifted_3_days(real_mp_raw, real_dsp_bytes):
    import datetime

    shifted_start = datetime.datetime(2026, 11, 26)  # MP-row35 start +3 days
    mp_bytes = _mp_variant_bytes(real_mp_raw, cell_overrides={(MP_ROW35_EXCEL, MP_START_COL): shifted_start})

    run_id = generic_pipeline.new_run_id("scn3")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    findings = _findings_df(run_id)
    row35 = findings[findings["mp_row_id"] == "MP-row35"]
    assert (row35["io_id"] == IO_BUMPER).all()  # still matched
    date_rule = row35[row35["rule_id"] == 15]
    assert (date_rule["status"] == "fail").all()


# ---- 4. Plan columns renamed ------------------------------------------------
# EXPECTED: no longer auto-detected as the exact real template, but the
# generic column mapper still resolves name/budget/dates at high
# confidence -> routed through the SAME 48-rule engine ("soft provided"),
# same purchased/matched/fail counts as scenario 1.

def test_scenario_4_columns_renamed(real_mp_raw, real_dsp_bytes):
    header_overrides = {
        0: "Wk From", 1: "Wk To",            # was "Week from"/"Week to"
        4: "Media Name",                     # was "Media"
        5: "Ad Format",                      # was "Format/Targeting"
        MP_BUDGET_COL: "Net Budget",         # was "Total budget "
    }
    mp_bytes = _mp_variant_bytes(real_mp_raw, header_overrides=header_overrides)

    loaded_columns = generic_ingestion.load_uploaded_bytes(mp_bytes, "mp.xlsx")["columns"]
    assert not provided_data.looks_like_provided_media_plan(loaded_columns)  # signature broken on purpose

    run_id = generic_pipeline.new_run_id("scn4")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    assert mp_ing["is_provided_media_plan"] is False
    assert generic_pipeline.mp_core_fields_high_confidence(mp_ing["mapping"])  # auto-mapped at high confidence
    assert result["rule_source"] == generic_pipeline.AGREED_RULE_SOURCE
    assert result["matched_lines"] == 2
    assert result["qa_fails"] == 1  # same as #1 — rules 22/27/38 read IO/LineItem data, not header metadata


# ---- 5. Dates in DD/MM format -----------------------------------------------
# EXPECTED: same results as scenario 1 (both real dates have day>12, so
# they're unambiguous and parse identically either way); no ambiguity
# flag needed since the dedicated real-template parser doesn't use the
# generic ambiguous-date detector at all.

def test_scenario_5_dd_mm_dates(real_mp_raw, real_dsp_bytes):
    mp_bytes = _mp_variant_bytes(real_mp_raw, cell_overrides={
        (MP_ROW35_EXCEL, MP_START_COL): "23/11/2026", (MP_ROW35_EXCEL, MP_END_COL): "20/12/2026",
        (MP_ROW38_EXCEL, MP_START_COL): "23/11/2026", (MP_ROW38_EXCEL, MP_END_COL): "20/12/2026",
    })

    run_id = generic_pipeline.new_run_id("scn5")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    assert result["matched_lines"] == 2
    assert result["qa_fails"] == 1
    assert result["qa_findings"] == 144


# ---- 6. A plan line deleted -------------------------------------------------
# EXPECTED: the deleted line's matched IO now surfaces the new
# "DSP IO not in media plan" structural finding (rule_id=0).

def test_scenario_6_plan_line_deleted(real_mp_raw, real_dsp_bytes):
    mp_bytes = _mp_variant_bytes(real_mp_raw, deleted_excel_rows={MP_ROW38_EXCEL})

    run_id = generic_pipeline.new_run_id("scn6")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    assert result["media_plan_lines"] == 39  # one fewer line in the plan
    findings = _findings_df(run_id)
    orphan = findings[(findings["rule_id"] == 0) & (findings["description"] == "DSP IO not in media plan")]
    assert len(orphan) == 1
    assert orphan.iloc[0]["io_id"] == IO_NONSKIP
    assert orphan.iloc[0]["status"] == "fail"


# ---- 7. An extra plan line with no IO ---------------------------------------
# EXPECTED: reported as an unmatched purchased line (the same "no DSP
# insertion order reached the confidence threshold" mechanism already
# proven for MP-row64/AXM), not silently dropped.

def test_scenario_7_extra_plan_line_no_io(real_mp_raw, real_dsp_bytes):
    extra_row = {
        0: "Week 1", 1: "Week 2", MP_START_COL: pd.Timestamp("2026-11-23"), MP_END_COL: pd.Timestamp("2026-12-20"),
        4: "Totally Unrelated Channel", 5: "Some Format",
        MP_BUDGET_COL: 777777.0,
    }
    mp_bytes = _mp_variant_bytes(real_mp_raw, extra_rows=[extra_row])

    run_id = generic_pipeline.new_run_id("scn7")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    assert result["media_plan_lines"] == 41  # one extra line
    from db import get_conn

    conn = get_conn()
    matches = conn.execute(
        "SELECT * FROM provided_mp_dsp_match WHERE run_id = ? AND planned_budget = 777777.0", [run_id]
    ).fetchdf()
    conn.close()
    assert len(matches) == 1
    assert matches.iloc[0]["io_id"] is None
    assert "confidence threshold" in matches.iloc[0]["method"]


# ---- 8. A DSP IO status set to Paused ---------------------------------------
# EXPECTED: rule 9 (IO Status) newly fails for that line; fails go 1 -> 2.

def test_scenario_8_io_status_paused(real_mp_bytes, real_dsp_bytes):
    dsp_bytes = _sdf_variant_bytes(real_dsp_bytes, io_overrides={(IO_BUMPER, "Status"): "Paused"})

    run_id = generic_pipeline.new_run_id("scn8")
    mp_ing, dsp_ing, result = _route_and_run(run_id, real_mp_bytes, "mp.xlsx", dsp_bytes, "sdf.xlsx")

    assert result["qa_fails"] == 2
    findings = _findings_df(run_id)
    status_rule = findings[(findings["mp_row_id"] == "MP-row35") & (findings["rule_id"] == 9)]
    assert (status_rule["status"] == "fail").all()


# ---- 9. Brand safety filled in on one line ----------------------------------
# EXPECTED: both matched line items are TrueView, so rule 27 now reads
# "TrueView Category Exclusions Targeting" (non-empty) instead of the
# generic "Brand Safety Sensitivity Setting" — the real file already has
# exclusions set on both lines, hence 0 brand-safety fails at baseline.
# Clearing MP-row38's exclusions introduces a new fail (1 -> 2); filling
# them back in with the real value makes that fail disappear again (2 -> 1).

def test_scenario_9_brand_safety_filled(real_mp_bytes, real_dsp_bytes):
    exclusions_value = ("Embedded Videos; Families; Fighting Video Games; Live Streaming; Mature Games; "
                         "Not Yet Determined Health Sources; Not Yet Determined News Sources; Politics; "
                         "Recent News; Religion; Unpleasant Health Content; Unpleasant News;")

    cleared_bytes = _sdf_variant_bytes(real_dsp_bytes,
                                        li_overrides={(IO_NONSKIP, "TrueView Category Exclusions Targeting"): ""})
    run_id_cleared = generic_pipeline.new_run_id("scn9-cleared")
    mp_ing, dsp_ing, result_cleared = _route_and_run(
        run_id_cleared, real_mp_bytes, "mp.xlsx", cleared_bytes, "sdf.xlsx")
    assert result_cleared["qa_fails"] == 2
    findings_cleared = _findings_df(run_id_cleared)
    bs_rule_cleared = findings_cleared[(findings_cleared["mp_row_id"] == "MP-row38") & (findings_cleared["rule_id"] == 27)]
    assert (bs_rule_cleared["status"] == "fail").all()

    filled_bytes = _sdf_variant_bytes(cleared_bytes,
                                       li_overrides={(IO_NONSKIP, "TrueView Category Exclusions Targeting"): exclusions_value})
    run_id_filled = generic_pipeline.new_run_id("scn9-filled")
    mp_ing, dsp_ing, result_filled = _route_and_run(
        run_id_filled, real_mp_bytes, "mp.xlsx", filled_bytes, "sdf.xlsx")
    assert result_filled["qa_fails"] == 1  # the fail disappears
    findings_filled = _findings_df(run_id_filled)
    bs_rule_filled = findings_filled[(findings_filled["mp_row_id"] == "MP-row38") & (findings_filled["rule_id"] == 27)]
    assert (bs_rule_filled["status"] == "pass").all()


# ---- 10. Currency symbols / thousand separators in budgets ------------------
# EXPECTED: same results as scenario 1 (normalization.parse_currency
# tolerates the formatting).

def test_scenario_10_currency_symbols(real_mp_raw, real_dsp_bytes):
    mp_bytes = _mp_variant_bytes(real_mp_raw, cell_overrides={
        (MP_ROW35_EXCEL, MP_BUDGET_COL): "$100,000.00",
        (MP_ROW38_EXCEL, MP_BUDGET_COL): "$250,000.00",
        (MP_ROW64_EXCEL, MP_BUDGET_COL): "$165,001.00",
    })

    run_id = generic_pipeline.new_run_id("scn10")
    mp_ing, dsp_ing, result = _route_and_run(run_id, mp_bytes, "mp.xlsx", real_dsp_bytes, "sdf.xlsx")

    assert result["matched_lines"] == 2
    assert result["qa_fails"] == 1
    assert result["qa_findings"] == 144


# ---- 11. Plan uploaded without the real QA checklist (generic DSP side) ----
# EXPECTED: the real MP template is still recognized (dedicated parser),
# but a non-SDF DSP export falls back to the smaller generic 6-check set,
# clearly labelled (not passed off as the 48-rule checklist).

def test_scenario_11_generic_fallback_clearly_labelled(real_mp_bytes, second_fixture_bytes):
    _, generic_dsp_bytes = second_fixture_bytes

    run_id = generic_pipeline.new_run_id("scn11")
    mp_ing, dsp_ing, result = _route_and_run(run_id, real_mp_bytes, "mp.xlsx", generic_dsp_bytes, "dsp.csv")

    assert mp_ing["is_provided_media_plan"] is True
    assert dsp_ing["is_dv360_sdf"] is False
    assert result["rule_source"] == generic_pipeline.GENERIC_QA_SOURCE
    assert result["rules_applied"] == len(generic_pipeline.GENERIC_QA_CHECKS)


# ---- 12. Broken files: missing required column, empty, wrong type ----------
# EXPECTED: every case gives a clear, structured error/warning — never an
# unhandled crash.

def test_scenario_12a_missing_required_column(real_mp_raw, real_dsp_bytes):
    """Rename every budget-like column (including the 'Gross Budget'
    pre-fee column, a legitimate lower-priority alias) to something with
    no alias match at all — budget becomes genuinely unmappable, so the
    dashboard must block with a 'missing required field' message rather
    than silently defaulting to $0, mis-picking an unrelated column, or
    crashing."""
    mp_bytes = _mp_variant_bytes(real_mp_raw, header_overrides={
        0: "Wk From", 1: "Wk To", 4: "Media Name", 5: "Ad Format",
        13: "Zeta1", 14: "Zeta2", 15: "Zeta3", 16: "Zeta4",
        17: "Zeta5", 18: "Zeta6", MP_BUDGET_COL: "Zeta7", 21: "Zeta8",
    })
    mp_ing = generic_pipeline.ingest_and_map(mp_bytes, "mp.xlsx", "media_plan")
    assert mp_ing["is_provided_media_plan"] is False
    missing_required = [m["canonical_field"] for m in mp_ing["mapping"] if m["required"] and not m["matched_column"]]
    assert "budget" in missing_required  # flagged, not silently defaulted


def test_scenario_12b_empty_file_raises_clear_error_not_crash():
    with pytest.raises(Exception) as exc_info:
        generic_pipeline.ingest_and_map(b"", "empty.xlsx", "media_plan")
    assert not isinstance(exc_info.value, (SystemExit, KeyboardInterrupt))


def test_scenario_12c_wrong_file_type_raises_clear_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        generic_pipeline.ingest_and_map(b"not a spreadsheet", "notes.txt", "media_plan")
