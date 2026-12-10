"""Phase 2 (pacing half): apply the pacing doc's own formula and thresholds to
real DSP delivery vs the media plan's budget and flight dates, for every line
item Phase 1 actually matched. The formula and thresholds are read straight
out of Pacing Sheet_Test.xlsx's live Excel formulas/conditional formatting
(see PROJECT_BRIEF.md inspection) — nothing here is invented:

    Flight Duration = FlightEnd - FlightStart + 1
    Expected Pacing = MIN(1, (TODAY - FlightStart) / Duration)
    Actual Pacing   = SpendToDate / Budget
    Pacing Ratio    = Actual Pacing / Expected Pacing

    ratio > 0.90         -> "On pace"            (green in the pacing doc)
    0.85 <= ratio <= 0.90 -> "Caution — underpacing" (yellow)
    ratio < 0.85         -> "Underdelivering"      (red)

The pacing doc only defines underdelivery thresholds — there's no upper
bound for overspend in the source file, so spend spikes are an anomaly-
detection concern (synthetic_monitoring.py), not this deterministic engine.
"""
import os
import re
from datetime import date

import pandas as pd

from specialists import generic_ingestion
from specialists.provided_data import PROVIDED_DIR  # noqa: F401 — resolves bundled vs local-dev path

PACING_DOC_FILE = "Pacing Sheet_Test.xlsx"

PACING_FORMULA = (
    "Flight Duration = End - Start + 1; "
    "Expected Pacing = MIN(1, (Today - Start) / Duration); "
    "Actual Pacing = Spend / Budget; "
    "Pacing Ratio = Actual Pacing / Expected Pacing"
)
PACING_THRESHOLDS = "ratio > 0.90 On pace; 0.85-0.90 Caution; < 0.85 Underdelivering"
PACING_SOURCE = "Agreed rule: pacing doc (Pacing Sheet_Test.xlsx formula + conditional formatting thresholds)"


_PACING_SHEET_KEYWORDS = ("budget", "spend", "pacing")


def _pacing_header_score(header_cells) -> int:
    norm = [re.sub(r"[^a-z]", "", str(c).lower()) for c in header_cells if c is not None]
    return sum(1 for c in norm for kw in _PACING_SHEET_KEYWORDS if kw in c)


def _best_pacing_header(raw: pd.DataFrame, scan_rows: int = 10) -> tuple:
    best_row, best_score = 0, 0
    for i in range(min(scan_rows, len(raw))):
        score = _pacing_header_score(list(raw.iloc[i]))
        if score > best_score:
            best_row, best_score = i, score
    return best_row, best_score


def detect_pacing_sheet(sheets: dict) -> dict:
    """Pick which sheet of a workbook holds the pacing table. A sheet is
    only a candidate if it has a real header match AND at least one data
    row below it — the real pacing doc has an empty 'Austria' template
    sheet whose header repeats 'Pacing' many more times than the real
    'Sweden' data sheet, so keyword-hit count alone would wrongly pick it."""
    candidates = []
    for name, raw in sheets.items():
        if raw.empty:
            continue
        header_row, score = _best_pacing_header(raw)
        data_rows = len(raw) - header_row - 1
        if score > 0 and data_rows > 0:
            candidates.append((name, score, header_row, data_rows))
    candidates.sort(key=lambda t: (-t[1], -t[3]))
    if not candidates:
        return {"sheet": None, "header_row": None, "ambiguous": False, "candidates": []}
    top_score = candidates[0][1]
    tied = [c for c in candidates if c[1] == top_score]
    if len(tied) > 1:
        return {"sheet": None, "header_row": None, "ambiguous": True, "candidates": candidates}
    best = candidates[0]
    return {"sheet": best[0], "header_row": best[2], "ambiguous": False, "candidates": candidates}


def _io_id_str(v):
    if pd.isna(v):
        return None
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            return v
    return str(int(v)) if isinstance(v, float) else str(v)


def parse_pacing_doc_bytes(file_bytes: bytes, filename: str, sheet_name: str | None = None) -> dict:
    """Parse an uploaded (or bundled) pacing doc workbook into
    {io_id: spend_to_date}, the same shape load_pacing_doc_spend() produces
    from the bundled 'Sweden' sheet. If `sheet_name` is given, that sheet is
    used directly (the deterministic bundled-file path); otherwise the
    sheet is auto-detected by header keywords, falling back to a sheet
    picker (ambiguous) or a clear mismatch message."""
    sheets = generic_ingestion.load_all_sheets_raw(file_bytes, filename)
    sheets_available = [s for s in sheets if s is not None]
    empty = {"sheet_used": None, "sheets_available": sheets_available, "ambiguous": False,
             "candidates": [], "spend_by_io": {}}

    if sheet_name is not None:
        if sheet_name not in sheets:
            return {**empty, "status": "error", "error": f"Sheet {sheet_name!r} not found."}
        chosen = sheet_name
        header_row, score = _best_pacing_header(sheets[chosen])
        ambiguous, candidates = False, []
        if score == 0:
            return {**empty, "status": "mismatch", "sheet_used": chosen,
                    "error": "This sheet doesn't look like a pacing table (no Budget/Spend/Pacing columns)."}
    else:
        detection = detect_pacing_sheet(sheets)
        if not detection["candidates"] or detection["ambiguous"]:
            status = "ambiguous" if detection["ambiguous"] else "mismatch"
            return {**empty, "status": status, "ambiguous": detection["ambiguous"], "candidates": detection["candidates"],
                    "error": "Couldn't confidently detect which sheet holds the pacing table."}
        chosen, header_row = detection["sheet"], detection["header_row"]
        candidates, ambiguous = detection["candidates"], False

    raw = sheets[chosen]
    header_cells = [str(c).strip() if c is not None else "" for c in raw.iloc[header_row]]
    col_index = {c: i for i, c in enumerate(header_cells)}
    io_col = next((c for c in header_cells if c.lower() == "io id"), None)
    spend_col = next((c for c in header_cells if c.lower() == "flight spend"), None)
    if io_col is None or spend_col is None:
        return {**empty, "status": "mismatch", "sheet_used": chosen, "candidates": candidates,
                "error": "This sheet doesn't have the expected 'IO ID'/'Flight Spend' columns."}

    io_series = raw.iloc[header_row + 1:, col_index[io_col]]
    spend_series = raw.iloc[header_row + 1:, col_index[spend_col]]
    spend_by_io = {}
    for io_val, spend_val in zip(io_series, spend_series):
        io_id = _io_id_str(io_val)
        if io_id is None:
            continue
        spend_by_io[io_id] = None if pd.isna(spend_val) else float(spend_val)

    return {"status": "ok", "error": None, "sheet_used": chosen, "sheets_available": sheets_available,
            "ambiguous": ambiguous, "candidates": candidates, "spend_by_io": spend_by_io}


def load_pacing_doc_spend() -> pd.DataFrame:
    """Read real spend-to-date per Io Id from the pacing doc's 'Sweden' sheet
    — the only file with actual delivery numbers (the SDF export is config
    only). Budget/flight dates are NOT read from here; Phase 1's DSP match
    already established those from the SDF export, and they're identical.
    Uses the same parser (parse_pacing_doc_bytes) an uploaded replacement
    pacing doc goes through.
    """
    path = os.path.join(PROVIDED_DIR, PACING_DOC_FILE)
    with open(path, "rb") as f:
        result = parse_pacing_doc_bytes(f.read(), PACING_DOC_FILE, sheet_name="Sweden")
    spend_by_io = result["spend_by_io"]
    return pd.DataFrame({"io_id": list(spend_by_io.keys()), "spend_to_date": list(spend_by_io.values())})


def _status(ratio: float | None) -> str:
    if ratio is None:
        return "Can't check"
    if ratio > 0.90:
        return "On pace"
    if ratio >= 0.85:
        return "Caution — underpacing"
    return "Underdelivering"


def compute_pacing(matches: list[dict], io_df: pd.DataFrame, as_of: date | None = None,
                    spend_by_io: dict | None = None, source: str | None = None) -> list[dict]:
    """Compute live pacing for every Phase 1 match. Unmatched media plan
    lines are reported as "Can't check" (no DSP line item to pace), never
    silently dropped — same honesty convention as the QA engine.

    spend_by_io lets callers outside the real-provided-files path (e.g. the
    generic pipeline, which has no separate pacing doc) supply spend-to-date
    straight from their own canonical DSP export instead of the pacing doc.
    """
    as_of = as_of or date.today()
    source = source or PACING_SOURCE
    if spend_by_io is None:
        spend_df = load_pacing_doc_spend()
        spend_by_io = dict(zip(spend_df["io_id"], spend_df["spend_to_date"]))

    rows = []
    for m in matches:
        if m["planned_budget"] <= 0:
            continue  # not purchased — not a monitoring target
        io_id = m["io_id"]
        if io_id is None or (isinstance(io_id, float) and pd.isna(io_id)):
            rows.append({
                "mp_row_id": m["mp_row_id"], "io_id": None, "budget": m["planned_budget"],
                "flight_start": None, "flight_end": None, "duration_days": None,
                "spend_to_date": None, "expected_spend_to_date": None, "pacing_ratio": None,
                "status": "Can't check", "evidence": "No matched DSP insertion order (see Phase 1 QA)",
                "source": source, "formula": PACING_FORMULA, "thresholds": PACING_THRESHOLDS,
            })
            continue

        io_row = io_df[io_df["Io Id"] == io_id]
        if io_row.empty:
            continue
        io_row = io_row.iloc[0]
        budget = io_row["budget"]
        start, end = io_row["flight_start"], io_row["flight_end"]
        spend = spend_by_io.get(io_id)

        if spend is None or budget is None or start is None or end is None:
            rows.append({
                "mp_row_id": m["mp_row_id"], "io_id": io_id, "budget": budget,
                "flight_start": start, "flight_end": end, "duration_days": None,
                "spend_to_date": spend, "expected_spend_to_date": None, "pacing_ratio": None,
                "status": "Can't check", "evidence": "Missing budget, flight dates, or spend-to-date",
                "source": source, "formula": PACING_FORMULA, "thresholds": PACING_THRESHOLDS,
            })
            continue

        duration = (end - start).days + 1
        elapsed = (as_of - start).days
        expected_pct = max(0.0, min(1.0, elapsed / duration)) if duration > 0 else None
        actual_pct = spend / budget if budget else None
        if expected_pct and expected_pct > 0:
            ratio = actual_pct / expected_pct
            status = _status(ratio)
        elif expected_pct == 0:
            ratio, status = None, "Not started yet"
        else:
            ratio, status = None, "Can't check"

        rows.append({
            "mp_row_id": m["mp_row_id"], "io_id": io_id, "budget": budget,
            "flight_start": start, "flight_end": end, "duration_days": duration,
            "spend_to_date": spend, "expected_spend_to_date": (expected_pct * budget) if expected_pct is not None else None,
            "pacing_ratio": ratio, "status": status,
            "evidence": f"Pacing Sheet_Test.xlsx Sweden sheet, Io Id {io_id}, as of {as_of.isoformat()}",
            "source": source, "formula": PACING_FORMULA, "thresholds": PACING_THRESHOLDS,
        })
    return rows


def run_pacing_check(run_id: str = "provided-files", io_df: pd.DataFrame | None = None,
                      spend_by_io: dict | None = None) -> dict:
    """Entry point: reuse Phase 1's saved matches, compute live pacing, persist.

    io_df lets a caller outside the bundled-provided-files path (the generic
    pipeline, once it's confirmed an uploaded DSP export) pace against that
    uploaded export's own flight/budget data instead of silently re-reading
    provided_data's hardcoded bundled file.

    spend_by_io lets a caller substitute an uploaded pacing doc's spend
    figures (parsed via parse_pacing_doc_bytes) for the bundled pacing doc's
    'Sweden' sheet — None falls back to load_pacing_doc_spend()."""
    from db import get_conn, init_schema
    from specialists import provided_data

    init_schema()
    conn = get_conn()
    matches = conn.execute(
        "SELECT * FROM provided_mp_dsp_match WHERE run_id = ?", [run_id]
    ).fetchdf().to_dict("records")
    conn.close()

    if io_df is None:
        io_df = provided_data.load_dsp_export()["io"]
    rows = compute_pacing(matches, io_df, spend_by_io=spend_by_io)

    conn = get_conn()
    conn.execute("DELETE FROM pacing_results WHERE run_id = ?", [run_id])
    for r in rows:
        conn.execute(
            "INSERT INTO pacing_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [r["mp_row_id"], r["io_id"], r["budget"], r["flight_start"], r["flight_end"],
             r["duration_days"], r["spend_to_date"], r["expected_spend_to_date"], r["pacing_ratio"],
             r["status"], r["evidence"], r["source"], r["formula"], r["thresholds"], run_id],
        )
    conn.close()

    return {"status": "ok", "as_of": date.today().isoformat(), "pacing": rows,
            "formula": PACING_FORMULA, "thresholds": PACING_THRESHOLDS, "source": PACING_SOURCE}
