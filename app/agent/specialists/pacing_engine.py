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
from datetime import date

import pandas as pd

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


def load_pacing_doc_spend() -> pd.DataFrame:
    """Read real spend-to-date per Io Id from the pacing doc's 'Sweden' sheet
    — the only file with actual delivery numbers (the SDF export is config
    only). Budget/flight dates are NOT read from here; Phase 1's DSP match
    already established those from the SDF export, and they're identical.
    """
    path = os.path.join(PROVIDED_DIR, PACING_DOC_FILE)
    sheet = pd.read_excel(path, sheet_name="Sweden")
    sheet["IO ID"] = sheet["IO ID"].apply(lambda v: None if pd.isna(v) else str(int(v)))
    return sheet[["IO ID", "Flight Spend"]].rename(columns={"IO ID": "io_id", "Flight Spend": "spend_to_date"})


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


def run_pacing_check(run_id: str = "provided-files", io_df: pd.DataFrame | None = None) -> dict:
    """Entry point: reuse Phase 1's saved matches, compute live pacing, persist.

    io_df lets a caller outside the bundled-provided-files path (the generic
    pipeline, once it's confirmed an uploaded DSP export) pace against that
    uploaded export's own flight/budget data instead of silently re-reading
    provided_data's hardcoded bundled file."""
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
    rows = compute_pacing(matches, io_df)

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
