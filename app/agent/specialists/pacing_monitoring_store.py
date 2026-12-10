"""Persistence for the N11 pacing & monitoring agent's input/output,
keyed by run_id — lets the run_pacing/detect_monitoring_anomalies/
recommend_monitoring_actions orchestrator tools (agents.py) re-read the
Pacing & Monitoring tab's most recently uploaded/entered data without
needing the original file bytes again, the same "ingest once, tools read
the DB after" pattern qa_check_provided_files/run_full_review already
use. Also lets Copilot Chat ground answers in the same data
(grounded_chat.py)."""
import io
import json
from datetime import date

import pandas as pd

from db import get_conn


def _json_default(o):
    if isinstance(o, date):
        return o.isoformat()
    raise TypeError(f"not JSON serializable: {o!r}")


def save_input(run_id: str, setup_df: pd.DataFrame | None, performance_df: pd.DataFrame | None,
               as_of: date | None, manual_rows: list[dict] | None) -> None:
    conn = get_conn()
    conn.execute("DELETE FROM pacing_monitoring_input WHERE run_id = ?", [run_id])
    conn.execute(
        "INSERT INTO pacing_monitoring_input (run_id, setup_json, performance_json, as_of, manual_rows_json) "
        "VALUES (?, ?, ?, ?, ?)",
        [run_id,
         setup_df.to_json(orient="records", date_format="iso") if setup_df is not None else None,
         performance_df.to_json(orient="records", date_format="iso") if performance_df is not None else None,
         as_of.isoformat() if as_of else None,
         json.dumps(manual_rows or [], default=_json_default)],
    )
    conn.close()


def load_input(run_id: str) -> dict | None:
    conn = get_conn()
    row = conn.execute("SELECT * FROM pacing_monitoring_input WHERE run_id = ?", [run_id]).fetchdf()
    conn.close()
    if row.empty:
        return None
    r = row.iloc[0]
    setup_df = pd.read_json(io.StringIO(r["setup_json"]), orient="records") if r["setup_json"] else None
    performance_df = (pd.read_json(io.StringIO(r["performance_json"]), orient="records")
                       if r["performance_json"] else None)
    as_of = date.fromisoformat(r["as_of"]) if r["as_of"] else None
    manual_rows = json.loads(r["manual_rows_json"]) if r["manual_rows_json"] else []
    for mr in manual_rows:
        for field in ("start_date", "end_date"):
            if mr.get(field):
                mr[field] = date.fromisoformat(mr[field])
    return {"setup_df": setup_df, "performance_df": performance_df, "as_of": as_of, "manual_rows": manual_rows}


def save_output(run_id: str, kind: str, result) -> None:
    conn = get_conn()
    conn.execute("DELETE FROM pacing_monitoring_output WHERE run_id = ? AND kind = ?", [run_id, kind])
    conn.execute(
        "INSERT INTO pacing_monitoring_output (run_id, kind, result_json) VALUES (?, ?, ?)",
        [run_id, kind, json.dumps(result, default=_json_default)],
    )
    conn.close()


def load_output(run_id: str, kind: str):
    conn = get_conn()
    row = conn.execute(
        "SELECT result_json FROM pacing_monitoring_output WHERE run_id = ? AND kind = ?", [run_id, kind]
    ).fetchdf()
    conn.close()
    if row.empty:
        return None
    return json.loads(row.iloc[0]["result_json"])
