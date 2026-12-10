"""Generic pipeline, step 3: once a human confirms a column mapping, save it
as a reusable profile keyed by a fingerprint of the file's column set, so the
next upload of the same layout (e.g. next month's media plan from the same
client/template) skips the confirmation step entirely.
"""
import hashlib
import json


def fingerprint(columns: list[str]) -> str:
    """Stable hash of the column set alone (order-independent, case/space
    -insensitive) — the same template re-exported with reordered columns
    still matches."""
    normalized = sorted(str(c).strip().lower() for c in columns)
    return hashlib.sha256("|".join(normalized).encode()).hexdigest()[:16]


def save_profile(columns: list[str], file_type: str, mapping: list[dict], confirmed_by: str) -> str:
    from db import get_conn, init_schema

    init_schema()
    fp = fingerprint(columns)
    conn = get_conn()
    conn.execute("DELETE FROM mapping_profiles WHERE fingerprint = ? AND file_type = ?", [fp, file_type])
    conn.execute(
        "INSERT INTO mapping_profiles (fingerprint, file_type, mapping_json, confirmed_by) VALUES (?, ?, ?, ?)",
        [fp, file_type, json.dumps(mapping), confirmed_by],
    )
    conn.close()
    return fp


def load_profile(columns: list[str], file_type: str) -> list[dict] | None:
    from db import get_conn, init_schema

    init_schema()
    fp = fingerprint(columns)
    conn = get_conn()
    row = conn.execute(
        "SELECT mapping_json FROM mapping_profiles WHERE fingerprint = ? AND file_type = ?", [fp, file_type]
    ).fetchone()
    conn.close()
    return json.loads(row[0]) if row else None


def list_profiles() -> list[dict]:
    from db import get_conn, init_schema

    init_schema()
    conn = get_conn()
    rows = conn.execute(
        "SELECT fingerprint, file_type, confirmed_at, confirmed_by FROM mapping_profiles ORDER BY confirmed_at DESC"
    ).fetchdf().to_dict("records")
    conn.close()
    return rows
