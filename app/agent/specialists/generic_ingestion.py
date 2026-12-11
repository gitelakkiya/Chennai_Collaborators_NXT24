"""Generic pipeline, step 1: load ANY media plan / DSP export file — CSV or
XLSX (any sheet), with a metadata header block above the real header row,
blank rows, and a totals/footer block below the data — and return a clean
DataFrame with the real header row detected automatically.

This is deliberately separate from provided_data.load_media_plan(), which
hardcodes this one client's exact sheet name, header row index, and column
names. Nothing here assumes a specific layout.
"""
import io
import os
import re

import pandas as pd

MAX_HEADER_SCAN_ROWS = 30


def _score_header_row(raw: pd.DataFrame, i: int) -> float:
    """Higher is more header-like: many non-null cells, mostly distinct
    (headers don't repeat values), and the rows right below it are
    reasonably full (a real header sits directly above real data, not above
    another blank/sparse row)."""
    row = raw.iloc[i]
    non_null = row.notna().sum()
    if non_null < 2:
        return -1.0
    non_null_vals = row.dropna()
    distinct_ratio = len(set(non_null_vals.astype(str))) / max(1, non_null)

    # Header cells are almost always text labels; data rows usually mix in
    # numbers (budgets, ids, dates) — this is the strongest signal telling a
    # header row apart from a same-shaped, equally "full" data row.
    def _is_numeric_like(v) -> bool:
        s = str(v).strip()
        return bool(re.match(r"^-?[\d.,/€$£¥%\s]+$", s)) and any(c.isdigit() for c in s)

    text_ratio = sum(1 for v in non_null_vals if not _is_numeric_like(v)) / max(1, non_null)

    lookahead = raw.iloc[i + 1: i + 6]
    if lookahead.empty:
        fullness = 0.0
    else:
        fullness = (lookahead.notna().sum(axis=1) / max(1, raw.shape[1])).mean()

    return non_null * 0.4 + distinct_ratio * 3.0 + fullness * 4.0 + text_ratio * 5.0


def detect_header_row(raw: pd.DataFrame) -> int:
    scan_to = min(MAX_HEADER_SCAN_ROWS, len(raw))
    scores = [(_score_header_row(raw, i), i) for i in range(scan_to)]
    # Prefer the earliest row among ties (a header always precedes its data).
    scores.sort(key=lambda t: (-t[0], t[1]))
    return scores[0][1] if scores else 0


def _header_text(c) -> str:
    """A header cell is only ever a text label. A non-text value sitting in
    the header row (e.g. a live =TODAY() formula cell, read back as its
    cached datetime) is noise, not a column name — ignored here rather than
    stringified into a bogus "column"."""
    return str(c).strip() if isinstance(c, str) and c.strip() else ""


def _merge_multirow_header(raw: pd.DataFrame, header_row: int) -> list[str]:
    """If the row immediately above the detected header looks like a partial
    group header (fewer non-null cells than the header row itself, e.g.
    merged cells spanning several columns), forward-fill it across columns
    and prefix it onto the header below — "Budget" + "Amount" -> "Budget
    Amount". Otherwise just use the header row as-is."""
    header = raw.iloc[header_row]
    if header_row == 0:
        return [_header_text(c) or f"col_{i}" for i, c in enumerate(header)]

    above = raw.iloc[header_row - 1]
    if above.notna().sum() == 0 or above.notna().sum() >= header.notna().sum():
        return [_header_text(c) or f"col_{i}" for i, c in enumerate(header)]

    above_filled = above.ffill()
    cols = []
    for i, c in enumerate(header):
        base = _header_text(c)
        prefix = _header_text(above_filled.iloc[i])
        combined = f"{prefix} {base}".strip() if prefix and prefix != base else (base or f"col_{i}")
        cols.append(combined or f"col_{i}")
    return cols


def _trim_to_data(body: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are entirely blank, truncate at the first blank *run*
    that isn't followed by more data within a few rows (treated as the end
    of the real table — anything after a real gap is footer/notes), and
    drop any remaining row with fewer than 2 populated cells (typical of a
    'Total' footer row that only fills one or two columns).

    A single blank row directly below the header is a common spacer, not
    the end of the table — truncating on it unconditionally would discard
    every real data row. Only treat a blank row as the end if nothing
    resembling data follows it within the next few rows."""
    blank_mask = body.isna().all(axis=1)
    cutoff = None
    for idx in blank_mask[blank_mask].index:
        pos = body.index.get_loc(idx)
        lookahead = body.iloc[pos + 1: pos + 4]
        # A real data row has several populated cells; require more than the
        # 2-cell floor a 'Total' footer row typically has, so a footer right
        # after the blank gap still ends the table (matching the >= 2 filter
        # below), while a genuine data row further down does not.
        if lookahead.empty or (lookahead.notna().sum(axis=1) < 3).all():
            cutoff = idx
            break
    if cutoff is not None:
        body = body.loc[:cutoff].iloc[:-1]
    body = body[body.notna().sum(axis=1) >= 2]
    return body.reset_index(drop=True)


def load_tabular_file(file_like, filename: str, sheet_name: str | None = None) -> dict:
    """Load a CSV or XLSX file (any sheet), auto-detecting the header row and
    trimming metadata/footer noise. Returns {dataframe, sheet_used, sheets,
    header_row, columns, row_count} so the caller/UI can show exactly what
    was detected before anything is treated as ground truth.

    file_like: a path, or a file-like object (e.g. Streamlit's UploadedFile).
    """
    ext = os.path.splitext(filename)[1].lower()
    sheets_available = [None]

    if ext in (".xlsx", ".xls", ".xlsm"):
        xl = pd.ExcelFile(file_like)
        sheets_available = xl.sheet_names
        candidates = [sheet_name] if sheet_name else sheets_available
        best = None
        for sn in candidates:
            raw = xl.parse(sheet_name=sn, header=None)
            if raw.empty:
                continue
            header_row = detect_header_row(raw)
            score = _score_header_row(raw, header_row)
            if best is None or score > best[0]:
                best = (score, sn, raw, header_row)
        if best is None:
            raise ValueError(f"No readable sheet found in {filename}")
        _, sheet_used, raw, header_row = best
    elif ext == ".csv":
        raw = pd.read_csv(file_like, header=None)
        sheet_used = None
        header_row = detect_header_row(raw)
    else:
        raise ValueError(f"Unsupported file type: {ext or '(none)'} — expected .csv, .xlsx, .xls, or .xlsm")

    cols = _merge_multirow_header(raw, header_row)
    body = raw.iloc[header_row + 1:].copy()
    body.columns = cols
    body = _trim_to_data(body)

    return {
        "dataframe": body,
        "sheet_used": sheet_used,
        "sheets_available": sheets_available,
        "header_row": header_row,
        "columns": list(body.columns),
        "row_count": len(body),
        "filename": filename,
    }


def load_uploaded_bytes(raw_bytes: bytes, filename: str, sheet_name: str | None = None) -> dict:
    """Same as load_tabular_file, for an in-memory upload (Streamlit gives
    bytes via .getvalue(), not a reusable file handle)."""
    return load_tabular_file(io.BytesIO(raw_bytes), filename, sheet_name=sheet_name)


def load_all_sheets_raw(file_bytes: bytes, filename: str) -> dict:
    """Load every sheet of a csv/xlsx/xls/xlsm file as a raw (header=None)
    DataFrame, keyed by sheet name (a CSV has a single sheet, keyed None).
    Used by sheet-auto-detection logic that needs to score multiple sheets
    against each other before picking one — the header row isn't assumed
    to be row 0."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".csv":
        return {None: pd.read_csv(io.BytesIO(file_bytes), header=None)}
    if ext in (".xlsx", ".xls", ".xlsm"):
        xl = pd.ExcelFile(io.BytesIO(file_bytes))
        return {name: xl.parse(sheet_name=name, header=None) for name in xl.sheet_names}
    raise ValueError(f"Unsupported file type: {ext or '(none)'} — expected .csv, .xlsx, .xls, or .xlsm")
