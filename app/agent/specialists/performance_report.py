"""DV360 summary performance report (optional upload, Pacing & Monitoring
tab, next to the agency pacing sheet): "Data" sheet with one row per
Insertion Order (Impressions/Clicks/Total Conversions/Revenue), a Total
row, and footer metadata (Report Time, Date Range, filters). Joins to the
pacing sheet's Setup rows by IO number + format — the two sides use
completely different naming for everything else (e.g. "ClientA_Xcat" vs
"Adidas_Sports") — computes eCPM-vs-goal/CTR/CPC/CPA KPIs, flags coverage
gaps either direction, and (only when the report is newer than the pacing
sheet) re-runs agency_pacing.compute_pacing_row — unmodified — with the
report's own spend and as-of date. No pacing formula, QA rule, or
detector is touched here; this is read/join/KPI logic only.
"""
import io
from datetime import date

import pandas as pd

from specialists import agency_pacing, normalization

REQUIRED_COLUMNS = ["Insertion Order", "Impressions", "Clicks", "Total Conversions", "Revenue (Adv Currency)"]

# More than this far over goal eCPM is a flag (concerning — paying more
# than the agreed rate); more than this far under is only a note (cheaper
# than goal is normally good news, not a problem to chase).
GOAL_FLAG_THRESHOLD = 0.10


def _clean(v):
    return None if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "" else v


def _split_io_key(io_name) -> tuple[str, str] | tuple[None, None]:
    """("125472", "Non-skip") out of a full IO name/Insertion Order string
    — the join key is the first all-digit underscore-delimited token (the
    IO number) plus the last token (the format/placement suffix), robust
    to the report and the pacing sheet naming everything else differently."""
    io_name = _clean(io_name)
    if io_name is None:
        return None, None
    parts = str(io_name).strip().split("_")
    io_number = next((p for p in parts if p.isdigit()), None)
    fmt = parts[-1] if parts else None
    if io_number is None or not fmt:
        return None, None
    return io_number, fmt


def join_key_str(io_number, fmt) -> str:
    return f"{io_number}+{fmt}"


def parse_raw_report_bytes(file_bytes: bytes, filename: str) -> dict:
    """Read the "Data" sheet (falls back to the first sheet if no sheet is
    literally named "Data"). Data rows run from row 2 until the first row
    with a blank Insertion Order — that's the Total row, and it also means
    everything below (the footer metadata) is never mistaken for data.
    Report Time / Date Range are read separately from the footer's labeled
    rows. Returns {rows, report_time, date_range_start, date_range_end,
    sheet_used}."""
    xl = pd.ExcelFile(io.BytesIO(file_bytes))
    sheet_name = "Data" if "Data" in xl.sheet_names else xl.sheet_names[0]
    raw = xl.parse(sheet_name=sheet_name, header=None)

    header = [str(c).strip() if pd.notna(c) else "" for c in raw.iloc[0]]

    data_dicts = []
    for _, r in raw.iloc[1:].iterrows():
        io_name = _clean(r.iloc[0])
        if io_name is None:
            break
        data_dicts.append(dict(zip(header, r.tolist())))

    report_time, date_start, date_end = None, None, None
    for _, r in raw.iterrows():
        label = _clean(r.iloc[0])
        if label is None:
            continue
        label = str(label).strip()
        if label == "Report Time:":
            report_time = _clean(r.iloc[1])
        elif label == "Date Range:":
            value = _clean(r.iloc[1])
            if value and " to " in str(value):
                start_raw, end_raw = str(value).split(" to ", 1)
                date_start = normalization.parse_date_ambiguous(start_raw.strip())["date"]
                date_end = normalization.parse_date_ambiguous(end_raw.strip())["date"]

    rows = []
    for r in data_dicts:
        io_full_name = str(r.get("Insertion Order", "")).strip()
        io_number, fmt = _split_io_key(io_full_name)
        rows.append({
            "io_full_name": io_full_name, "io_number": io_number, "format": fmt,
            "join_key": join_key_str(io_number, fmt) if io_number else None,
            "currency": _clean(r.get("Advertiser Currency")),
            "goal_type": _clean(r.get("Current Insertion Order Goal Type")),
            "goal_value": normalization.parse_currency(r.get("Current Insertion Order Goal Value"))["amount"],
            "impressions": normalization.parse_currency(r.get("Impressions"))["amount"],
            "clicks": normalization.parse_currency(r.get("Clicks"))["amount"],
            "conversions": normalization.parse_currency(r.get("Total Conversions"))["amount"],
            "spend": normalization.parse_currency(r.get("Revenue (Adv Currency)"))["amount"],
            "ecpm": normalization.parse_currency(r.get("Revenue eCPM (Adv Currency)"))["amount"],
        })

    return {
        "rows": rows, "report_time": report_time,
        "date_range_start": date_start, "date_range_end": date_end,
        "sheet_used": sheet_name,
    }


def compute_kpis(report_rows: list[dict]) -> list[dict]:
    """Per-IO eCPM-vs-goal, CTR, CPC, CPA — and a "view-through
    conversions" note (never an anomaly) when conversions exceed clicks."""
    out = []
    for r in report_rows:
        row = dict(r)
        impressions, clicks, conversions, spend = r.get("impressions"), r.get("clicks"), r.get("conversions"), r.get("spend")

        row["ctr_pct"] = round(clicks / impressions * 100, 3) if impressions else None
        row["cpc"] = round(spend / clicks, 2) if clicks and spend is not None else None
        row["cpa"] = round(spend / conversions, 1) if conversions and spend is not None else None

        ecpm = r.get("ecpm")
        if ecpm is None and impressions and spend is not None:
            ecpm = spend / impressions * 1000
        row["ecpm"] = round(ecpm, 2) if ecpm is not None else None

        goal_value = r.get("goal_value")
        if ecpm is not None and goal_value:
            pct_vs_goal = (ecpm / goal_value) - 1
            row["ecpm_vs_goal_pct"] = round(pct_vs_goal * 100, 1)
            if pct_vs_goal > GOAL_FLAG_THRESHOLD:
                row["ecpm_status"] = f"Over goal by {row['ecpm_vs_goal_pct']}% (flag)"
            elif pct_vs_goal < -GOAL_FLAG_THRESHOLD:
                row["ecpm_status"] = f"Under goal by {abs(row['ecpm_vs_goal_pct'])}% (note)"
            else:
                row["ecpm_status"] = "Within goal"
        else:
            row["ecpm_vs_goal_pct"] = None
            row["ecpm_status"] = None

        row["view_through_note"] = bool(
            conversions is not None and clicks is not None and conversions > clicks
        )
        out.append(row)
    return out


def join_with_pacing_setup(report_rows: list[dict], setup_rows: list[dict]) -> dict:
    """setup_rows: agency_pacing.normalize_setup()'s output (each row needs
    an "io_name" — the pacing sheet's own IO Name column). Matches by IO
    number + format since the two sides' names otherwise differ entirely.
    Returns {"matched": [...], "missing_from_report": [...],
    "missing_from_pacing": [...]} — a matched entry carries the join key
    actually used plus both sides' rows."""
    pacing_by_key = {}
    for s in setup_rows:
        key = _split_io_key(s.get("io_name"))
        if key[0]:
            pacing_by_key[key] = s

    report_by_key = {}
    for r in report_rows:
        if r.get("io_number"):
            report_by_key[(r["io_number"], r["format"])] = r

    matched = [
        {"join_key": join_key_str(*key), "setup": s, "report": report_by_key[key]}
        for key, s in pacing_by_key.items() if key in report_by_key
    ]
    missing_from_report = [
        {"join_key": join_key_str(*key), "setup": s}
        for key, s in pacing_by_key.items() if key not in report_by_key
    ]
    missing_from_pacing = [
        {"join_key": join_key_str(*key), "report": r}
        for key, r in report_by_key.items() if key not in pacing_by_key
    ]
    return {"matched": matched, "missing_from_report": missing_from_report, "missing_from_pacing": missing_from_pacing}


def pacing_with_report_spend(setup_row: dict, report_row: dict, report_as_of: date) -> dict:
    """Re-runs the existing, unmodified agency_pacing.compute_pacing_row
    with the report's own spend as of the report's own end date — call
    this only when the report's date is newer than the pacing sheet's
    as-of (the caller decides that; this function just computes)."""
    return agency_pacing.compute_pacing_row(
        setup_row["account"], setup_row.get("platform"), setup_row.get("market"), setup_row.get("brand"),
        setup_row["start_date"], setup_row["end_date"], setup_row["total_budget"],
        account_spend=agency_pacing.normalize_spend(None), as_of=report_as_of,
        manual_spend_till_date=report_row["spend"], io_id=setup_row.get("io_id"),
    )
