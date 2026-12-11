"""Autonomous agency pacing tracker — independent of the QA pipeline's own
media-plan/DSP matching. Reproduces the agency tracker's own pacing formula
deterministically (no LLM anywhere in these calculations): one Setup row
per account+platform (flight dates, budget, market) joined against daily
Spend rows (one per account+platform+day) on Account name AND Platform.

Data-source interface: anything that hands compute_pacing_table() a
(setup_df, spend_df) pair of canonical DataFrames can drive this — today
that's ExcelPacingSource (an Excel/CSV upload, one workbook or two files),
tomorrow it could be an API connector. The calculation functions below
never touch a file or a byte; they only see the three canonical
DataFrames load_pacing_source() returns.
"""
import io
import os
from datetime import date, datetime, timedelta

import pandas as pd

from specialists import column_mapping, generic_ingestion, normalization

PACING_SOURCE = "Agency tracker pacing formula (deterministic, independent of the QA media-plan match)"

# ---- Data-source interface ---------------------------------------------

class PacingDataSource:
    """Interface: load() -> {"setup": ingest_dict|None, "spend": ingest_dict|None,
    "tracker": ingest_dict|None}, where each ingest_dict is generic_ingestion's
    {"dataframe", "columns", "sheet_used", "sheets_available", ...} shape.
    An API-backed connector implements the same load() contract and can
    replace ExcelPacingSource without changing any calculation code."""

    def load(self) -> dict:
        raise NotImplementedError


class ExcelPacingSource(PacingDataSource):
    """Excel/CSV upload: Setup + Performance (+ optional pre-calculated
    Tracker sheet used for validation, + optional Incidents/Labels sheet
    used for evaluation) can be any number of sheets in one workbook or
    spread across two files. Each sheet's role is auto-detected from its
    header row — never from sheet name or file order — so "N sheets, any
    order, either file" all work the same way."""

    def __init__(self, primary_bytes: bytes, primary_filename: str,
                 secondary_bytes: bytes | None = None, secondary_filename: str | None = None):
        self.primary_bytes, self.primary_filename = primary_bytes, primary_filename
        self.secondary_bytes, self.secondary_filename = secondary_bytes, secondary_filename

    def load(self) -> dict:
        classified = _classify_all_sheets(self.primary_bytes, self.primary_filename)
        if self.secondary_bytes is not None:
            other = _classify_all_sheets(self.secondary_bytes, self.secondary_filename)
            for role in ("setup", "spend", "tracker", "incidents"):
                classified[role] = classified[role] or other[role]
        return classified


def _classify_sheet_role(columns: list) -> str | None:
    norm = [column_mapping._normalize(c) for c in columns]
    has = lambda kw: any(kw in c for c in norm)
    tracker_markers = sum(has(m) for m in (
        "pacing", "forecast", "till date", "days passed", "budget difference"))
    if tracker_markers >= 2:
        return "tracker"
    if has("anomaly") or (has("label") and (has("type") or has("date"))) or has("incident"):
        return "incidents"
    if has("budget") and (has("start") or has("end")):
        return "setup"
    if has("cost") and (has("day") or has("date")):
        return "spend"
    return None


def _classify_all_sheets(file_bytes: bytes, filename: str) -> dict:
    sheet_names = list(generic_ingestion.load_all_sheets_raw(file_bytes, filename).keys())
    classified = {"setup": None, "spend": None, "tracker": None, "incidents": None}
    for name in sheet_names:
        ing = generic_ingestion.load_uploaded_bytes(file_bytes, filename, sheet_name=name)
        # An empty sheet (header row only, no data) is never a usable
        # tracker/setup/spend source regardless of its shape or sheet
        # order — skip it outright so a genuinely empty sheet never wins a
        # role over a real one just by appearing earlier in the workbook.
        if ing["row_count"] == 0:
            continue
        role = _classify_sheet_role(ing["columns"])
        if role and classified[role] is None:
            classified[role] = ing
    return classified


def detect_report_date_from_header(file_bytes: bytes, filename: str, sheet_name: str | None = None) -> date | None:
    """If the sheet's header row holds a live =TODAY() formula cell, return
    its cached value minus one day — the file's own "report as of"
    reporting date (per the ask: Date shown = TODAY() - 1). Scans every
    sheet when sheet_name is None (used before a Setup sheet is identified,
    e.g. to default the dashboard's "as of" picker as soon as a file is
    uploaded). Returns None for non-xlsx files, or when no such cell exists
    — never raises, since this is a convenience default, not a requirement."""
    if os.path.splitext(filename)[1].lower() not in (".xlsx", ".xlsm"):
        return None
    import openpyxl

    try:
        wb_formulas = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=False)
        wb_values = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True)
    except Exception:
        return None

    sheet_names = [sheet_name] if sheet_name else wb_formulas.sheetnames
    for name in sheet_names:
        if name not in wb_formulas.sheetnames:
            continue
        ws_f, ws_v = wb_formulas[name], wb_values[name]
        if ws_f.max_row < 1:
            continue
        for cell_f, cell_v in zip(ws_f[1], ws_v[1]):
            if isinstance(cell_f.value, str) and "TODAY(" in cell_f.value.upper():
                val = cell_v.value
                if isinstance(val, datetime):
                    return val.date() - timedelta(days=1)
                if isinstance(val, date):
                    return val - timedelta(days=1)
    return None


def map_setup(ing: dict) -> tuple[list[dict], pd.DataFrame | None]:
    """Column-map a detected Setup sheet. Returns (mapping, canonical_df);
    canonical_df is None if required fields are still unmapped (caller must
    show the mapping editor for confirmation). start_date/end_date are
    allowed to stay unmapped here if a single date_range column was found
    instead — normalize_setup splits it — so a mapping editor isn't forced
    on a file that legitimately has one combined dates column."""
    if ing is None:
        return [], None
    mapping = column_mapping.map_columns(ing["dataframe"], "pacing_setup")
    by_field = {m["canonical_field"]: m for m in mapping}
    has_range = bool(by_field.get("date_range", {}).get("matched_column"))
    missing_required = [
        m["canonical_field"] for m in mapping
        if m["required"] and not m["matched_column"]
        and not (has_range and m["canonical_field"] in ("start_date", "end_date"))
    ]
    if missing_required:
        return mapping, None
    return mapping, column_mapping.apply_mapping(ing["dataframe"], mapping)


def map_spend(ing: dict) -> tuple[list[dict], pd.DataFrame | None]:
    if ing is None:
        return [], None
    mapping = column_mapping.map_columns(ing["dataframe"], "pacing_spend")
    missing_required = [m["canonical_field"] for m in mapping if m["required"] and not m["matched_column"]]
    if missing_required:
        return mapping, None
    return mapping, column_mapping.apply_mapping(ing["dataframe"], mapping)


def map_incidents(ing: dict) -> tuple[list[dict], pd.DataFrame | None]:
    """Column-map a detected Incidents/Labels sheet (used only to evaluate
    the deterministic anomaly detectors against a known-answer replay —
    never fed into the detectors themselves)."""
    if ing is None:
        return [], None
    mapping = column_mapping.map_columns(ing["dataframe"], "pacing_incidents")
    missing_required = [m["canonical_field"] for m in mapping if m["required"] and not m["matched_column"]]
    if missing_required:
        return mapping, None
    return mapping, column_mapping.apply_mapping(ing["dataframe"], mapping)


def _clean_key(v) -> str:
    return str(v).strip().lower() if v is not None and pd.notna(v) else ""


# Required per row (section 1 of the ask): everything else (Platform, Market,
# Brand, daily spend, a tracker sheet) is optional and must never fail the
# whole table — a row missing one of these is listed separately as
# "Skipped - missing <field>" rather than crashing or being silently dropped.
REQUIRED_SETUP_FIELDS = [
    ("account", "campaign/account name"), ("start_date", "start date"),
    ("end_date", "end date"), ("total_budget", "total budget"),
]


def _missing_required_field(s: dict) -> tuple[str, str] | None:
    """Returns (field_key, label) for the first required field that's truly
    empty — never for one that merely failed to parse (that's a parse
    failure, surfaced with the raw value, not a "missing" skip)."""
    for field, label in REQUIRED_SETUP_FIELDS:
        val = s.get(field)
        if val is None or (isinstance(val, str) and not val.strip()):
            return field, label
    if s["total_budget"] == 0:
        return "total_budget", "total budget — budget is zero"
    return None


def _opt(v):
    """Optional-field cleanup: '' / NaN / None -> None, everything else
    passed through as-is (never a silent 0 or empty string standing in for
    "not provided")."""
    if v is None:
        return None
    if isinstance(v, float) and pd.isna(v):
        return None
    if isinstance(v, str) and not v.strip():
        return None
    return v


def normalize_setup(setup_df: pd.DataFrame | None) -> list[dict]:
    """Parse the mapped Setup DataFrame's raw cells into clean rows:
    {account, io_id, platform, market, brand, start_date, end_date,
    total_budget, target_cpa, target_ctr} (dates/currency parsed via
    normalization.py; missing/unparseable -> None, never silently
    defaulted). Everything but account/start/end/budget is optional and
    defaults to None when the column wasn't mapped at all. If start/end
    didn't parse from their own columns but a single date_range column
    exists ("01/12/2026 - 31/12/2026", "1-31 Dec 2026"), split it and fill
    in whichever side is still missing. The original raw cell value is
    kept (start_date_raw/end_date_raw) so a row that still can't be parsed
    shows what was actually in the file, not just "missing"."""
    if setup_df is None or setup_df.empty:
        return []
    has_range_col = "date_range" in setup_df.columns
    rows = []
    for _, r in setup_df.iterrows():
        start_raw = r.get("start_date")
        end_raw = r.get("end_date")
        # Pacing-specific type guard: a bare number mapped to a date field is
        # never trusted as an Excel date serial here (unlike
        # normalization.parse_date_ambiguous's general-purpose serial
        # handling, used as-is by other pipelines) — a plain "start_date
        # column full of numbers" is far more likely a mis-mapped column
        # (e.g. an ID) than a genuine serial-stored date, so it's left
        # unparsed and surfaces as "Skipped - could not parse" with the raw
        # number shown, rather than silently becoming a date.
        start = None if isinstance(start_raw, (int, float)) and not isinstance(start_raw, bool) \
            else normalization.parse_date_ambiguous(start_raw)["date"]
        end = None if isinstance(end_raw, (int, float)) and not isinstance(end_raw, bool) \
            else normalization.parse_date_ambiguous(end_raw)["date"]
        if (start is None or end is None) and has_range_col and pd.notna(r.get("date_range")):
            split = normalization.parse_date_range(r.get("date_range"))
            start = start or split["start"]
            end = end or split["end"]
            if start_raw is None or (isinstance(start_raw, float) and pd.isna(start_raw)):
                start_raw = r.get("date_range")
            if end_raw is None or (isinstance(end_raw, float) and pd.isna(end_raw)):
                end_raw = r.get("date_range")
        budget = normalization.parse_currency(r.get("total_budget"))["amount"]
        # A cumulative spend-to-date figure living on the Setup sheet itself
        # (a "snapshot" file, with no separate daily Spend upload) — used by
        # compute_pacing_table as a fallback manual_spend_till_date only when
        # no daily Spend-sheet rows matched this account, so a genuine daily
        # Spend sheet (when one exists) is never shadowed by a stale snapshot.
        spend_to_date = (normalization.parse_currency(r.get("spend_to_date"))["amount"]
                         if "spend_to_date" in setup_df.columns else None)
        rows.append({
            "account": r.get("account"), "io_id": _opt(r.get("io_id")), "io_name": _opt(r.get("io_name")),
            "platform": _opt(r.get("platform")), "market": _opt(r.get("market")), "brand": _opt(r.get("brand")),
            "start_date": start, "end_date": end, "total_budget": budget,
            "target_cpa": normalization.parse_currency(r.get("target_cpa"))["amount"],
            "target_ctr": normalization.parse_percentage(r.get("target_ctr")),
            "start_date_raw": start_raw, "end_date_raw": end_raw, "total_budget_raw": r.get("total_budget"),
            "source": "Uploaded", "manual_spend_till_date": None, "manual_daily_spend": None,
            "spend_to_date": spend_to_date,
        })
    return rows


def _join_key(row: dict) -> tuple[str, str]:
    """('id', io_id) when the row carries a stable ID, else ('name',
    account+platform) — used consistently across Setup/Performance/Labels
    so the three sheets join the same way regardless of source."""
    io_id = _clean_key(row.get("io_id"))
    if io_id:
        return ("id", io_id)
    return ("name", f"{_clean_key(row.get('account'))}|{_clean_key(row.get('platform'))}")


def validate_manual_rows(manual_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Validate+normalize raw manual-entry rows from the dashboard's
    st.data_editor (keys: account/Campaign, start_date/Start Date,
    end_date/End Date, total_budget/Total Budget, platform/Platform,
    spend_till_date/Spend till date, daily_spend/Daily Spend). Returns
    (valid_normalized_rows, errors) — errors is
    [{"row_index", "account", "errors": [...]}] for any row that fails
    validation (end before start, budget <= 0, a required field blank);
    a row with errors is never silently accepted or silently dropped."""
    def _get(r, *keys):
        for k in keys:
            if r.get(k) not in (None, ""):
                return r.get(k)
        return None

    valid, errors = [], []
    for i, r in enumerate(manual_rows):
        row_errors = []
        account = _get(r, "account", "Campaign")
        start = normalization.parse_date_ambiguous(_get(r, "start_date", "Start Date"))["date"]
        end = normalization.parse_date_ambiguous(_get(r, "end_date", "End Date"))["date"]
        budget = normalization.parse_currency(_get(r, "total_budget", "Total Budget"))["amount"]

        if not account or not str(account).strip():
            row_errors.append("Campaign is required")
        if start is None:
            row_errors.append("Start Date is required")
        if end is None:
            row_errors.append("End Date is required")
        if start is not None and end is not None and end < start:
            row_errors.append("End Date must be on or after Start Date")
        if budget is None:
            row_errors.append("Total Budget is required")
        elif budget <= 0:
            row_errors.append("Total Budget must be greater than 0")

        if row_errors:
            errors.append({"row_index": i, "account": account, "errors": row_errors})
            continue

        valid.append({
            "account": account, "platform": _get(r, "platform", "Platform"),
            "market": _get(r, "market", "Market"), "brand": _get(r, "brand", "Brand"),
            "start_date": start, "end_date": end, "total_budget": budget,
            "manual_spend_till_date": normalization.parse_currency(_get(r, "spend_till_date", "Spend till date"))["amount"],
            "manual_daily_spend": normalization.parse_currency(_get(r, "daily_spend", "Daily Spend"))["amount"],
            "source": "Manual",
        })
    return valid, errors


def merge_manual_rows(uploaded_rows: list[dict], manual_rows: list[dict]) -> list[dict]:
    """Merge normalized manual rows into normalized uploaded Setup rows —
    manual wins on a duplicate (account, platform) key, so correcting a
    row's budget/dates by hand overrides the uploaded version rather than
    appending a second one."""
    by_key = {_join_key(r): r for r in uploaded_rows}
    for m in manual_rows:
        by_key[_join_key(m)] = m
    return list(by_key.values())


def normalize_spend(spend_df: pd.DataFrame | None) -> pd.DataFrame:
    """Parse the mapped Spend/Performance DataFrame's raw cells into clean
    rows with a real date and float cost/impressions/clicks/conversions
    columns, dropping rows with an unparseable day (never silently zeroed
    into the totals). A missing Spend sheet entirely (optional per the
    ask) returns an empty frame with the right columns, never an error."""
    cols = ["market", "day", "account", "io_id", "cost", "platform", "impressions", "clicks", "conversions"]
    if spend_df is None or spend_df.empty:
        return pd.DataFrame(columns=cols)
    out = spend_df.copy()
    out["day"] = out["day"].apply(lambda v: normalization.parse_date_ambiguous(v)["date"])
    out["cost"] = out["cost"].apply(lambda v: normalization.parse_currency(v)["amount"])
    for c in ("impressions", "clicks", "conversions"):
        if c in out.columns:
            out[c] = out[c].apply(lambda v: normalization.parse_currency(v)["amount"])
    out = out[out["day"].notna()]
    for c in cols:
        if c not in out.columns:
            out[c] = None
    return out


# ---- Core calculation ----------------------------------------------------

def _spend_for(spend_df: pd.DataFrame, account: str, platform: str | None, io_id: str | None = None) -> pd.DataFrame:
    """Match Performance rows to a Setup row. Prefers the stable ID when
    both sides carry one and the Performance sheet actually has ID data;
    otherwise falls back to account name, and on platform too only when
    both sides actually carry usable platform data — Platform is optional,
    so a Setup row (or an entire Performance sheet) without it matches on
    campaign/account name alone rather than matching nothing at all."""
    if spend_df.empty:
        return spend_df
    spend_has_id = "io_id" in spend_df.columns and spend_df["io_id"].notna().any()
    if io_id and spend_has_id:
        return spend_df[spend_df["io_id"].apply(_clean_key) == _clean_key(io_id)]
    mask = spend_df["account"].apply(_clean_key) == _clean_key(account)
    spend_has_platform = "platform" in spend_df.columns and spend_df["platform"].notna().any()
    if platform and spend_has_platform:
        mask &= spend_df["platform"].apply(_clean_key) == _clean_key(platform)
    return spend_df[mask]


def _flight_status(as_of: date, start_date: date, end_date: date) -> str:
    if as_of < start_date:
        return "Not started"
    if as_of > end_date:
        return "Ended"
    return "Live"


def compute_pacing_row(account: str, platform, market, brand, start_date: date, end_date: date,
                        total_budget: float, account_spend: pd.DataFrame, as_of: date,
                        manual_spend_till_date: float | None = None,
                        manual_daily_spend: float | None = None, source: str = "Uploaded",
                        io_id: str | None = None) -> dict:
    """Required fields (account/start/end/budget) are guaranteed present by
    the caller (compute_pacing_table skips rows missing them before this is
    called). Always computable from just those: Total Days, Days Passed,
    Days Remaining, Forecasted Spend, planned daily budget, flight status.
    Spend-dependent fields (Spend till date, Avg Spend needed, Daily Spend,
    Pacing, Budget Difference, projected spend, and the pacing-bucket
    Status) are only set when spend data is available — from a daily Spend
    sheet match, or a manual direct override — otherwise left None (shown
    as "-" by the dashboard, not 0 and not an error)."""
    row = {
        "date": as_of, "market": market, "platform": platform, "account": account, "brand": brand,
        "io_id": io_id, "start_date": start_date, "end_date": end_date, "total_budget": total_budget,
        "source": source,
    }

    total_days = (end_date - start_date).days + 1
    days_passed = max(0, min((as_of - start_date).days + 1, total_days))
    days_remaining = total_days - days_passed
    row["total_days"] = total_days
    row["days_passed"] = days_passed
    row["days_remaining"] = days_remaining
    row["planned_daily_budget"] = round(total_budget / total_days, 2) if total_days else None

    flight_status = _flight_status(as_of, start_date, end_date)
    row["flight_status"] = flight_status

    forecasted_spend = (total_budget / total_days) * days_passed if total_days else 0.0
    row["forecasted_spend"] = round(forecasted_spend, 2)

    spend_available = (manual_spend_till_date is not None or manual_daily_spend is not None
                        or not account_spend.empty)
    row["spend_available"] = spend_available

    if not spend_available:
        for field in ("spend_till_date", "avg_daily_budget_needed", "daily_spend", "pacing",
                       "budget_difference", "projected_spend", "projected_over_under"):
            row[field] = None
        row["status"] = flight_status
        row["underdelivery_risk"] = False
        row["overspend_risk"] = False
        return row

    if manual_spend_till_date is not None:
        spend_till_date = manual_spend_till_date
    else:
        window_end = min(end_date, as_of)
        spend_window = account_spend[(account_spend["day"] >= start_date) & (account_spend["day"] <= window_end)]
        spend_till_date = float(spend_window["cost"].sum())
    row["spend_till_date"] = round(spend_till_date, 2)

    if manual_daily_spend is not None:
        daily_spend = manual_daily_spend
    else:
        daily_spend_rows = account_spend[account_spend["day"] == as_of]
        daily_spend = float(daily_spend_rows["cost"].sum()) if not daily_spend_rows.empty else 0.0
    row["daily_spend"] = round(daily_spend, 2)

    if days_remaining > 0:
        avg_daily_budget_needed = (total_budget - spend_till_date) / days_remaining
        row["avg_daily_budget_needed"] = round(avg_daily_budget_needed, 2)
        row["budget_difference"] = round(avg_daily_budget_needed - daily_spend, 2)
    else:
        row["avg_daily_budget_needed"] = None
        row["budget_difference"] = None

    pacing = (spend_till_date / forecasted_spend) if forecasted_spend else None
    row["pacing"] = round(pacing, 4) if pacing is not None else None

    daily_avg_to_date = (spend_till_date / days_passed) if days_passed else 0.0
    projected_spend = spend_till_date + daily_avg_to_date * days_remaining
    row["projected_spend"] = round(projected_spend, 2)
    row["projected_over_under"] = round(projected_spend - total_budget, 2)

    if flight_status == "Ended":
        row["status"] = "Flight ended"
    elif flight_status == "Not started":
        row["status"] = "Not started"
    elif pacing is None:
        row["status"] = "Can't check - pacing undefined"
    elif pacing > 1.05:
        row["status"] = "Overpacing"
    elif pacing < 0.95:
        row["status"] = "Underpacing"
    else:
        row["status"] = "On Track"

    # Phase 2 #5: underdelivery/overspend risk — either a pacing-bucket
    # status, or (independently) a projected end-of-flight spend that's
    # already trending >5% off budget, whichever triggers first.
    row["underdelivery_risk"] = row["status"] == "Underpacing" or projected_spend < 0.95 * total_budget
    row["overspend_risk"] = row["status"] == "Overpacing" or projected_spend > 1.05 * total_budget
    return row


def compute_pacing_table(setup_df: pd.DataFrame | None, spend_df: pd.DataFrame | None,
                          as_of: date | None = None, manual_rows: list[dict] | None = None) -> dict:
    """Entry point: one row per account(+platform, if given) in Setup (an
    uploaded sheet, manual entries, or both — manual wins on a duplicate
    key). Works with only a Setup upload, only manual rows, or a mix; a
    missing Spend sheet or missing Platform/Market/Brand never fails the
    whole table. Rows missing a required field (account/start/end/budget)
    are returned separately as "skipped", never silently included or
    silently dropped. Spend rows for an account+platform not in Setup are
    reported separately by detect_unplanned_spend."""
    as_of = as_of or (date.today() - timedelta(days=1))
    uploaded_rows = normalize_setup(setup_df)
    setup_rows = merge_manual_rows(uploaded_rows, manual_rows or [])
    clean_spend = normalize_spend(spend_df)

    rows, skipped, flags = [], [], []
    join_kinds = set()
    for s in setup_rows:
        missing = _missing_required_field(s)
        if missing:
            field, label = missing
            raw_value = s.get(f"{field}_raw") if field in ("start_date", "end_date") else None
            raw_present = raw_value is not None and not (isinstance(raw_value, float) and pd.isna(raw_value)) \
                and str(raw_value).strip() != ""
            status = (f"Skipped - could not parse {label} (raw value: {raw_value!r})" if raw_present
                      else f"Skipped - missing {label}")
            skipped.append({"account": s.get("account"), "platform": s.get("platform"),
                             "market": s.get("market"), "source": s.get("source", "Uploaded"),
                             "raw_value": raw_value if raw_present else None, "status": status})
            continue
        # Type guard: a flight ending before it starts, or spanning more
        # than 2 years, is almost certainly a bad/mis-mapped date rather
        # than a real flight — flagged for a human to check, with no
        # pacing math attempted on it (never a guessed Days Passed/Pacing).
        if s["end_date"] < s["start_date"] or (s["end_date"] - s["start_date"]).days > 730:
            join_kinds.add(_join_key(s)[0])
            rows.append({
                "date": as_of, "market": s.get("market"), "platform": s.get("platform"), "account": s["account"],
                "brand": s.get("brand"), "io_id": s.get("io_id"), "start_date": s["start_date"],
                "end_date": s["end_date"], "total_budget": s["total_budget"], "source": s.get("source", "Uploaded"),
                "total_days": None, "days_passed": None, "days_remaining": None, "planned_daily_budget": None,
                "flight_status": "Check dates", "forecasted_spend": None, "spend_available": False,
                "spend_till_date": None, "avg_daily_budget_needed": None, "daily_spend": None, "pacing": None,
                "budget_difference": None, "projected_spend": None, "projected_over_under": None,
                "status": "Check dates", "underdelivery_risk": False, "overspend_risk": False,
                "target_cpa": s.get("target_cpa"), "target_ctr": s.get("target_ctr"), "is_snapshot_spend": False,
            })
            continue
        join_kinds.add(_join_key(s)[0])
        account_spend = _spend_for(clean_spend, s["account"], s.get("platform"), s.get("io_id"))
        # A snapshot spend_to_date (from the Setup sheet itself) only steps in
        # when no daily Spend-sheet rows actually matched this account — a
        # real daily match always wins.
        manual_till_date = s.get("manual_spend_till_date")
        used_snapshot_spend = False
        if manual_till_date is None and account_spend.empty and s.get("spend_to_date") is not None:
            manual_till_date = s["spend_to_date"]
            used_snapshot_spend = True
        row = compute_pacing_row(
            s["account"], s.get("platform"), s.get("market"), s.get("brand"), s["start_date"], s["end_date"],
            s["total_budget"], account_spend, as_of,
            manual_spend_till_date=manual_till_date, manual_daily_spend=s.get("manual_daily_spend"),
            source=s.get("source", "Uploaded"), io_id=s.get("io_id"),
        )
        row["target_cpa"] = s.get("target_cpa")
        row["target_ctr"] = s.get("target_ctr")
        row["is_snapshot_spend"] = used_snapshot_spend
        rows.append(row)
        if not row["spend_available"]:
            flags.append({"account": s["account"], "platform": s.get("platform"), "flag": "no_spend_data",
                          "detail": "No spend data available for this account+platform."})

    # "Joined on: ID / name" banner — ID if any row actually joined that
    # way, name otherwise (mixed files are common: some rows carry an ID,
    # some don't).
    joined_on = "ID" if "id" in join_kinds else ("name" if join_kinds else None)
    # True when at least one row's spend came from a Setup-sheet snapshot
    # (spend_to_date) rather than any daily Spend-sheet rows — tells the UI
    # to say "snapshot file (no daily data)" instead of implying daily
    # spend/anomaly detection ran and found nothing.
    is_snapshot_file = any(r.get("is_snapshot_spend") for r in rows)
    return {"rows": rows, "skipped": skipped, "flags": flags, "as_of": as_of, "joined_on": joined_on,
            "is_snapshot_file": is_snapshot_file}


def detect_unplanned_spend(setup_df: pd.DataFrame | None, spend_df: pd.DataFrame | None,
                            manual_rows: list[dict] | None = None) -> list[dict]:
    """Spend rows whose account never appears in Setup (uploaded or manual)
    at all — a genuine 'we're spending money nobody planned for' finding,
    kept separate from the main table rather than silently matched to the
    wrong row or dropped. Matched on account name only (not platform, which
    is optional) so an account with no platform set in Setup still counts
    as planned for any platform's spend."""
    setup_rows = merge_manual_rows(normalize_setup(setup_df), manual_rows or [])
    planned_accounts = {_clean_key(s["account"]) for s in setup_rows}
    planned_ids = {_clean_key(s["io_id"]) for s in setup_rows if s.get("io_id")}
    clean_spend = normalize_spend(spend_df)
    if clean_spend.empty:
        return []

    unplanned = []
    seen = set()
    for _, r in clean_spend.iterrows():
        akey = _clean_key(r["account"])
        if akey in planned_accounts or akey in seen or _clean_key(r.get("io_id")) in planned_ids:
            continue
        seen.add(akey)
        account_rows = clean_spend[clean_spend["account"].apply(_clean_key) == akey]
        unplanned.append({
            "account": r["account"], "platform": r.get("platform"),
            "market": r.get("market"), "total_spend": round(float(account_rows["cost"].sum()), 2),
            "day_count": len(account_rows), "finding": "Unplanned spend",
        })
    return unplanned


def compute_market_summary(rows: list[dict]) -> list[dict]:
    """Per-market rollup: budget/spend/forecast totals and a market-level
    pacing ratio (sum spend / sum forecasted — the same spend-vs-expected
    ratio the per-row Pacing formula reduces to), plus a status breakdown."""
    by_market: dict[str, list[dict]] = {}
    for r in rows:
        by_market.setdefault(r.get("market") or "(no market)", []).append(r)

    summary = []
    for market, mrows in by_market.items():
        total_budget = sum(r["total_budget"] or 0 for r in mrows)
        spend_till_date = sum(r.get("spend_till_date") or 0 for r in mrows)
        forecasted_spend = sum(r.get("forecasted_spend") or 0 for r in mrows)
        projected_spend = sum(r.get("projected_spend") or 0 for r in mrows if r.get("projected_spend") is not None)
        pacing = (spend_till_date / forecasted_spend) if forecasted_spend else None
        status_counts: dict[str, int] = {}
        for r in mrows:
            status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
        summary.append({
            "market": market, "accounts": len(mrows), "total_budget": round(total_budget, 2),
            "spend_till_date": round(spend_till_date, 2), "forecasted_spend": round(forecasted_spend, 2),
            "projected_spend": round(projected_spend, 2), "pacing": round(pacing, 4) if pacing is not None else None,
            "status_counts": status_counts,
        })
    return summary


def build_recommendations(rows: list[dict]) -> list[dict]:
    """One recommendation per Over/Underpacing row — raise/lower the daily
    spend to the tracker's own 'Avg Spend (Daily Budget needed)' figure to
    land on budget by the flight end date. Tagged for real_governance's
    Pacing-sourced proposals."""
    recs = []
    for r in rows:
        if r["status"] not in ("Overpacing", "Underpacing"):
            continue
        if r.get("avg_daily_budget_needed") is None:
            continue
        direction = "Lower" if r["status"] == "Overpacing" else "Raise"
        recs.append({
            "account": r["account"], "platform": r["platform"], "market": r.get("market"),
            "finding": f"{r['status']} — pacing {r['pacing']:.2f}x expected" if r.get("pacing") is not None else r["status"],
            "evidence": f"Spend till date {r['spend_till_date']} vs forecasted {r['forecasted_spend']} "
                        f"(day {r['days_passed']} of {r['total_days']})",
            "expected": f"Forecasted spend {r['forecasted_spend']}",
            "actual": f"Spend till date {r['spend_till_date']}, daily spend {r['daily_spend']}",
            "proposed_change": f"{direction} the {r['account']} / {r['platform']} daily budget from "
                                f"{r['daily_spend']} to {r['avg_daily_budget_needed']} to land on budget "
                                f"by {r['end_date']}.",
            "expected_impact": f"Budget difference of {r['budget_difference']}/day if unchanged.",
            "pacing_deviation": round(r["pacing"] - 1.0, 4) if r.get("pacing") is not None else None,
        })
    return recs


# ---- Validation against the tracker's own calculated sheet ----------------

_TRACKER_COLUMN_MAP = {
    "account": "account", "platform": "platform",
    "spend till date": "spend_till_date", "forecasted spend": "forecasted_spend",
    "avg spend": "avg_daily_budget_needed", "daily spend": "daily_spend",
    "pacing": "pacing", "budget difference": "budget_difference", "status": "status",
}


def validate_against_tracker(tracker_df: pd.DataFrame, rows: list[dict], tolerance: float = 0.01) -> dict:
    """Row-by-row comparison (by account+platform) between this agent's
    computed rows and the uploaded workbook's own pre-calculated tracker
    sheet. Returns matches/differences so a human can see exactly where —
    and plausibly why — the two disagree (e.g. a tracker that doesn't cap
    days passed on an ended flight)."""
    norm_cols = {column_mapping._normalize(c): c for c in tracker_df.columns}
    col_for = {}
    for keyword, field in _TRACKER_COLUMN_MAP.items():
        match = next((orig for norm, orig in norm_cols.items() if keyword in norm), None)
        if match:
            col_for[field] = match

    if "account" not in col_for or "platform" not in col_for:
        return {"status": "no_tracker_columns", "matches": 0, "differences": []}

    rows_by_key = {(_clean_key(r["account"]), _clean_key(r["platform"])): r for r in rows}
    matches, differences = 0, []
    numeric_fields = ["spend_till_date", "forecasted_spend", "avg_daily_budget_needed",
                       "daily_spend", "pacing", "budget_difference"]

    for _, trow in tracker_df.iterrows():
        key = (_clean_key(trow[col_for["account"]]), _clean_key(trow[col_for["platform"]]))
        computed = rows_by_key.get(key)
        if computed is None:
            continue
        row_diffs = []
        for field in numeric_fields:
            if field not in col_for:
                continue
            tracker_val = normalization.parse_currency(trow[col_for[field]])["amount"]
            computed_val = computed.get(field)
            if tracker_val is None or computed_val is None:
                continue
            if abs(tracker_val - computed_val) > tolerance:
                reason = ""
                if computed["status"] == "Flight ended":
                    reason = "likely a tracker bug on ended flights (days passed not capped to total days)"
                row_diffs.append({"field": field, "tracker_value": tracker_val,
                                   "agent_value": computed_val, "reason": reason})
        if "status" in col_for:
            tracker_status = str(trow[col_for["status"]]).strip()
            if tracker_status and tracker_status.lower() != str(computed["status"]).lower():
                reason = ("likely a tracker bug on ended flights (days passed not capped to total days)"
                          if computed["status"] == "Flight ended" else "")
                row_diffs.append({"field": "status", "tracker_value": tracker_status,
                                   "agent_value": computed["status"], "reason": reason})
        if row_diffs:
            differences.append({"account": computed["account"], "platform": computed["platform"], "diffs": row_diffs})
        else:
            matches += 1

    return {"status": "ok", "matches": matches, "differences": differences}


# ---- Anomaly detection on real daily spend ---------------------------------

def detect_spend_anomalies(spend_df: pd.DataFrame, window: int = 7, z_threshold: float = 2.0) -> list[dict]:
    """Spike/drop detection on REAL daily spend (no synthetic data): for
    each account+platform's own spend time series, a day is flagged if its
    cost is more than z_threshold rolling-standard-deviations from the
    trailing `window`-day rolling mean (the day itself excluded from its
    own baseline)."""
    clean = normalize_spend(spend_df)
    findings = []
    for (account, platform), group in clean.groupby(["account", "platform"]):
        series = group.sort_values("day").reset_index(drop=True)
        for i in range(len(series)):
            baseline = series.iloc[max(0, i - window):i]
            if len(baseline) < 3:
                continue
            mean, std = baseline["cost"].mean(), baseline["cost"].std(ddof=0)
            cost = series.loc[i, "cost"]
            if pd.isna(std):
                continue
            if std == 0:
                # A perfectly flat baseline: any deviation at all is
                # anomalous (z-score is undefined, not "no anomaly").
                flagged = cost != mean
                z = float("inf") if cost > mean else (float("-inf") if cost < mean else 0.0)
            else:
                z = (cost - mean) / std
                flagged = abs(z) >= z_threshold
            if flagged:
                findings.append({
                    "account": account, "platform": platform, "market": series.loc[i, "market"],
                    "date": series.loc[i, "day"], "cost": round(float(series.loc[i, "cost"]), 2),
                    "rolling_mean": round(float(mean), 2), "z_score": round(float(z), 2),
                    "anomaly_type": "spike" if z > 0 else "drop",
                })
    return findings
