"""Phase 1: ingest the real files in agentcore/data/provided/, match media-plan
lines to DSP (DV360 SDF) insertion orders with a transparent confidence score,
and run the real QA checklist against whatever fields are actually available.

This is deliberately separate from specialists/upload.py + specialists/qa.py,
which operate on a clean, already-normalized CSV schema for the synthetic demo
path. The real provided files are messy (see PROJECT_BRIEF.md inspection): the
media plan has no stable ID at all, the SDF export is DV360's structural
export (config only, no delivery numbers), and the checklist is 48 free-text
"did you check X" prompts, not machine-readable predicates. Every function
here is honest about what it can and can't resolve from the data it was
given — "Can't check" is a first-class, expected result, not an error.
"""
import os
import re
from datetime import date

import pandas as pd

from specialists import generic_ingestion, normalization

def _resolve_provided_dir() -> str:
    """AgentCore Runtime only deploys app/agent (the directory agentcore.json
    points at) — the sibling agentcore/data/provided/ used for local dev
    isn't packaged. A copy is bundled at app/agent/data/provided/ for
    deployment; prefer it when present, else fall back to the local-dev path."""
    bundled = os.path.join(os.path.dirname(__file__), "..", "data", "provided")
    if os.path.isdir(bundled):
        return bundled
    return os.path.join(os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "provided")


PROVIDED_DIR = _resolve_provided_dir()

MEDIA_PLAN_FILE = "Media brief SE_ClientA_Winter_OLV_2026_48_51_Test.xlsx"
SDF_EXPORT_FILE = "Exported Output File - SDF 2026-12-09 21_22_18.xlsx"
QA_CHECKLIST_FILE = "QA & Monitoring Rules, Expected Errors and Incidents.xlsx"

MATCH_CONFIDENCE_THRESHOLD = 0.55  # below this, we report "no match" rather than guess

NOT_SET_SDF = "Not set (blank in SDF)"
NOT_SET_MP = "Not set (blank in media plan)"


def _id_str(series: pd.Series) -> pd.Series:
    """Format an ID column as clean strings ('1032592606', not '1032592606.0').
    IDs are identifiers, not numbers — this must run right at ingestion so
    every downstream match/lookup/display sees the same string."""
    return series.apply(lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) else str(v))


def _display(value, not_set=NOT_SET_SDF):
    """Turn a raw field value into something readable: real NaN/None/empty
    becomes an explicit 'Not set' message instead of the literal 'nan'."""
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return not_set
    if isinstance(value, str) and value.strip() in ("", "nan", "None"):
        return not_set
    if isinstance(value, (list, tuple)):
        cleaned = [v for v in value if _display(v, not_set) != not_set]
        return cleaned if cleaned else not_set
    return value


# ---- Media plan -------------------------------------------------------------

PROVIDED_MP_SIGNATURE_COLUMNS = {"week from", "week to", "media", "format/targeting", "total budget"}


def looks_like_provided_media_plan(columns: list) -> bool:
    """True if an uploaded media plan structurally matches the real
    client's 'Media brief' template (Week from/Week to, Media, Format/
    Targeting, Total budget, ...) — routed to this dedicated parser
    instead of the generic column mapper, which otherwise reads every
    option row (not just ones with a real Start Date + Media) and can
    mis-pick a pre-fee column like 'Gross Budget' (which also appears in
    this template, ahead of 'Total budget' in column order) as the budget
    field via a plain alias match."""
    norm_cols = {str(c).strip().lower() for c in columns}
    return PROVIDED_MP_SIGNATURE_COLUMNS.issubset(norm_cols)


def load_media_plan_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Same parse as load_media_plan(), for an uploaded media brief (any
    in-memory .xlsx with a 'Plan' sheet in this exact template)."""
    import io as _io

    raw = pd.read_excel(_io.BytesIO(file_bytes), sheet_name="Plan", header=None)
    return _finish_media_plan(raw)


def load_media_plan() -> pd.DataFrame:
    """Parse the 'Plan' sheet of the media brief. The sheet is not a clean
    table: rows 0-10 are a metadata header block, row 11 is the real column
    header, and rows below the last dated line item are a totals/fee footer.
    We keep only rows that have both a parseable Start Date and a Media value
    — that's what separates real line items from the header/footer noise.
    """
    path = os.path.join(PROVIDED_DIR, MEDIA_PLAN_FILE)
    with open(path, "rb") as f:
        return load_media_plan_from_bytes(f.read())


def _parse_media_plan_header_metadata(raw: pd.DataFrame) -> dict:
    """Read the free-text header block above the 'Plan' sheet's real table
    (Excel rows 1-11) that several checklist rules need as an expected
    value: campaign name, client, and the YouTube-specific settings the
    client's trafficker fills in by hand. Cell positions are fixed in
    this template (confirmed against the real file): Campaign Name=E2,
    Client=E5, 3rd party validation=H6, Audience Report=H7, Youtube
    Brand Safety=H8, Youtube Targeting=N6. Client (E5) is a formula
    referencing an external workbook link that's only resolvable inside
    the client's own Excel session — its cached value in this file reads
    as 0, so it's treated as not set rather than trusted."""
    def cell(row_1based: int, col_1based: int):
        try:
            v = raw.iat[row_1based - 1, col_1based - 1]
        except IndexError:
            return None
        return None if pd.isna(v) else v

    client = cell(5, 5)
    if client in (0, "0"):
        client = None  # broken external-workbook-link formula, cached as 0
    return {
        "campaign_name": cell(2, 5),
        "client": client,
        "third_party_validation": cell(6, 8),
        "audience_report": cell(7, 8),
        "youtube_brand_safety": cell(8, 8),
        "youtube_targeting": cell(6, 14),
    }


def _finish_media_plan(raw: pd.DataFrame) -> pd.DataFrame:
    header_metadata = _parse_media_plan_header_metadata(raw)

    header_row = raw.iloc[11]
    cols = [str(c).strip() if pd.notna(c) else f"col_{i}" for i, c in enumerate(header_row)]
    body = raw.iloc[12:].copy()
    body.columns = cols

    body["Start Date"] = pd.to_datetime(body["Start Date"], errors="coerce")
    body["End Date"] = pd.to_datetime(body["End Date"], errors="coerce")
    body = body[body["Start Date"].notna() & body["Media"].notna()].copy()

    out = pd.DataFrame({
        "mp_row_id": [f"MP-row{i + 13}" for i in body.index],  # 1-based Excel row, for evidence
        "media": body["Media"].astype(str).str.strip(),
        "format": body["Format/Targeting"].astype(str).str.strip(),
        "start_date": body["Start Date"].dt.date,
        "end_date": body["End Date"].dt.date,
        "purchase_type": body["Type of purchase"].astype(str).str.strip(),
        "frequency_raw": body["Frequency/week"],
        "net_cpm": pd.to_numeric(body["Net CPM"], errors="coerce"),
        # normalization.parse_currency handles both a plain number (the
        # common case, fast) and a currency-symbol/thousands-separator
        # string (e.g. "$100,000.00", "100.000,00 €") — a budget cell
        # formatted that way must not silently become 0 and look
        # "not purchased".
        "planned_budget": body["Total budget"].apply(lambda v: normalization.parse_currency(v)["amount"] or 0.0),
    })
    out = out.reset_index(drop=True)
    # .attrs is pandas' sanctioned side-channel for exactly this: metadata
    # that belongs to the whole plan, not any one row, and that would
    # otherwise have no column to live in. It rides along unchanged as
    # long as this same DataFrame object flows through (which it does,
    # all the way to evaluate_checklist_for_match) — a renamed-column
    # media plan routed through the generic mapper has no header block at
    # all, so it simply arrives as {}, and every header-dependent rule
    # below degrades to its honest "Can't check" instead of guessing.
    out.attrs["header_metadata"] = header_metadata
    return out


def media_plan_bytes_to_canonical_df(file_bytes: bytes) -> pd.DataFrame:
    """Build the generic pipeline's public canonical MP schema (line_name,
    budget, currency, start_date, end_date, format, targeting, net_cpm)
    directly from an uploaded media plan matching the real client's 'Media
    brief' template — skipping the generic column mapper for the reason
    given in looks_like_provided_media_plan(). $0-budget (unpurchased
    option) lines are kept here, same as load_media_plan() — the
    not-purchased/zero-budget exclusion happens downstream in
    match_media_plan_to_dsp(), not at ingestion, so both paths apply it
    identically."""
    internal = load_media_plan_from_bytes(file_bytes)
    return pd.DataFrame({
        "line_name": internal["media"],
        "budget": internal["planned_budget"],
        "currency": None,
        "start_date": internal["start_date"],
        "end_date": internal["end_date"],
        "format": internal["format"],
        "targeting": None,
        "net_cpm": internal["net_cpm"],
    })


# ---- DSP export (DV360 SDF) --------------------------------------------------

def _parse_budget_segment(seg: str):
    """Budget Segments look like '(250000.0; 11/23/2026; 12/20/2026; ; ;);' —
    (amount; start; end; ...). Returns (amount, start_date, end_date) or
    (None, None, None) if it can't be parsed.
    """
    if not isinstance(seg, str):
        return None, None, None
    m = re.search(r"\(([^;]+);\s*([^;]+);\s*([^;]+);", seg)
    if not m:
        return None, None, None
    try:
        amount = float(m.group(1).strip())
    except ValueError:
        amount = None
    start = pd.to_datetime(m.group(2).strip(), errors="coerce")
    end = pd.to_datetime(m.group(3).strip(), errors="coerce")
    return amount, (start.date() if pd.notna(start) else None), (end.date() if pd.notna(end) else None)


_SDF_SHEET_KEYWORDS = ["insertionorders", "lineitems", "adgroupads", "adgroups"]


def _find_sdf_sheet(sheet_names: list, keyword: str):
    for sn in sheet_names:
        norm = re.sub(r"[^a-z0-9]", "", str(sn).lower())
        if keyword in norm:
            return sn
    return None


def looks_like_dv360_sdf(sheets_available: list | None, columns: list) -> bool:
    """True if an uploaded file structurally matches a DV360 SDF export —
    multiple sheets named InsertionOrders/LineItems/AdGroups/AdGroupAds, or
    (a single detected sheet) DV360-specific columns like 'Io Id' alongside
    'Budget Segments' or 'Line Item Id'. This matters because the generic
    column mapper has no way to know DV360's Insertion-Order-vs-Line-Item
    ID distinction — a plain alias match for "line item id" will happily
    (and wrongly) claim the io_id slot ahead of the real 'Io Id' column, so
    a recognized SDF export is routed to this dedicated parser instead."""
    sheet_names = [s for s in (sheets_available or []) if s]
    sdf_sheet_hits = sum(1 for kw in _SDF_SHEET_KEYWORDS if _find_sdf_sheet(sheet_names, kw))
    if sdf_sheet_hits >= 2:
        return True

    norm_cols = {str(c).strip().lower() for c in columns}
    has_io_id = "io id" in norm_cols
    has_budget_segments = "budget segments" in norm_cols
    has_line_item_id = "line item id" in norm_cols
    return has_io_id and (has_budget_segments or has_line_item_id)


def load_dsp_export_from_bytes(file_bytes: bytes) -> dict:
    """Same parse as load_dsp_export(), for an uploaded SDF export (any
    in-memory .xlsx). Only the InsertionOrders sheet is required — LineItems/
    AdGroups/AdGroupAds are used when present but a generic upload missing
    them still parses (those sheets only feed the checklist's deeper
    LineItem/AdGroup/Ad-level rules, not budget/flight/status/Io Id)."""
    import io as _io

    xl = pd.ExcelFile(_io.BytesIO(file_bytes))
    names = xl.sheet_names
    io_sheet = _find_sdf_sheet(names, "insertionorders")
    if io_sheet is None:
        raise ValueError("No 'InsertionOrders' sheet found in this SDF export.")
    li_sheet = _find_sdf_sheet(names, "lineitems")
    ag_sheet = _find_sdf_sheet(names, "adgroups")
    ads_sheet = _find_sdf_sheet(names, "adgroupads")

    io = pd.read_excel(xl, sheet_name=io_sheet)
    li = pd.read_excel(xl, sheet_name=li_sheet) if li_sheet else pd.DataFrame()
    ag = pd.read_excel(xl, sheet_name=ag_sheet) if ag_sheet else pd.DataFrame()
    ads = pd.read_excel(xl, sheet_name=ads_sheet) if ads_sheet else pd.DataFrame()
    return _finish_dsp_export(io, li, ag, ads)


def load_dsp_export() -> dict:
    """Parse the 4 SDF sheets into a joined view keyed by Io Id. The SDF is
    DV360's structural/config export — it has no delivery or spend numbers;
    those live in the pacing doc instead.
    """
    path = os.path.join(PROVIDED_DIR, SDF_EXPORT_FILE)
    with open(path, "rb") as f:
        return load_dsp_export_from_bytes(f.read())


def _finish_dsp_export(io: pd.DataFrame, li: pd.DataFrame, ag: pd.DataFrame, ads: pd.DataFrame) -> dict:
    budgets = io["Budget Segments"].apply(_parse_budget_segment) if "Budget Segments" in io else [(None, None, None)] * len(io)
    io = io.copy()
    io["budget"] = [b[0] for b in budgets]
    io["flight_start"] = [b[1] for b in budgets]
    io["flight_end"] = [b[2] for b in budgets]

    # IDs are identifiers, not numbers — keep them as strings everywhere from
    # ingestion onward so matching and display never pick up a stray ".0".
    io["Io Id"] = _id_str(io["Io Id"])
    if "Campaign Id" in io:
        io["Campaign Id"] = _id_str(io["Campaign Id"])
    if "Io Id" in li:
        li["Io Id"] = _id_str(li["Io Id"])
    if "Line Item Id" in li:
        li["Line Item Id"] = _id_str(li["Line Item Id"])
    if "Line Item Id" in ag:
        ag["Line Item Id"] = _id_str(ag["Line Item Id"])
    if "Ad Group Id" in ag:
        ag["Ad Group Id"] = _id_str(ag["Ad Group Id"])
    if "Ad Group Id" in ads:
        ads["Ad Group Id"] = _id_str(ads["Ad Group Id"])
    if "Ad Id" in ads:
        ads["Ad Id"] = _id_str(ads["Ad Id"])

    return {"io": io, "li": li, "ag": ag, "ads": ads}


def sdf_bytes_to_canonical_dsp_df(file_bytes: bytes) -> pd.DataFrame:
    """Build the generic pipeline's public canonical DSP schema (line_name,
    io_id, budget, currency, start_date, end_date, status, spend_to_date,
    format, targeting) directly from an uploaded DV360 SDF export's
    InsertionOrders sheet — skipping the generic column mapper entirely for
    the reason given in looks_like_dv360_sdf()."""
    sdf = load_dsp_export_from_bytes(file_bytes)
    io = sdf["io"]
    rows = []
    for _, r in io.iterrows():
        rows.append({
            "line_name": r.get("Name"),
            "io_id": r.get("Io Id"),
            "budget": r.get("budget"),
            "currency": None,
            "start_date": r.get("flight_start"),
            "end_date": r.get("flight_end"),
            "status": r.get("Status"),
            "spend_to_date": None,  # the SDF is DV360's structural/config export — it has no delivery/spend numbers
            "format": None,
            "targeting": None,
        })
    return pd.DataFrame(rows)


# ---- QA checklist (48 rules, numbered as in the inspection report) ---------

QA_CHECKLIST_RULES = [
    {"rule_id": 1, "level": "Advertiser", "description": "Did you choose the correct advertiser?"},
    {"rule_id": 2, "level": "Campaign", "description": "Did you check the Status?"},
    {"rule_id": 3, "level": "Campaign", "description": "Updated the budget as per the media plan currency?"},
    {"rule_id": 4, "level": "Campaign", "description": "Did you use the correct start date?"},
    {"rule_id": 5, "level": "Campaign", "description": "Did you use the correct end date?"},
    {"rule_id": 6, "level": "Campaign", "description": "Did you check if correct target location applied as per the brief?"},
    {"rule_id": 7, "level": "Campaign", "description": "Frequency CAP checked?"},
    {"rule_id": 8, "level": "Campaign", "description": "Are the correct brand safety settings applied on campaign level?"},
    {"rule_id": 9, "level": "IO", "description": "Did you check the Status?"},
    {"rule_id": 10, "level": "IO", "description": "Updated the budget as per the media plan currency?"},
    {"rule_id": 11, "level": "IO", "description": "Did you check whether the budget type is Impressions or Currency?"},
    {"rule_id": 12, "level": "IO", "description": "Have you verified the optimization settings?"},
    {"rule_id": 13, "level": "IO", "description": "Have you verified the KPI settings?"},
    {"rule_id": 14, "level": "IO", "description": "Did you check if the pacing (Even/Ahead) applied as per the media plan?"},
    {"rule_id": 15, "level": "IO", "description": "Did you use the correct start date?"},
    {"rule_id": 16, "level": "IO", "description": "Did you use the correct end date?"},
    {"rule_id": 17, "level": "IO", "description": "Did you check if correct target location applied as per the brief?"},
    {"rule_id": 18, "level": "IO", "description": "Did you check if the correct Age/Gender applied?"},
    {"rule_id": 19, "level": "IO", "description": "Did you check the Frequency Cap (Fcap)?"},
    {"rule_id": 20, "level": "IO", "description": "Did you use the correct Guaranteed/PMP deal targeting?"},
    {"rule_id": 21, "level": "LineItem", "description": "Did you check the Status?"},
    {"rule_id": 22, "level": "LineItem", "description": "Did you check if you have used correct inventory sources?"},
    {"rule_id": 23, "level": "LineItem", "description": "Did you check if the pacing (Even/Ahead) applied as per the media plan?"},
    {"rule_id": 24, "level": "LineItem", "description": "Did you check the Daily Budget?"},
    {"rule_id": 25, "level": "LineItem", "description": "Did you check if correct target location applied as per the brief?"},
    {"rule_id": 26, "level": "LineItem", "description": "Did you check if the correct Age/Gender/Language/keyword/Category applied?"},
    {"rule_id": 27, "level": "LineItem", "description": "Did you check the Brand Safety settings?"},
    {"rule_id": 28, "level": "LineItem", "description": "Did you check if the correct audience targeting applied?"},
    {"rule_id": 29, "level": "LineItem", "description": "Did you use the correct start date?"},
    {"rule_id": 30, "level": "LineItem", "description": "Did you use the correct end date?"},
    {"rule_id": 31, "level": "LineItem", "description": "Did you check if the device targeting was correct?"},
    {"rule_id": 32, "level": "LineItem", "description": "Did you check if the Avg. CPM was correct?"},
    {"rule_id": 33, "level": "LineItem", "description": "Did you check the Day Parting settings, if applicable?"},
    {"rule_id": 34, "level": "LineItem", "description": "Did you check the Floodlight settings - Post-View/Post-Click?"},
    {"rule_id": 35, "level": "LineItem", "description": "Did you check the Floodlight settings - Pixel conversions/Attribution model?"},
    {"rule_id": 36, "level": "LineItem", "description": "Did you validate the additional settings (Revenue Model/Partner Costs)?"},
    {"rule_id": 37, "level": "LineItem", "description": "Did you validate that the correct Inventory Sources, Exchanges, and Deal IDs are used?"},
    {"rule_id": 38, "level": "LineItem", "description": "Did you validate the bidding strategy?"},
    {"rule_id": 39, "level": "LineItem", "description": "Did you verify the Apps & URL inclusion/exclusion settings?"},
    {"rule_id": 40, "level": "LineItem", "description": "Did you check the creative assignment?"},
    {"rule_id": 41, "level": "LineItem", "description": "Did you check the creative optimization settings?"},
    {"rule_id": 42, "level": "LineItem", "description": "Did you validate the Audience Recency Targeting?"},
    {"rule_id": 43, "level": "LineItem", "description": "Did you check if the frequency was correct?"},
    {"rule_id": 44, "level": "LineItem", "description": "Did you check if the correct URLs assigned and no error in the landing page?"},
    {"rule_id": 45, "level": "Ads", "description": "Did you check if the correct ads are assigned?"},
    {"rule_id": 46, "level": "Ads", "description": "Did you check if the correct URLs assigned and no error in the landing page?"},
    {"rule_id": 47, "level": "Ads", "description": "Did you check if the Ads Text/Description/Display URLs are correct?"},
    {"rule_id": 48, "level": "Ads", "description": "Did you check if the correct AdFormat used?"},
]


_CHECKLIST_SHEET_KEYWORDS = ("level", "check", "description")


def _checklist_header_score(header_cells) -> int:
    norm = [re.sub(r"[^a-z]", "", str(c).lower()) for c in header_cells if c is not None]
    return sum(1 for c in norm for kw in _CHECKLIST_SHEET_KEYWORDS if kw in c)


def _best_checklist_header(raw: pd.DataFrame, scan_rows: int = 10) -> tuple:
    """(header_row_index, score) for the best-looking 'Levels'/'Checklists'
    header row in the first `scan_rows` rows of one sheet — the real file's
    header sits on row 2 (index 1), not row 0, so this scans rather than
    assuming a fixed position."""
    best_row, best_score = 0, 0
    for i in range(min(scan_rows, len(raw))):
        score = _checklist_header_score(list(raw.iloc[i]))
        if score > best_score:
            best_row, best_score = i, score
    return best_row, best_score


def detect_checklist_sheet(sheets: dict) -> dict:
    """Pick which sheet of a workbook holds the checklist table. A sheet is
    only a candidate if it has a real header match AND at least one data row
    below it — otherwise an empty template sheet with a keyword-heavy header
    could outscore the real data sheet on keyword hits alone."""
    candidates = []
    for name, raw in sheets.items():
        if raw.empty:
            continue
        header_row, score = _best_checklist_header(raw)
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


def parse_qa_checklist_bytes(file_bytes: bytes, filename: str, sheet_name: str | None = None) -> dict:
    """Parse an uploaded (or bundled) QA checklist workbook into
    [{"rule_id", "level", "description"}, ...], the same shape the bundled
    'QA Check List' sheet is parsed into. If `sheet_name` is given, that
    sheet is used directly (the deterministic bundled-file path); otherwise
    the sheet is auto-detected by header keywords, falling back to a sheet
    picker (ambiguous) or a clear mismatch message."""
    sheets = generic_ingestion.load_all_sheets_raw(file_bytes, filename)
    sheets_available = [s for s in sheets if s is not None]
    empty = {"sheet_used": None, "sheets_available": sheets_available, "ambiguous": False, "candidates": [], "rules": []}

    if sheet_name is not None:
        if sheet_name not in sheets:
            return {**empty, "status": "error", "error": f"Sheet {sheet_name!r} not found."}
        chosen = sheet_name
        header_row, score = _best_checklist_header(sheets[chosen])
        ambiguous, candidates = False, []
        if score == 0:
            return {**empty, "status": "mismatch", "sheet_used": chosen,
                    "error": "This sheet doesn't have the expected 'Levels'/'Checklists' columns."}
    else:
        detection = detect_checklist_sheet(sheets)
        if not detection["candidates"] or detection["ambiguous"]:
            status = "ambiguous" if detection["ambiguous"] else "mismatch"
            return {**empty, "status": status, "ambiguous": detection["ambiguous"], "candidates": detection["candidates"],
                    "error": "Couldn't confidently detect which sheet holds the checklist table."}
        chosen, header_row = detection["sheet"], detection["header_row"]
        candidates, ambiguous = detection["candidates"], False

    raw = sheets[chosen]
    header_cells = list(raw.iloc[header_row])
    level_col = next((i for i, c in enumerate(header_cells) if "level" in str(c).lower()), None)
    desc_col = next((i for i, c in enumerate(header_cells)
                      if any(kw in str(c).lower() for kw in ("check", "description"))), None)
    if level_col is None or desc_col is None:
        return {**empty, "status": "mismatch", "sheet_used": chosen, "candidates": candidates,
                "error": "This sheet doesn't have the expected 'Levels'/'Checklists' columns."}

    body = raw.iloc[header_row + 1:]
    levels = body[level_col].ffill()
    descriptions = body[desc_col]
    rules = []
    for level, desc in zip(levels, descriptions):
        if pd.isna(desc) or not str(desc).strip():
            continue
        rules.append({
            "rule_id": len(rules) + 1,
            "level": str(level).strip() if pd.notna(level) else None,
            "description": str(desc).strip(),
        })

    return {"status": "ok", "error": None, "sheet_used": chosen, "sheets_available": sheets_available,
            "ambiguous": ambiguous, "candidates": candidates, "rules": rules}


def load_qa_checklist() -> pd.DataFrame:
    """Parse the real bundled 'QA Check List' sheet's Levels/Checklists
    layout — the same parser (parse_qa_checklist_bytes) an uploaded
    replacement checklist goes through. Note: rule EVALUATION
    (evaluate_checklist_for_match) dispatches on QA_CHECKLIST_RULES's
    hardcoded rule_id/description text above, independent of this parser.
    """
    path = os.path.join(PROVIDED_DIR, QA_CHECKLIST_FILE)
    with open(path, "rb") as f:
        result = parse_qa_checklist_bytes(f.read(), QA_CHECKLIST_FILE, sheet_name="QA Check List")
    return pd.DataFrame(result["rules"])


# ---- Matching: media plan line -> DSP insertion order -----------------------

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(*values) -> set:
    out = set()
    for v in values:
        out |= set(_WORD_RE.findall(str(v).lower()))
    return out


def _score_pair(mp_row: pd.Series, io_row: pd.Series) -> tuple[float, list[str]]:
    """Score one (media plan line, DSP insertion order) pair. Returns
    (confidence 0-1, [human-readable reason per signal]) so a human reviewer
    can see exactly why a match was proposed, not just a number.
    """
    reasons = []

    mp_budget = mp_row["planned_budget"]
    io_budget = io_row["budget"]
    if mp_budget and io_budget:
        diff_pct = abs(mp_budget - io_budget) / max(mp_budget, io_budget)
        budget_score = max(0.0, 1 - diff_pct)
        reasons.append(f"budget: MP {mp_budget:,.0f} vs DSP {io_budget:,.0f} (diff {diff_pct:.1%})")
    else:
        budget_score = 0.0
        reasons.append("budget: not comparable (missing on one side)")

    mp_tokens = _tokens(mp_row["media"], mp_row["format"])
    io_tokens = _tokens(io_row["Name"])
    overlap = mp_tokens & io_tokens
    format_score = min(1.0, len(overlap) / max(1, len(mp_tokens)))
    if overlap:
        reasons.append(f"name keywords matched: {sorted(overlap)}")
    else:
        reasons.append("name keywords: no overlap with IO name")

    mp_start, mp_end = mp_row["start_date"], mp_row["end_date"]
    io_start, io_end = io_row["flight_start"], io_row["flight_end"]
    if mp_start and mp_end and io_start and io_end:
        if mp_start == io_start and mp_end == io_end:
            date_score = 1.0
            reasons.append(f"flight dates: exact match ({mp_start}→{mp_end})")
        elif mp_start <= io_end and io_start <= mp_end:
            date_score = 0.5
            reasons.append(f"flight dates: overlap but not exact (MP {mp_start}→{mp_end}, DSP {io_start}→{io_end})")
        else:
            date_score = 0.0
            reasons.append(f"flight dates: no overlap (MP {mp_start}→{mp_end}, DSP {io_start}→{io_end})")
    else:
        date_score = 0.0
        reasons.append("flight dates: not comparable (missing on one side)")

    confidence = 0.55 * budget_score + 0.30 * format_score + 0.15 * date_score
    return confidence, reasons


def match_media_plan_to_dsp(mp_df: pd.DataFrame, io_df: pd.DataFrame) -> pd.DataFrame:
    """For every media plan line, find the best-matching DSP insertion order
    (or none) and report the confidence + exact method, so a human can verify
    every match before it's used for QA/pacing checks. $0-budget MP lines are
    options the client never actually bought — they're reported as "not
    purchased" and excluded from matching rather than scored as failures.
    """
    rows = []
    for _, mp_row in mp_df.iterrows():
        if not mp_row["planned_budget"] or mp_row["planned_budget"] <= 0:
            rows.append({
                "mp_row_id": mp_row["mp_row_id"],
                "media": mp_row["media"],
                "format": mp_row["format"],
                "planned_budget": mp_row["planned_budget"],
                "io_id": None,
                "confidence": None,
                "method": "Not purchased — media plan line has $0 planned budget, excluded from DSP matching",
            })
            continue

        scored = []
        for _, io_row in io_df.iterrows():
            confidence, reasons = _score_pair(mp_row, io_row)
            scored.append((confidence, io_row["Io Id"], reasons))
        scored.sort(key=lambda t: t[0], reverse=True)

        best_confidence, best_io_id, best_reasons = scored[0] if scored else (0.0, None, ["no DSP insertion orders available to compare"])

        if best_confidence >= MATCH_CONFIDENCE_THRESHOLD:
            rows.append({
                "mp_row_id": mp_row["mp_row_id"],
                "media": mp_row["media"],
                "format": mp_row["format"],
                "planned_budget": mp_row["planned_budget"],
                "io_id": best_io_id,  # already a string — see _id_str() in load_dsp_export
                "confidence": round(best_confidence, 3),
                "method": "; ".join(best_reasons),
            })
        else:
            rows.append({
                "mp_row_id": mp_row["mp_row_id"],
                "media": mp_row["media"],
                "format": mp_row["format"],
                "planned_budget": mp_row["planned_budget"],
                "io_id": None,
                "confidence": round(best_confidence, 3),
                "method": (
                    f"No DSP insertion order reached the {MATCH_CONFIDENCE_THRESHOLD:.0%} confidence "
                    f"threshold. Best candidate (Io Id {best_io_id}, confidence {best_confidence:.0%}): "
                    + "; ".join(best_reasons)
                ) if best_io_id is not None else "; ".join(best_reasons),
            })
    return pd.DataFrame(rows)


# ---- QA rule evaluation ------------------------------------------------------

def _frequency_is_placeholder(raw) -> bool:
    """True for the real media brief's unfilled 'write in frequency'
    placeholder text, AND for a missing/None value (a renamed-column
    media plan routed through the generic mapper has no frequency field
    at all — that's a data gap, same as an unfilled placeholder, never a
    real failure to evaluate against)."""
    if raw is None:
        return True
    return isinstance(raw, str) and "write in frequency" in raw.lower()


def _presence(value) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and pd.isna(value):
        return False
    s = str(value).strip()
    return s not in ("", "nan", "None")


def _truthy_flag(value) -> bool:
    """DV360 SDF boolean columns (Frequency Enabled, etc.) are the literal
    strings 'True'/'False', not real booleans — bool('False') is True in
    Python, so a naive truthiness check always passes. This parses the
    actual flag."""
    return str(value).strip().lower() == "true"


def _is_trueview(li_row) -> bool:
    return li_row is not None and str(li_row.get("Type", "")).strip().lower() == "trueview"


def _advertiser_token(campaign_name) -> str | None:
    """The real naming convention is '<Market>_<Advertiser>_...' (e.g.
    'SE_ClientA_Sports_Winter_...', 'SE_ClientA_Xcat_OLV_RTB_...' on the
    IO side) — the 2nd underscore-separated token is the advertiser,
    whatever the client's actual name is."""
    if not _presence(campaign_name):
        return None
    parts = str(campaign_name).split("_")
    return parts[1] if len(parts) > 1 and parts[1] else None


# DV360 Geography Targeting - Include values are Google Ads geo-target
# criteria IDs. Only the ones this client's files actually use are
# resolved — anything else surfaces as "Unknown geo target id N" rather
# than guessing.
_GEO_TARGET_NAMES = {"2752": "Sweden"}

# Market inferred from the first token of the real naming convention
# ('SE_...' -> Sweden), for comparison against a decoded geo-target id.
_MARKET_PREFIXES = {"SE": "Sweden", "NO": "Norway", "DK": "Denmark", "FI": "Finland"}


def _market_from_name_prefix(name) -> str | None:
    if not _presence(name):
        return None
    prefix = str(name).split("_")[0].strip().upper()
    return _MARKET_PREFIXES.get(prefix)


# Severity assigned to a rule if it fails. Rules not listed default to "medium".
_SEVERITY_HINTS = {
    10: "high", 11: "high", 15: "high", 16: "high",  # budget / budget type / flight dates
    27: "high", 38: "high",                           # brand safety / bidding strategy missing
    40: "high", 44: "high", 45: "high", 46: "high",   # creative/ad/landing-page missing or broken
    48: "high",                                        # wrong ad format — campaign won't deliver as bought
    9: "medium", 12: "medium", 13: "medium", 19: "medium",
    21: "medium", 22: "medium", 35: "medium", 43: "medium", 47: "medium",
}

# Suggested fix shown only when a rule fails. Rules not listed default to a
# generic "review and correct" message.
_FIX_HINTS = {
    9: "Activate the Insertion Order in DV360.",
    10: "Update the IO's Budget Segment amount to match the agreed media plan budget.",
    11: "Change Budget Type to Amount (currency) to match the client's currency-denominated brief.",
    12: "Set a Kpi Type on the IO so delivery can be optimized.",
    13: "Set both Kpi Type and Kpi Value on the IO.",
    15: "Correct the IO's flight Start Date to match the agreed media plan.",
    16: "Correct the IO's flight End Date to match the agreed media plan.",
    19: "Enable frequency capping on the IO per the agreed frequency.",
    21: "Activate the Line Item in DV360.",
    22: "Add Inventory Source Targeting (Include, or Authorized Seller Options) to the line item.",
    27: "Set a Brand Safety Sensitivity Setting on the line item.",
    35: "Attach Conversion Floodlight Activity Ids and a Primary Attribution Model to the line item.",
    38: "Set a Bid Strategy Type and Value on the line item.",
    40: "Assign at least one creative to the line item's ad group.",
    43: "Enable frequency capping on the line item per the agreed frequency.",
    44: "Fix the missing/malformed Landing Page URL on the assigned ad(s).",
    45: "Assign at least one ad to the ad group.",
    46: "Fix the missing/malformed Landing Page URL on the assigned ad(s).",
    47: "Fill in Headline/Description text on the assigned ad(s).",
}

# Shown only when status is "cant_check" — framed as what extra data would
# unlock the check, for the dashboard's "Data gaps" section.
_UNLOCK_HINTS = {
    1: "A structured Advertiser/Client field in the media brief or SDF export (currently only embedded in free-text naming).",
    2: "A Campaign-level sheet in the SDF export (this export only has Campaign Id, no Campaign-level settings).",
    3: "A Campaign-level sheet in the SDF export.",
    4: "A Campaign-level sheet in the SDF export.",
    5: "A Campaign-level sheet in the SDF export.",
    6: "A Campaign-level sheet in the SDF export, plus a target-location field in the media brief.",
    7: "A Campaign-level sheet in the SDF export.",
    8: "A Campaign-level sheet in the SDF export.",
    14: "An expected pacing style (Even/Ahead) column in the media brief.",
    17: "A target-location field in the media brief.",
    18: "An age/gender targeting field in the media brief.",
    19: "A real value in the media brief's Frequency/week cell (currently the unfilled placeholder 'write in frequency').",
    20: "A Guaranteed/PMP deal-type expectation in the media brief to compare against the IO's subtype.",
    23: "An expected pacing style (Even/Ahead) column in the media brief.",
    24: "Per-line-item Budget Amount in the DSP export (this export only sets budget at IO level).",
    25: "A target-location field in the media brief.",
    26: "Demographic/language/keyword/category targeting fields in the media brief.",
    28: "Confirmation from the trafficker on whether empty audience targeting is intentional (no restriction) or missing.",
    31: "A device-targeting field in the media brief.",
    32: "Realized delivery/reporting data (Avg CPM) — this SDF export is setup config only, not delivery.",
    33: "A day-parting requirement in the media brief.",
    34: "A field in the SDF export distinguishing Post-View vs Post-Click Floodlight settings.",
    36: "Expected Revenue Model / Partner Cost terms in the media brief.",
    37: "An expected Inventory Source / Exchange / Deal ID list in the media brief.",
    39: "Confirmation from the trafficker on whether empty Apps/URL targeting is intentional.",
    41: "A creative-optimization-settings field — not present in this SDF export.",
    42: "An Audience Recency Targeting field — not present in this SDF export.",
    47: "Confirmation on whether Headline/Description are required for this ad type (e.g. some video ads don't need them).",
}
_UNLOCK_NO_MATCH = (
    "The actual DSP insertion order for this media plan line (no export row matched above the "
    f"{MATCH_CONFIDENCE_THRESHOLD:.0%} confidence threshold) — every rule for this line is blocked on that."
)


def _finding(rule: dict, status: str, expected, actual, evidence: str,
             fix: str | None = None) -> dict:
    rid = rule["rule_id"]
    return {
        "rule_id": rid,
        "level": rule["level"],
        "description": rule["description"],
        "status": status,  # pass | fail | cant_check
        # expected is almost always from the media plan, actual from the SDF —
        # blanks get a readable "Not set" message instead of the literal "nan".
        "expected": _display(expected, NOT_SET_MP),
        "actual": _display(actual, NOT_SET_SDF),
        "evidence": evidence,
        "source": "Agreed rule",  # every rule here comes from the real checklist file
        "severity": _SEVERITY_HINTS.get(rid, "medium") if status == "fail" else None,
        "fix": (fix or _FIX_HINTS.get(rid, "Review and correct this setting in DV360.")) if status == "fail" else None,
        "unlocked_by": (_UNLOCK_NO_MATCH if evidence and "no DSP insertion order matched" in evidence
                         else _UNLOCK_HINTS.get(rid, "A clearer source for this field — not available in the current files."))
                        if status == "cant_check" else None,
    }


def evaluate_checklist_for_match(mp_row: dict, io_row: pd.Series | None,
                                  li_row: pd.Series | None, ag_rows: pd.DataFrame,
                                  ads_rows: pd.DataFrame, header_metadata: dict | None = None) -> list[dict]:
    """Evaluate all 48 checklist rules for one matched (media plan line, DSP
    insertion order) pair. Unmapped rules return 'cant_check' with the
    specific data gap, never a guess.

    header_metadata: the media brief's free-text header block (campaign
    name, client, Youtube Brand Safety, ...) — see
    _parse_media_plan_header_metadata. Empty ({}) for a media plan that
    didn't go through the dedicated real-template parser (e.g. a
    renamed-column upload routed through the generic mapper), in which
    case every rule below that needs it degrades to "Can't check"."""
    header_metadata = header_metadata or {}
    findings = []
    evidence_io = f"SDF-InsertionOrders row for Io Id {io_row['Io Id']}" if io_row is not None else "no matched IO"
    evidence_mp = f"Media brief, {mp_row['mp_row_id']}"

    for rule in QA_CHECKLIST_RULES:
        rid = rule["rule_id"]

        if io_row is None:
            findings.append(_finding(rule, "cant_check", None, None,
                             f"{evidence_mp}: no DSP insertion order matched above the confidence threshold"))
            continue

        # Advertiser
        if rid == 1:
            advertiser_token = _advertiser_token(header_metadata.get("campaign_name"))
            if advertiser_token:
                ok = advertiser_token.lower() in str(io_row["Name"]).lower()
                findings.append(_finding(rule, "pass" if ok else "fail", advertiser_token, io_row["Name"],
                                 f"Media brief campaign name {header_metadata.get('campaign_name')!r} vs {evidence_io} Name"))
            else:
                findings.append(_finding(rule, "cant_check", None, io_row["Name"],
                                 "Neither file has a structured advertiser field (only embedded in free-text naming)"))
        # Campaign level — this SDF export has no Campaign-level sheet/columns
        elif 2 <= rid <= 8:
            findings.append(_finding(rule, "cant_check", None, None,
                             "SDF export has no Campaign-level sheet in this file (only Campaign Id is present)"))
        # IO level
        elif rid == 9:
            ok = str(io_row["Status"]).strip().lower() == "active"
            findings.append(_finding(rule, "pass" if ok else "fail", "Active", io_row["Status"], evidence_io))
        elif rid == 10:
            mp_b, io_b = mp_row["planned_budget"], io_row["budget"]
            ok = io_b is not None and abs(mp_b - io_b) < 1.0
            findings.append(_finding(rule, "pass" if ok else "fail", mp_b, io_b,
                             f"{evidence_mp} budget vs {evidence_io} Budget Segments"))
        elif rid == 11:
            ok = str(io_row["Budget Type"]).strip().lower() == "amount"
            findings.append(_finding(rule, "pass" if ok else "fail", "Amount (currency)", io_row["Budget Type"],
                             evidence_io + " — assumes client brief is currency-denominated, not impression-denominated"))
        elif rid == 12:
            ok = _presence(io_row.get("Kpi Type"))
            findings.append(_finding(rule, "pass" if ok else "fail", "set", io_row.get("Kpi Type"), evidence_io))
        elif rid == 13:
            ok = _presence(io_row.get("Kpi Type")) and _presence(io_row.get("Kpi Value"))
            findings.append(_finding(rule, "pass" if ok else "fail", "Kpi Type and Kpi Value both set",
                             f"Kpi Type={io_row.get('Kpi Type')}, Kpi Value={io_row.get('Kpi Value')}", evidence_io))
        elif rid == 14:
            pacing_style, pacing_rate = io_row.get("Pacing"), io_row.get("Pacing Rate")
            actual = f"{pacing_style}/{pacing_rate}" if _presence(pacing_style) and _presence(pacing_rate) else pacing_style
            if _presence(pacing_style):
                findings.append(_finding(rule, "pass", "Set (no media-plan pacing value to compare)", actual, evidence_io))
            else:
                findings.append(_finding(rule, "cant_check", None, actual,
                                 "Media plan has no pacing-style column (Even/Ahead) to compare against, "
                                 "and the IO itself has no Pacing value set"))
        elif rid == 15:
            ok = mp_row["start_date"] == io_row["flight_start"]
            findings.append(_finding(rule, "pass" if ok else "fail", mp_row["start_date"], io_row["flight_start"], evidence_io))
        elif rid == 16:
            ok = mp_row["end_date"] == io_row["flight_end"]
            findings.append(_finding(rule, "pass" if ok else "fail", mp_row["end_date"], io_row["flight_end"], evidence_io))
        elif rid == 17:
            findings.append(_finding(rule, "cant_check", None, io_row.get("Geography Targeting - Include"),
                             "Media brief does not specify a target location for this line"))
        elif rid == 18:
            findings.append(_finding(rule, "cant_check", None, io_row.get("Demographic Targeting Age"),
                             "Media brief does not specify age/gender targeting for this line"))
        elif rid == 19:
            freq_enabled = _truthy_flag(io_row.get("Frequency Enabled"))
            if _frequency_is_placeholder(mp_row.get("frequency_raw")):
                if freq_enabled:
                    actual = f"{io_row.get('Frequency Exposures')}/{io_row.get('Frequency Period')}"
                    findings.append(_finding(rule, "pass", "Set (no media-plan value to compare)", actual, evidence_io))
                else:
                    findings.append(_finding(rule, "cant_check", None, io_row.get("Frequency Enabled"),
                                     "Media brief's Frequency/week cell is the unfilled placeholder text "
                                     "'write in frequency', and the IO has no frequency cap set either"))
            else:
                findings.append(_finding(rule, "pass" if freq_enabled else "fail", mp_row.get("frequency_raw"),
                                 io_row.get("Frequency Enabled"), evidence_io))
        elif rid == 20:
            expected = mp_row.get("purchase_type")
            actual = io_row.get("Io Subtype")
            ok = _presence(expected) and _presence(actual) and str(expected).split()[0].lower() in str(actual).lower()
            findings.append(_finding(rule, "pass" if ok else "cant_check", expected, actual,
                             evidence_mp + " purchase type vs " + evidence_io + " Io Subtype"))

        # LineItem level
        elif rid in (21, 22, 27, 28, 36, 37, 38, 40):
            if li_row is None:
                findings.append(_finding(rule, "cant_check", None, None, "No matching LineItem row for this IO"))
            elif rid == 21:
                ok = str(li_row["Status"]).strip().lower() == "active"
                findings.append(_finding(rule, "pass" if ok else "fail", "Active", li_row["Status"],
                                 f"SDF-LineItems row for Line Item Id {li_row['Line Item Id']}"))
            elif rid == 22:
                if _is_trueview(li_row):
                    tv_source = li_row.get("TrueView Inventory Source Targeting")
                    ok = _presence(tv_source)
                    findings.append(_finding(rule, "pass" if ok else "fail", "set", tv_source,
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']} (TrueView) "
                                     "TrueView Inventory Source Targeting"))
                else:
                    ok = _presence(li_row.get("Inventory Source Targeting - Include")) or _presence(li_row.get("Inventory Source Targeting - Authorized Seller Options"))
                    findings.append(_finding(rule, "pass" if ok else "fail", "set",
                                     li_row.get("Inventory Source Targeting - Include"), f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
            elif rid == 27:
                if _is_trueview(li_row):
                    exclusions = li_row.get("TrueView Category Exclusions Targeting")
                    inventory_mode = li_row.get("Inventory Mode")
                    expected = header_metadata.get("youtube_brand_safety") or "set"
                    ok = _presence(exclusions)
                    findings.append(_finding(rule, "pass" if ok else "fail", expected,
                                     f"Inventory Mode: {inventory_mode}",
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']} (TrueView) "
                                     f"TrueView Category Exclusions Targeting: {exclusions}"))
                else:
                    ok = _presence(li_row.get("Brand Safety Sensitivity Setting"))
                    findings.append(_finding(rule, "pass" if ok else "fail", "set", li_row.get("Brand Safety Sensitivity Setting"),
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
            elif rid == 28:
                ok = _presence(li_row.get("Audience Targeting - Include"))
                findings.append(_finding(rule, "pass" if ok else "cant_check", None, li_row.get("Audience Targeting - Include"),
                                 f"SDF-LineItems Line Item Id {li_row['Line Item Id']} — empty can be a valid 'no restriction' choice"))
            elif rid == 36:
                ok = _presence(li_row.get("Partner Revenue Model")) or _presence(li_row.get("Fees"))
                findings.append(_finding(rule, "pass" if ok else "cant_check", "set",
                                 f"Partner Revenue Model={li_row.get('Partner Revenue Model')}, Fees={li_row.get('Fees')}",
                                 f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
            elif rid == 37:
                ok = _presence(li_row.get("Inventory Source Targeting - Include"))
                findings.append(_finding(rule, "pass" if ok else "cant_check", "set",
                                 li_row.get("Inventory Source Targeting - Include"), f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
            elif rid == 38:
                if _is_trueview(li_row):
                    bid_type = li_row.get("TrueView Bid Strategy Type")
                    bid_cost = None
                    if ag_rows is not None and not ag_rows.empty and "Bid Cost" in ag_rows:
                        bid_costs = ag_rows["Bid Cost"].dropna().tolist()
                        bid_cost = bid_costs[0] if bid_costs else None
                    ok = _presence(bid_type)
                    findings.append(_finding(rule, "pass" if ok else "fail", "set",
                                     f"{bid_type} (ad group Bid Cost: {bid_cost})" if ok else bid_type,
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']} (TrueView) "
                                     "TrueView Bid Strategy Type + SDF-AdGroups Bid Cost"))
                else:
                    ok = _presence(li_row.get("Bid Strategy Type"))
                    findings.append(_finding(rule, "pass" if ok else "fail", "set", li_row.get("Bid Strategy Type"),
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
            elif rid == 40:
                has_assignment = _presence(li_row.get("Creative Assignments"))
                ad_count = len(ads_rows) if ads_rows is not None else 0
                ok = has_assignment or ad_count > 0
                findings.append(_finding(rule, "pass" if ok else "fail", ">=1 creative assigned",
                                 f"Creative Assignments={li_row.get('Creative Assignments')}, Ads sheet rows={ad_count}",
                                 f"SDF-LineItems Line Item Id {li_row['Line Item Id']} + SDF-AdGroupAds"))
        elif rid == 23:
            if li_row is None:
                findings.append(_finding(rule, "cant_check", None, None, "No matching LineItem row for this IO"))
            else:
                pacing_style, pacing_rate = li_row.get("Pacing"), li_row.get("Pacing Rate")
                actual = f"{pacing_style}/{pacing_rate}" if _presence(pacing_style) and _presence(pacing_rate) else pacing_style
                if _presence(pacing_style):
                    findings.append(_finding(rule, "pass", "Set (no media-plan pacing value to compare)", actual,
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
                else:
                    findings.append(_finding(rule, "cant_check", None, actual,
                                     "Media plan has no pacing-style column (Even/Ahead) to compare against, "
                                     "and this line item has no Pacing value set"))
        elif rid == 24:
            findings.append(_finding(rule, "cant_check", None, None,
                             "Line item Budget Amount is empty in this export — budget is set at IO level, not per line item"))
        elif rid == 25:
            if li_row is None:
                findings.append(_finding(rule, "cant_check", None, None, "No matching LineItem row for this IO"))
            else:
                geo_raw = li_row.get("Geography Targeting - Include")
                geo_ids = [g.strip() for g in str(geo_raw).split(";") if g.strip()] if _presence(geo_raw) else []
                geo_names = [_GEO_TARGET_NAMES.get(g, f"Unknown geo target id {g}") for g in geo_ids]
                expected_market = _market_from_name_prefix(io_row["Name"])
                if not geo_names or not expected_market:
                    findings.append(_finding(rule, "cant_check", expected_market, geo_names or None,
                                     "Media brief does not specify a target location for this line"
                                     if not expected_market else
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']} — "
                                     "Geography Targeting - Include is empty"))
                else:
                    ok = expected_market in geo_names
                    findings.append(_finding(rule, "pass" if ok else "fail", expected_market, geo_names,
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']} Geography "
                                     f"Targeting - Include={geo_raw!r} decoded; expected market from "
                                     f"{evidence_io} Name prefix"))
        elif rid == 26:
            findings.append(_finding(rule, "cant_check", None, None,
                             "Media brief does not specify age/gender/language/keyword/category targeting for this line"))
        elif rid in (29, 30):
            if li_row is None:
                findings.append(_finding(rule, "cant_check", None, None, "No matching LineItem row for this IO"))
            else:
                raw = li_row["Start Date"] if rid == 29 else li_row["End Date"]
                inherits = isinstance(raw, str) and "same as insertion order" in raw.lower()
                findings.append(_finding(
                    rule, "pass" if inherits else "cant_check",
                    "Same as Insertion Order (inherits IO flight, already checked at IO level)", raw,
                    f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
        elif rid == 31:
            findings.append(_finding(rule, "cant_check", None,
                             li_row.get("Device Targeting - Include") if li_row is not None else None,
                             "Media brief does not specify device targeting for this line"))
        elif rid == 32:
            findings.append(_finding(rule, "cant_check", None, None,
                             "No 'Avg CPM' field exists in the SDF config export — that requires realized delivery data, not setup config"))
        elif rid == 33:
            findings.append(_finding(rule, "cant_check", None,
                             li_row.get("Daypart Targeting") if li_row is not None else None,
                             "Media brief does not specify day-parting for this line"))
        elif rid == 34:
            findings.append(_finding(rule, "cant_check", None, None,
                             "SDF export has no field distinguishing Post-View vs Post-Click Floodlight settings"))
        elif rid == 35:
            if li_row is None:
                findings.append(_finding(rule, "cant_check", None, None, "No matching LineItem row for this IO"))
            else:
                ok = _presence(li_row.get("Conversion Floodlight Activity Ids")) and _presence(li_row.get("Primary Attribution Model Id"))
                findings.append(_finding(rule, "pass" if ok else "fail", "set",
                                 f"Floodlight Ids={li_row.get('Conversion Floodlight Activity Ids')}, "
                                 f"Attribution Model={li_row.get('Primary Attribution Model Id')}",
                                 f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
        elif rid == 39:
            findings.append(_finding(rule, "cant_check", None,
                             li_row.get("App Targeting - Include") if li_row is not None else None,
                             "Empty Apps/URL targeting is a valid 'no restriction' state, not inherently a failure — needs human judgment"))
        elif rid == 41:
            findings.append(_finding(rule, "cant_check", None, None,
                             "No 'creative optimization' field exists in this SDF export"))
        elif rid == 42:
            findings.append(_finding(rule, "cant_check", None, None,
                             "No 'Audience Recency Targeting' field exists in this SDF export"))
        elif rid == 43:
            li_freq_enabled = _truthy_flag(li_row.get("Frequency Enabled")) if li_row is not None else False
            if _frequency_is_placeholder(mp_row.get("frequency_raw")):
                if li_row is not None and li_freq_enabled:
                    actual = f"{li_row.get('Frequency Exposures')}/{li_row.get('Frequency Period')}"
                    findings.append(_finding(rule, "pass", "Set (no media-plan value to compare)", actual,
                                     f"SDF-LineItems Line Item Id {li_row['Line Item Id']}"))
                else:
                    findings.append(_finding(rule, "cant_check", None,
                                     li_row.get("Frequency Enabled") if li_row is not None else None,
                                     "Media brief's Frequency/week cell is the unfilled placeholder text "
                                     "'write in frequency', and this line item has no frequency cap set either"))
            else:
                ok = li_row is not None and li_freq_enabled
                findings.append(_finding(rule, "pass" if ok else "fail", mp_row.get("frequency_raw"),
                                 li_row.get("Frequency Enabled") if li_row is not None else None,
                                 f"SDF-LineItems Line Item Id {li_row['Line Item Id']}" if li_row is not None else "no LineItem row"))
        elif rid == 44:
            urls = ads_rows["Landing Page URL"].dropna().tolist() if ads_rows is not None and not ads_rows.empty else []
            ok = len(urls) > 0 and all(str(u).startswith("http") for u in urls)
            findings.append(_finding(rule, "pass" if ok else "fail", ">=1 well-formed landing page URL",
                             urls, "SDF-AdGroupAds Landing Page URL for ads under this line item"))

        # Ads level
        elif rid == 45:
            ok = ads_rows is not None and len(ads_rows) > 0
            findings.append(_finding(rule, "pass" if ok else "fail", ">=1 ad assigned",
                             len(ads_rows) if ads_rows is not None else 0, "SDF-AdGroupAds rows for this line item's ad group(s)"))
        elif rid == 46:
            urls = ads_rows["Landing Page URL"].dropna().tolist() if ads_rows is not None and not ads_rows.empty else []
            ok = len(urls) > 0 and all(str(u).startswith("http") for u in urls)
            findings.append(_finding(rule, "pass" if ok else "fail", ">=1 well-formed landing page URL",
                             urls, "SDF-AdGroupAds Landing Page URL"))
        elif rid == 47:
            if ads_rows is None or ads_rows.empty:
                findings.append(_finding(rule, "fail", "Headline/Description set", None, "SDF-AdGroupAds — no ad rows"))
            else:
                ok = ads_rows[["Headline", "Description 1"]].notna().any(axis=None)
                findings.append(_finding(rule, "pass" if ok else "cant_check", "Headline or Description set",
                                 ads_rows[["Headline", "Description 1"]].to_dict("records"), "SDF-AdGroupAds"))
        elif rid == 48:
            if ag_rows is None or ag_rows.empty:
                findings.append(_finding(rule, "cant_check", None, None, "No SDF-AdGroups row for this line item"))
            else:
                expected_fmt = mp_row.get("format")
                actual_fmts = ag_rows["Video Ad Format"].dropna().tolist()
                expected_tokens = _tokens(expected_fmt)
                ok = any(expected_tokens & _tokens(fmt) for fmt in actual_fmts) if actual_fmts else False
                fix = (f"Change the Ad Group's Video Ad Format from {actual_fmts} to match the media "
                       f"plan's '{expected_fmt}' format.") if not ok else None
                findings.append(_finding(rule, "pass" if ok else "fail", expected_fmt, actual_fmts,
                                 f"{evidence_mp} Format/Targeting vs SDF-AdGroups Video Ad Format", fix=fix))

    return findings


def run_provided_pre_launch_qa(mp_df: pd.DataFrame | None = None, dsp: dict | None = None) -> dict:
    """Phase 1 entry point: ingest all 4 provided files, match every media
    plan line to a DSP insertion order (with confidence + method for human
    verification), then run the real 48-rule QA checklist against every
    matched pair. Unmatched/unpurchased lines are reported, never silently
    dropped.

    mp_df/dsp let a caller outside the bundled-provided-files path (the
    generic Upload & Mapping tab, once it's auto-detected both an uploaded
    media plan and DSP export as this exact real-client layout) run this
    SAME 48-rule engine against uploaded bytes instead of the bundled
    files, for byte-identical results to Run full review."""
    if mp_df is None:
        mp_df = load_media_plan()
    if dsp is None:
        dsp = load_dsp_export()
    header_metadata = mp_df.attrs.get("header_metadata", {})
    io_df, li_df, ag_df, ads_df = dsp["io"], dsp["li"], dsp["ag"], dsp["ads"]
    match_df = match_media_plan_to_dsp(mp_df, io_df)

    all_findings = []
    for _, match in match_df.iterrows():
        mp_row = mp_df[mp_df["mp_row_id"] == match["mp_row_id"]].iloc[0].to_dict()
        if pd.isna(match["io_id"]):
            # Still represent every rule as "Can't check" for full checklist coverage,
            # unless this line was never purchased (not a QA target at all).
            if "Not purchased" in match["method"]:
                continue
            io_row = None
            li_row = None
            ag_rows = pd.DataFrame()
            ads_rows = pd.DataFrame()
        else:
            io_row = io_df[io_df["Io Id"] == match["io_id"]].iloc[0]
            li_matches = li_df[li_df["Io Id"] == match["io_id"]]
            li_row = li_matches.iloc[0] if not li_matches.empty else None
            ag_rows = ag_df[ag_df["Line Item Id"] == li_row["Line Item Id"]] if li_row is not None else pd.DataFrame()
            ads_rows = ads_df[ads_df["Ad Group Id"].isin(ag_rows["Ad Group Id"])] if not ag_rows.empty else pd.DataFrame()

        findings = evaluate_checklist_for_match(mp_row, io_row, li_row, ag_rows, ads_rows, header_metadata)
        for f in findings:
            f["mp_row_id"] = match["mp_row_id"]
            f["io_id"] = match["io_id"]
            f["match_confidence"] = match["confidence"]
        all_findings.extend(findings)

    # The 48-rule checklist is entirely media-plan-centric (every rule
    # starts from a purchased MP line and asks what the DSP side looks
    # like) — it has no way to notice a DSP insertion order that exists
    # but was never matched to any purchased line at all (e.g. the line
    # was later removed from the media plan, or never belonged there).
    # That's a governance gap on its own, reported as a first-class
    # finding rather than silently omitted.
    matched_io_ids = {m["io_id"] for m in match_df.to_dict("records") if m["io_id"]}
    for _, io_row_full in io_df.iterrows():
        if io_row_full["Io Id"] not in matched_io_ids:
            all_findings.append({
                "rule_id": 0, "level": "IO",
                "description": "DSP IO not in media plan",
                "status": "fail", "expected": "A purchased media plan line", "actual": io_row_full["Name"],
                "evidence": f"SDF-InsertionOrders row for Io Id {io_row_full['Io Id']} — "
                             "no media plan line matched to it",
                "source": "Agreed rule", "severity": "High",
                "fix": "Confirm this insertion order's purchase in the media plan, or pause/remove it if it shouldn't be live.",
                "unlocked_by": None, "mp_row_id": f"orphan-io-{io_row_full['Io Id']}",
                "io_id": io_row_full["Io Id"], "match_confidence": None,
            })

    return {
        "status": "ok",
        "media_plan_lines": len(mp_df),
        "media_plan_lines_purchased": int((mp_df["planned_budget"] > 0).sum()),
        "dsp_insertion_orders": len(io_df),
        "matches": match_df.to_dict("records"),
        "findings": all_findings,
        "findings_by_status": pd.Series([f["status"] for f in all_findings]).value_counts().to_dict() if all_findings else {},
        "as_of": date.today().isoformat(),
    }


def ingest_provided_files(run_id: str = "provided-files", mp_df: pd.DataFrame | None = None,
                           dsp: dict | None = None) -> dict:
    """Run the Phase 1 pipeline and persist the match table + QA findings to
    DuckDB, replacing any previous ingestion for this run_id (other runs'
    data is untouched). This is the function exposed to the agent/dashboard —
    run_provided_pre_launch_qa() itself is pure and has no DB side effects, so
    it stays easy to unit test.

    mp_df/dsp: see run_provided_pre_launch_qa() — passed through unchanged.
    """
    from db import get_conn, init_schema

    init_schema()
    result = run_provided_pre_launch_qa(mp_df, dsp)

    conn = get_conn()
    conn.execute("DELETE FROM provided_mp_dsp_match WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM provided_qa_findings WHERE run_id = ?", [run_id])

    for m in result["matches"]:
        conn.execute(
            "INSERT INTO provided_mp_dsp_match VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [m["mp_row_id"], m["media"], m["format"], float(m["planned_budget"]),
             m["io_id"] if pd.notna(m["io_id"]) else None,
             float(m["confidence"]) if pd.notna(m["confidence"]) else None, m["method"], run_id],
        )
    for f in result["findings"]:
        conn.execute(
            "INSERT INTO provided_qa_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [f["rule_id"], f["level"], f["description"], f["status"],
             str(f["expected"]) if f["expected"] is not None else None,
             str(f["actual"]) if f["actual"] is not None else None,
             f["evidence"], f["source"], f.get("severity"), f.get("fix"), f.get("unlocked_by"),
             f["mp_row_id"],
             f["io_id"] if pd.notna(f["io_id"]) else None,
             float(f["match_confidence"]) if pd.notna(f["match_confidence"]) else None, run_id],
        )
    conn.close()

    return {
        "status": "ok",
        "media_plan_lines": result["media_plan_lines"],
        "media_plan_lines_purchased": result["media_plan_lines_purchased"],
        "dsp_insertion_orders": result["dsp_insertion_orders"],
        "matches_saved": len(result["matches"]),
        "findings_saved": len(result["findings"]),
        "findings_by_status": result["findings_by_status"],
        "as_of": result["as_of"],
    }
