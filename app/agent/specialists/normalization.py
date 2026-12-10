"""Generic pipeline: normalize raw cell values from an arbitrary media plan /
DSP export into clean Python types — currency amount + code, dates (flagging
DD/MM vs MM/DD ambiguity rather than silently guessing), and percentages.
Separate from provided_data.py's normalization because that module assumes
the one real file's exact formats; this one has to cope with anything.
"""
import re

import pandas as pd

_CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "kr": "SEK"}
_CURRENCY_CODES = {"USD", "EUR", "GBP", "JPY", "SEK", "NOK", "DKK", "CHF", "AUD", "CAD"}


def _is_null(value) -> bool:
    """pd.isna() chokes on some containers, but every value we see here is a
    scalar (str/int/float/date/Timestamp/NaT/None/pd.NA)."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_currency(value) -> dict:
    """Parse a budget-like cell into {amount, currency, raw}. Handles symbol
    or ISO-code prefixes/suffixes, thousands separators (comma or period,
    whichever isn't the last/decimal one), and plain numbers (currency=None
    when nothing in the cell indicates one)."""
    if _is_null(value):
        return {"amount": None, "currency": None, "raw": value}
    if isinstance(value, (int, float)):
        return {"amount": float(value), "currency": None, "raw": value}

    raw = str(value).strip()
    currency = None
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in raw:
            currency = code
            raw = raw.replace(sym, "")
            break
    else:
        m = re.match(r"^([A-Za-z]{3})\b", raw) or re.search(r"\b([A-Za-z]{3})$", raw)
        if m and m.group(1).upper() in _CURRENCY_CODES:
            currency = m.group(1).upper()
            raw = raw.replace(m.group(1), "")

    raw = raw.strip()
    has_comma, has_dot = "," in raw, "." in raw
    if has_comma and has_dot:
        # Whichever separator appears last is the decimal point.
        if raw.rfind(",") > raw.rfind("."):
            raw = raw.replace(".", "").replace(",", ".")
        else:
            raw = raw.replace(",", "")
    elif has_comma and not has_dot:
        # "1234,56" (decimal comma) vs "1,234" (thousands comma): 2 trailing
        # digits after the last comma reads as a decimal separator.
        tail = raw.split(",")[-1]
        raw = raw.replace(",", ".") if len(tail) == 2 else raw.replace(",", "")

    digits = re.sub(r"[^0-9.\-]", "", raw)
    try:
        amount = float(digits) if digits not in ("", "-", ".") else None
    except ValueError:
        amount = None
    return {"amount": amount, "currency": currency, "raw": value}


# Excel's date epoch (serial 0 == 1899-12-30, accounting for Lotus's
# phantom 1900-02-29 that Excel still carries). A plausible campaign-date
# serial falls well inside [20000, 60000] (~1954 to ~2064) — outside that,
# a bare number is far more likely to be something else entirely (an ID, a
# percentage) than a date, so it's left unparsed rather than guessed at.
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")
_PLAUSIBLE_SERIAL = (20000, 60000)


def parse_date_ambiguous(value, dayfirst_hint: bool | None = None) -> dict:
    """Parse a date cell into {date, ambiguous, dayfirst_used, raw}.
    Ambiguous = both the day and month candidates are <=12, so DD/MM vs MM/DD
    can't be resolved from the value alone — flagged rather than silently
    guessed, per the brief's "warn, never crash/guess silently" principle.
    Besides numeric D/M/Y separators, also handles Excel serial numbers and
    anything dateutil can parse on its own ("31 Dec 2026", "Dec 31, 2026",
    "31-Dec-2026", ISO 8601, ...)."""
    if _is_null(value):
        return {"date": None, "ambiguous": False, "dayfirst_used": None, "raw": value}
    if isinstance(value, pd.Timestamp):
        return {"date": value.date(), "ambiguous": False, "dayfirst_used": None, "raw": value}
    if isinstance(value, (int, float)) and _PLAUSIBLE_SERIAL[0] <= value <= _PLAUSIBLE_SERIAL[1]:
        return {"date": (_EXCEL_EPOCH + pd.Timedelta(days=value)).date(),
                "ambiguous": False, "dayfirst_used": None, "raw": value}

    raw = str(value).strip()
    m = re.match(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})$", raw)
    ambiguous = False
    dayfirst = dayfirst_hint
    if m:
        a, b, _ = int(m.group(1)), int(m.group(2)), m.group(3)
        if a > 12 and b <= 12:
            dayfirst = True
        elif b > 12 and a <= 12:
            dayfirst = False
        elif dayfirst_hint is None:
            ambiguous = True
            dayfirst = False  # default to MM/DD (pandas default) when truly ambiguous

    try:
        parsed = pd.to_datetime(raw, errors="coerce", dayfirst=bool(dayfirst) if dayfirst is not None else False)
    except (ValueError, TypeError):
        parsed = pd.NaT
    return {
        "date": parsed.date() if pd.notna(parsed) else None,
        "ambiguous": ambiguous,
        "dayfirst_used": dayfirst,
        "raw": value,
    }


_RANGE_SEPARATORS = re.compile(r"\s+(?:-|to|until|–|—)\s+", re.IGNORECASE)
_SHARED_MONTH_RANGE = re.compile(r"^(\d{1,2})\s*-\s*(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{2,4})$")


def parse_date_range(value, dayfirst_hint: bool | None = None) -> dict:
    """Parse a single cell holding both flight dates ("01/12/2026 -
    31/12/2026", "1-31 Dec 2026", "1 Dec 2026 to 31 Dec 2026") into
    {start, end, raw}. Returns {None, None, raw} if it doesn't look like a
    range at all — never raises."""
    if _is_null(value):
        return {"start": None, "end": None, "raw": value}
    raw = str(value).strip()

    m = _SHARED_MONTH_RANGE.match(raw)
    if m:
        d1, d2, mon, yr = m.groups()
        start = pd.to_datetime(f"{d1} {mon} {yr}", errors="coerce")
        end = pd.to_datetime(f"{d2} {mon} {yr}", errors="coerce")
        return {"start": start.date() if pd.notna(start) else None,
                "end": end.date() if pd.notna(end) else None, "raw": value}

    parts = _RANGE_SEPARATORS.split(raw, maxsplit=1)
    if len(parts) == 2:
        start = parse_date_ambiguous(parts[0].strip(), dayfirst_hint)["date"]
        end = parse_date_ambiguous(parts[1].strip(), dayfirst_hint)["date"]
        return {"start": start, "end": end, "raw": value}

    return {"start": None, "end": None, "raw": value}


def parse_percentage(value) -> float | None:
    """'45%', '0.45', 45 (assumed already a fraction if <=1, else /100)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value <= 1 else float(value) / 100
    raw = str(value).strip()
    if raw.endswith("%"):
        try:
            return float(raw[:-1].strip()) / 100
        except ValueError:
            return None
    try:
        v = float(raw)
        return v if v <= 1 else v / 100
    except ValueError:
        return None
