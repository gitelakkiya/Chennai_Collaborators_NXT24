"""Generic pipeline, step 2: map an arbitrary file's source columns onto our
canonical schema (line_name, budget, currency, start_date, end_date, format,
targeting, ...). Three passes, cheapest first:
  1. exact match (normalized column name == canonical field or alias)
  2. fuzzy match (difflib ratio against field/alias names)
  3. Haiku, only for canonical fields still unmapped after 1+2, given the
     leftover source columns and a few sample values

Every mapping carries a confidence and a method so a human can see exactly
why it was proposed. Low-confidence or missing-required mappings are flagged
needs_confirmation — the dashboard's "Confirm mapping" step blocks the
pipeline until a human clears every flag (or explicitly accepts it).
"""
import difflib
import json
import re

import pandas as pd

AUTO_ACCEPT_CONFIDENCE = 0.90
FUZZY_MIN_CONFIDENCE = 0.55
# Below this, a fuzzy/LLM guess is never pre-selected in the mapping table —
# the dropdown defaults to "(none) - please choose" instead, so a human
# always makes the call rather than silently trusting a weak guess (even
# one that happens to be "confident" by method, like a too-permissive
# alias collision).
SUGGEST_MIN_CONFIDENCE = 0.70

CANONICAL_SCHEMAS = {
    "media_plan": {
        "line_name": {"required": True, "aliases": [
            "media", "line item", "line_item", "campaign", "name", "media name",
            "io name", "placement", "media plan line", "description"]},
        # "gross budget" is listed last on purpose: a gross/pre-fee figure
        # should never shadow a more specific "total"/"net" budget column
        # that also exists in the same file (see the preference rule in
        # map_columns' exact-match pass).
        "budget": {"required": True, "aliases": [
            "budget", "total budget", "net budget", "planned budget", "amount",
            "media budget", "cost", "gross budget"]},
        "currency": {"required": False, "aliases": ["currency", "curr", "ccy"]},
        "start_date": {"required": True, "aliases": [
            "start date", "start", "flight start", "begin date", "from date", "flight start date"]},
        "end_date": {"required": True, "aliases": [
            "end date", "end", "flight end", "finish date", "to date", "flight end date"]},
        "format": {"required": False, "aliases": [
            "format", "ad format", "creative format", "type", "format targeting", "format/targeting"]},
        "targeting": {"required": False, "aliases": ["targeting", "audience", "geo", "location", "target"]},
        "net_cpm": {"required": False, "aliases": ["net cpm", "cpm", "rate"]},
    },
    "dsp_export": {
        "line_name": {"required": True, "aliases": [
            "name", "io name", "line item name", "insertion order", "io", "insertion order name"]},
        "io_id": {"required": True, "aliases": [
            "io id", "insertion order id", "id", "line item id", "order id", "campaign id"]},
        "budget": {"required": True, "aliases": ["budget", "total budget", "amount", "budget amount"]},
        "currency": {"required": False, "aliases": ["currency", "curr", "ccy"]},
        "start_date": {"required": True, "aliases": ["start date", "flight start", "start"]},
        "end_date": {"required": True, "aliases": ["end date", "flight end", "end"]},
        "status": {"required": False, "aliases": ["status", "state"]},
        "spend_to_date": {"required": False, "aliases": [
            "spend to date", "spend", "delivered spend", "amount spent", "actual spend"]},
        "format": {"required": False, "aliases": ["format", "ad format", "creative format"]},
        "targeting": {"required": False, "aliases": ["targeting", "audience", "geo"]},
    },
    # Agency pacing tracker (specialists/agency_pacing.py): one setup row
    # per account+platform (flight dates, budget), one spend row per
    # account+platform+day.
    "pacing_setup": {
        "account": {"required": True, "aliases": [
            "campaign", "campaign name", "account name", "account", "advertiser"]},
        "start_date": {"required": True, "aliases": [
            "flight start date", "start date", "flight start", "start", "from", "begin", "begin date",
            "launch", "launch date"]},
        # "flight end date" is listed first for the same reason — without an
        # exact alias for it, "Flight End Date" previously lost pass-1 and
        # fell into fuzzy matching, where "Flight Spend" (sharing the
        # "flight " prefix) could out-score it against the "flight end" alias.
        "end_date": {"required": True, "aliases": [
            "flight end date", "end date", "flight end", "end", "to", "until", "campaign end",
            "finish", "finish date"]},
        "total_budget": {"required": True, "aliases": [
            "budgets flight budget", "total budget", "budget", "flight budget", "booked budget"]},
        # Stable ID, preferred over name-matching when both Setup and
        # Performance sheets carry it (see agency_pacing._join_key).
        "io_id": {"required": False, "aliases": [
            "io id", "insertion order id", "campaign id", "id", "line item id", "order id"]},
        # The full IO/line-item name — not used for joining within this
        # file (io_id already is), but needed to join against an external
        # report that uses a different IO number/name scheme entirely (see
        # specialists/performance_report.py's IO-number + format join key).
        "io_name": {"required": False, "aliases": [
            "io name", "insertion order name", "line item name", "line item"]},
        "platform": {"required": False, "aliases": ["platform", "channel", "dsp", "media"]},
        "market": {"required": False, "aliases": ["market", "country", "region"]},
        "brand": {"required": False, "aliases": ["brand"]},
        "target_cpa": {"required": False, "aliases": ["target cpa", "cpa target", "target cost per acquisition"]},
        "target_ctr": {"required": False, "aliases": ["target ctr", "ctr target", "target click through rate"]},
        # A cumulative "spend so far" figure living on the Setup sheet itself
        # (e.g. "Flight Spend") — used when there's no separate daily Spend
        # sheet at all (a snapshot file); see agency_pacing._spend_for.
        "spend_to_date": {"required": False, "aliases": [
            "flight spend", "spend to date", "spend", "delivered spend", "amount spent", "actual spend"]},
        # A single column holding both flight dates as a range ("01/12/2026
        # - 31/12/2026", "1-31 Dec 2026") instead of two separate columns —
        # optional because most files have start_date/end_date already;
        # normalize_setup only falls back to this when start/end didn't
        # parse on their own.
        "date_range": {"required": False, "aliases": [
            "flight", "flight dates", "dates", "campaign dates", "duration", "flight period"]},
    },
    "pacing_spend": {
        "day": {"required": True, "aliases": ["day", "date", "spend date"]},
        "account": {"required": True, "aliases": [
            "campaign", "campaign name", "account name", "account", "advertiser"]},
        "cost": {"required": True, "aliases": ["cost", "spend", "amount spent", "daily spend"]},
        "io_id": {"required": False, "aliases": [
            "io id", "insertion order id", "campaign id", "id", "line item id", "order id"]},
        "market": {"required": False, "aliases": ["market", "country", "region"]},
        "platform": {"required": False, "aliases": ["platform", "channel", "dsp", "media"]},
        "impressions": {"required": False, "aliases": ["impressions", "imps"]},
        "clicks": {"required": False, "aliases": ["clicks"]},
        "conversions": {"required": False, "aliases": ["conversions", "conv", "conversion"]},
    },
    # Optional incidents/labels sheet for evaluating the deterministic
    # anomaly detectors against a labelled replay (specialists/monitoring_agent.py).
    "pacing_incidents": {
        "account": {"required": True, "aliases": [
            "campaign", "campaign name", "account name", "account", "io id", "campaign id", "id"]},
        "date": {"required": True, "aliases": ["date", "day", "incident date"]},
        "anomaly_type": {"required": True, "aliases": [
            "anomaly type", "anomaly", "type", "label", "incident type"]},
        "platform": {"required": False, "aliases": ["platform", "channel", "dsp", "media"]},
    },
}


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def _best_fuzzy(norm_col: str, field: str, aliases: list[str]) -> float:
    candidates = [field] + aliases
    return max(difflib.SequenceMatcher(None, norm_col, _normalize(c)).ratio() for c in candidates)


def _sample_values(df: pd.DataFrame, col: str, n: int = 3) -> list:
    vals = df[col].dropna().head(n).tolist()
    return [str(v)[:40] for v in vals]


def _llm_map_leftovers(leftover_cols: list[str], leftover_fields: dict, df: pd.DataFrame) -> list[dict]:
    """Ask Haiku to map whatever exact+fuzzy matching couldn't resolve. Any
    result from this pass is capped below AUTO_ACCEPT_CONFIDENCE so it always
    needs human confirmation — an LLM guess is never auto-applied."""
    if not leftover_cols or not leftover_fields:
        return []

    from model.load import load_explain_model
    from strands import Agent

    col_desc = "\n".join(f"- {c!r}: sample values {_sample_values(df, c)}" for c in leftover_cols)
    field_desc = "\n".join(
        f"- {f}: {info['aliases'][0] if info['aliases'] else f}" for f, info in leftover_fields.items()
    )
    prompt = (
        f"Source columns still unmapped:\n{col_desc}\n\n"
        f"Canonical fields still needing a column:\n{field_desc}\n\n"
        "For each canonical field, name the single best-matching source column "
        "(exactly as given), or null if none fits at all. Reply with ONLY a JSON "
        "object mapping canonical_field -> source_column_or_null, no other text."
    )
    agent = Agent(model=load_explain_model(), system_prompt=(
        "You map spreadsheet column names to a canonical schema. Reply with "
        "strict JSON only, no markdown fences, no commentary."
    ))
    try:
        raw = str(agent(prompt)).strip()
        raw = re.sub(r"^```(json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        parsed = json.loads(raw)
    except Exception:
        return []

    results = []
    for field, col in parsed.items():
        if field in leftover_fields and col in leftover_cols:
            results.append({"canonical_field": field, "matched_column": col,
                             "confidence": 0.65, "method": "llm"})
    return results


def map_columns(df: pd.DataFrame, file_type: str) -> list[dict]:
    """Map df's columns onto CANONICAL_SCHEMAS[file_type]. Returns one entry
    per canonical field: {canonical_field, matched_column, confidence, method,
    required, needs_confirmation}. A column is used for at most one field."""
    schema = CANONICAL_SCHEMAS[file_type]
    source_cols = list(df.columns)
    used_cols: set[str] = set()
    results: dict[str, dict] = {}

    # Pass 1: exact match. For each field, consider every unclaimed column
    # that exactly matches one of its alias names, and prefer whichever
    # alias is listed earliest (more specific/trusted terms are listed
    # first per field — e.g. budget's "total budget"/"net budget" ahead of
    # "gross budget") rather than just the first matching column in file
    # order. This matters because a file can have more than one
    # plausible-looking column for the same field (a pre-fee "Gross
    # Budget" alongside the real "Total budget"), and column order alone
    # is not a reliable signal for which one is correct.
    for field, info in schema.items():
        names = [field.replace("_", " ")] + info["aliases"]
        normed_names = [_normalize(n) for n in names]
        best = None  # (alias_rank, col_order, col)
        for col_order, col in enumerate(source_cols):
            if col in used_cols:
                continue
            norm = _normalize(col)
            if norm in normed_names:
                alias_rank = normed_names.index(norm)
                if best is None or alias_rank < best[0]:
                    best = (alias_rank, col_order, col)
        if best is not None:
            results[field] = {"canonical_field": field, "matched_column": best[2],
                               "confidence": 1.0, "method": "exact"}
            used_cols.add(best[2])

    # Pass 2: fuzzy match among remaining columns/fields.
    remaining_fields = {f: i for f, i in schema.items() if f not in results}
    remaining_cols = [c for c in source_cols if c not in used_cols]
    scored = []
    for field, info in remaining_fields.items():
        for col in remaining_cols:
            score = _best_fuzzy(_normalize(col), field, info["aliases"])
            if score >= FUZZY_MIN_CONFIDENCE:
                scored.append((score, field, col))
    scored.sort(reverse=True)
    for score, field, col in scored:
        if field in results or col in used_cols:
            continue
        results[field] = {"canonical_field": field, "matched_column": col,
                           "confidence": round(score, 2), "method": "fuzzy"}
        used_cols.add(col)

    # Pass 3: Haiku for whatever's still unmapped.
    remaining_fields = {f: i for f, i in schema.items() if f not in results}
    remaining_cols = [c for c in source_cols if c not in used_cols]
    for r in _llm_map_leftovers(remaining_cols, remaining_fields, df):
        if r["canonical_field"] not in results and r["matched_column"] not in used_cols:
            results[r["canonical_field"]] = r
            used_cols.add(r["matched_column"])

    out = []
    for field, info in schema.items():
        entry = results.get(field, {"canonical_field": field, "matched_column": None,
                                     "confidence": 0.0, "method": "unmapped"})
        entry["required"] = info["required"]
        # A fuzzy/LLM guess below SUGGEST_MIN_CONFIDENCE is too weak to
        # pre-fill — keep it as a visible hint (suggested_column) but never
        # auto-select it, so "(none) - please choose" is what the human
        # actually sees and must act on.
        if entry["method"] in ("fuzzy", "llm") and entry["confidence"] < SUGGEST_MIN_CONFIDENCE:
            entry["suggested_column"] = entry["matched_column"]
            entry["suggested_confidence"] = entry["confidence"]
            entry["matched_column"] = None
        entry["needs_confirmation"] = (
            entry["matched_column"] is None and info["required"]
        ) or entry["confidence"] < AUTO_ACCEPT_CONFIDENCE
        out.append(entry)
    return out


def apply_mapping(df: pd.DataFrame, mapping: list[dict]) -> pd.DataFrame:
    """Rename df's columns to their confirmed canonical field names, keeping
    only mapped fields. Unmapped optional fields become all-null columns so
    downstream code can rely on every canonical column existing."""
    rename = {m["matched_column"]: m["canonical_field"] for m in mapping if m["matched_column"]}
    out = df.rename(columns=rename)[[c for c in rename.values()]].copy()
    for m in mapping:
        if m["canonical_field"] not in out.columns:
            out[m["canonical_field"]] = None
    return out
