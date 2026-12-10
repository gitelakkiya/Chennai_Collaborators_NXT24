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

CANONICAL_SCHEMAS = {
    "media_plan": {
        "line_name": {"required": True, "aliases": [
            "media", "line item", "line_item", "campaign", "name", "media name",
            "io name", "placement", "media plan line", "description"]},
        "budget": {"required": True, "aliases": [
            "budget", "total budget", "planned budget", "amount", "net budget",
            "media budget", "gross budget", "cost"]},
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

    # Pass 1: exact match.
    for col in source_cols:
        norm = _normalize(col)
        for field, info in schema.items():
            if field in results:
                continue
            names = [field.replace("_", " ")] + info["aliases"]
            if norm in {_normalize(n) for n in names}:
                results[field] = {"canonical_field": field, "matched_column": col,
                                   "confidence": 1.0, "method": "exact"}
                used_cols.add(col)
                break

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
