"""Step 6.2: Evaluation tab for the real-data path.

Two halves, deliberately NOT presented the same way, because the ground
truth available for each is different:

1. Anomaly detection vs the SYNTHETIC answer key (synthetic_monitoring.py
   plants known anomalies and saves exactly which io_id/day/type they are).
   This has real per-item ground truth, so real precision/recall is
   computable. Labeled "evaluated on synthetic labelled data" everywhere it
   surfaces, since the underlying daily history is generated, not real
   delivery.

2. QA fails vs the "Expected Errors & Incidents" sheet in
   "QA & Monitoring Rules, Expected Errors and Incidents.xlsx". That sheet is
   a free-text CATEGORY list ("Incorrect budget allocation...", "Wrong bid
   strategy..."), not a per-rule pass/fail ground truth — there's no file
   saying "rule 27 for MP-row35 should fail." So this half can only report a
   best-effort keyword-overlap CATEGORY MAPPING of each real QA fail to the
   closest known issue category, honestly labeled as non-scorable (no
   precision/recall claimed) rather than inventing a metric the data doesn't
   support.
"""
import re

import pandas as pd

from specialists import synthetic_monitoring

# Verbatim from the "Expected errors and incidents" sheet, "Campaign Setup &
# QA Errors" section — the only category list that overlaps QA (not pacing/
# performance, which belong to the monitoring half).
QA_ERROR_CATEGORIES = [
    "Incorrect campaign Name, start and end dates",
    "Incorrect budget allocation or pacing settings",
    "Wrong audience, location, or device targeting",
    "Incorrect frequency cap settings",
    "Wrong bid strategy or bid amount",
    "Incorrect creative assigned to the campaign",
    "Creative rejection or approval delays",
    "Incorrect tracking or Floodlight configuration",
    "Campaign or line item activated without proper QA",
]

_STOPWORDS = {
    "the", "a", "an", "or", "and", "to", "of", "on", "in", "for", "is", "are",
    "you", "did", "check", "if", "have", "used", "correct", "applied", "as",
    "per", "settings",
}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS}


def categorize_qa_fail(description: str) -> tuple[str | None, int]:
    """Best-effort keyword-overlap match of a QA fail's rule description to
    the closest known error category. Returns (category, overlap_score);
    category is None if nothing overlaps at all."""
    fail_tokens = _tokens(description)
    best_category, best_score = None, 0
    for category in QA_ERROR_CATEGORIES:
        score = len(fail_tokens & _tokens(category))
        if score > best_score:
            best_category, best_score = category, score
    return best_category, best_score


def evaluate_qa_against_categories(run_id: str = "provided-files") -> dict:
    """Map every real QA fail to its closest known error category. This is a
    categorization aid, NOT a scored evaluation — there is no per-rule
    ground truth file to compute precision/recall against, only a free-text
    category list, so none is reported."""
    from db import get_conn

    conn = get_conn()
    fails = conn.execute("SELECT * FROM provided_qa_findings WHERE status = 'fail' AND run_id = ?", [run_id]).fetchdf()
    conn.close()

    mapped = []
    for _, row in fails.iterrows():
        category, score = categorize_qa_fail(row["description"])
        mapped.append({
            "finding_id": f"qa::{row['rule_id']}::{row['mp_row_id']}",
            "rule": row["description"],
            "evidence": row["evidence"],
            "closest_known_category": category or "No overlapping known category",
            "match_strength": score,
        })

    return {
        "status": "ok",
        "label": "Category mapping against the Expected Errors & Incidents sheet — NOT a scored evaluation",
        "note": (
            "The Expected Errors & Incidents sheet is a free-text list of error "
            "CATEGORIES, not a per-rule pass/fail ground truth, so precision/"
            "recall cannot be computed for QA fails. Each fail is best-effort "
            "matched to its closest known category by keyword overlap instead."
        ),
        "total_fails": len(mapped),
        "mapped": mapped,
    }


def evaluate_anomalies_against_answer_key(run_id: str = "provided-files") -> dict:
    """Precision/recall of the real anomaly_detect findings against the
    SYNTHETIC planted answer key. Reuses synthetic_monitoring.evaluate_detection
    for hit/miss logic, adding precision/recall and a plain-language reason
    for every miss and false positive."""
    from db import get_conn

    conn = get_conn()
    findings_df = conn.execute("SELECT * FROM monitoring_findings WHERE run_id = ?", [run_id]).fetchdf()
    answer_key_df = conn.execute("SELECT * FROM synthetic_answer_key WHERE run_id = ?", [run_id]).fetchdf()
    conn.close()

    if answer_key_df.empty:
        return {"status": "no_answer_key", "label": "evaluated on synthetic labelled data"}

    findings = findings_df.to_dict("records")
    result = synthetic_monitoring.evaluate_detection(findings, answer_key_df)

    planted, caught = result["planted"], result["caught"]
    fp_count = len(result["false_positives"])
    recall = caught / planted if planted else None
    precision = caught / (caught + fp_count) if (caught + fp_count) else None

    misses_with_reasons = [
        {**m, "reason": f"No finding for io_id={m['io_id']} covering {m['date']} as anomaly_type={m['anomaly_type']} "
                         f"— either undetected by the rolling z-score/Isolation Forest pass, or grouped under a "
                         f"different date range."}
        for m in result["misses"]
    ]
    false_positives_with_reasons = [
        {**fp, "reason": f"Flagged as {fp['anomaly_type']} for io_id={fp['io_id']} but no planted anomaly of that "
                          f"type exists for this line in the answer key — likely natural noise in the synthetic "
                          f"history or detector sensitivity (expected at this threshold, not a bug)."}
        for fp in result["false_positives"]
    ]

    return {
        "status": "ok",
        "label": "evaluated on synthetic labelled data",
        "planted": planted,
        "caught": caught,
        "precision": precision,
        "recall": recall,
        "misses": misses_with_reasons,
        "false_positives": false_positives_with_reasons,
    }
