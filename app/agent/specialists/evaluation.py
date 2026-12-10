from db import get_conn


def evaluate_detection_accuracy() -> dict:
    """Compare detected findings against the known injected ground-truth setup
    errors and score detection accuracy (precision/recall per error type).
    """
    conn = get_conn()
    ground_truth = conn.execute(
        "SELECT DISTINCT line_item_id, error_type FROM ground_truth_errors"
    ).fetchdf()
    detected = conn.execute(
        "SELECT DISTINCT line_item_id, error_type FROM findings"
    ).fetchdf()
    conn.close()

    gt_set = {(r["line_item_id"], r["error_type"]) for _, r in ground_truth.iterrows()}
    det_set = {(r["line_item_id"], r["error_type"]) for _, r in detected.iterrows()}

    true_positives = gt_set & det_set
    false_positives = det_set - gt_set
    false_negatives = gt_set - det_set

    precision = len(true_positives) / len(det_set) if det_set else 0.0
    recall = len(true_positives) / len(gt_set) if gt_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "ground_truth_count": len(gt_set),
        "detected_count": len(det_set),
        "true_positives": [{"line_item_id": li, "error_type": e} for li, e in true_positives],
        "false_positives": [{"line_item_id": li, "error_type": e} for li, e in false_positives],
        "false_negatives": [{"line_item_id": li, "error_type": e} for li, e in false_negatives],
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1": round(f1, 2),
    }
