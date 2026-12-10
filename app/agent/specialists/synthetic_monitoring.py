"""Phase 2 (anomaly half): SYNTHETIC daily delivery history for every Phase-1
matched line item, with labeled anomalies planted on purpose, plus detection
via rolling-baseline z-score + a Mahalanobis-distance multivariate check (the
ML component the brief asks for). Nothing here is real — no provided file
has day-by-day history,
only point-in-time snapshots — so this is clearly labeled SYNTHETIC
everywhere it surfaces, per PROJECT_BRIEF.md's "label observed vs projected"
governance rule.
"""
import hashlib
from datetime import date, timedelta

import numpy as np
import pandas as pd

N_DAYS = 30
ROLLING_WINDOW = 7
Z_THRESHOLD = 2.5
MULTIVARIATE_CONTAMINATION = 0.15  # matches the IsolationForest default this replaced
ANOMALY_TYPES = ["spend_spike", "underdelivery", "tracking_failure", "unusual_cpa", "unusual_ctr"]

ANOMALY_DESCRIPTIONS = {
    "spend_spike": "Daily spend jumped well above the rolling baseline.",
    "underdelivery": "Daily spend dropped well below the rolling baseline.",
    "tracking_failure": "Clicks stayed at a normal level but conversions dropped to zero.",
    "unusual_cpa": "Cost per acquisition moved sharply away from the rolling baseline.",
    "unusual_ctr": "Click-through rate moved sharply away from the rolling baseline.",
}


def _seed_for(io_id: str) -> int:
    return int(hashlib.sha256(io_id.encode()).hexdigest(), 16) % (2**31)


def _plan_anomalies(io_ids: list[str]) -> list[dict]:
    """Assign one of each of the 5 anomaly types round-robin across the
    matched line items, on non-overlapping days, so the answer key is
    deterministic given the same set of matched IOs.
    """
    plan = []
    per_io_count = {io_id: 0 for io_id in io_ids}
    for i, atype in enumerate(ANOMALY_TYPES):
        io_id = io_ids[i % len(io_ids)]
        day_index = 5 + per_io_count[io_id] * 7  # spread ~weekly apart, stays inside 0..29
        day_index = min(day_index, N_DAYS - 2)
        per_io_count[io_id] += 1
        plan.append({"io_id": io_id, "day_index": day_index, "anomaly_type": atype,
                     "description": ANOMALY_DESCRIPTIONS[atype]})
    return plan


def generate_synthetic_daily_history(matches: list[dict], io_df: pd.DataFrame,
                                      mp_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate N_DAYS of daily spend/impressions/clicks/conversions/CTR/CPA
    per matched line item, consistent with its real budget and flight, with
    5 labeled anomalies planted (one of each requested type). Returns
    (daily_df, answer_key_df).
    """
    matched = [m for m in matches if m["io_id"] and m["planned_budget"] > 0]
    io_ids = sorted({m["io_id"] for m in matched})
    if not io_ids:
        return pd.DataFrame(), pd.DataFrame()

    anomaly_plan = _plan_anomalies(io_ids)
    plan_by_io: dict[str, list[dict]] = {io_id: [] for io_id in io_ids}
    for a in anomaly_plan:
        plan_by_io[a["io_id"]].append(a)

    rows = []
    for m in matched:
        io_id = m["io_id"]
        io_row = io_df[io_df["Io Id"] == io_id].iloc[0]
        mp_row = mp_df[mp_df["mp_row_id"] == m["mp_row_id"]].iloc[0]
        budget, start = io_row["budget"], io_row["flight_start"]
        duration = (io_row["flight_end"] - start).days + 1
        cpm = float(mp_row["net_cpm"]) if pd.notna(mp_row["net_cpm"]) and mp_row["net_cpm"] else 100.0

        rng = np.random.default_rng(_seed_for(io_id))
        daily_budget = budget / duration
        base_spend = rng.normal(daily_budget, daily_budget * 0.12, N_DAYS).clip(min=0)
        base_ctr = rng.normal(0.006, 0.0008, N_DAYS).clip(min=0.001)
        base_conv_rate = rng.normal(0.04, 0.006, N_DAYS).clip(min=0.005)

        anomalies_here = {a["day_index"]: a["anomaly_type"] for a in plan_by_io[io_id]}

        for day_index in range(N_DAYS):
            spend = base_spend[day_index]
            impressions = spend / cpm * 1000
            clicks = impressions * base_ctr[day_index]
            conversions = clicks * base_conv_rate[day_index]

            atype = anomalies_here.get(day_index)
            if atype == "spend_spike":
                spend *= 3.2
                impressions = spend / cpm * 1000
                clicks = impressions * base_ctr[day_index]
                conversions = clicks * base_conv_rate[day_index]
            elif atype == "underdelivery":
                spend *= 0.12
                impressions = spend / cpm * 1000
                clicks = impressions * base_ctr[day_index]
                conversions = clicks * base_conv_rate[day_index]
            elif atype == "tracking_failure":
                conversions = 0.0  # clicks/impressions/spend stay normal
            elif atype == "unusual_cpa":
                conversions *= 0.15  # clicks/spend stay normal -> CPA spikes
            elif atype == "unusual_ctr":
                clicks *= 5.0  # impressions/spend stay normal -> CTR spikes
                conversions = clicks * base_conv_rate[day_index]

            ctr = clicks / impressions if impressions else 0.0
            cpa = (spend / conversions) if conversions > 0 else None

            rows.append({
                "io_id": io_id, "mp_row_id": m["mp_row_id"], "day_index": day_index,
                "date": (start + timedelta(days=day_index)).isoformat(),
                "spend": round(float(spend), 2), "impressions": round(float(impressions)),
                "clicks": round(float(clicks)), "conversions": round(float(conversions), 2),
                "ctr": round(float(ctr), 5), "cpa": round(float(cpa), 2) if cpa is not None else None,
                "is_synthetic": True,
            })

    daily_df = pd.DataFrame(rows)
    answer_key_df = pd.DataFrame([
        {**a, "date": (io_df[io_df["Io Id"] == a["io_id"]].iloc[0]["flight_start"]
                       + timedelta(days=a["day_index"])).isoformat()}
        for a in anomaly_plan
    ])
    return daily_df, answer_key_df


# ---- Detection: rolling-baseline z-score + Isolation Forest -----------------

def _zscore_flags(series: pd.Series) -> pd.Series:
    """Rolling mean/std over the trailing window, excluding the current day,
    so a planted anomaly can't inflate its own baseline."""
    baseline_mean = series.shift(1).rolling(ROLLING_WINDOW, min_periods=3).mean()
    baseline_std = series.shift(1).rolling(ROLLING_WINDOW, min_periods=3).std().replace(0, np.nan)
    z = (series - baseline_mean) / baseline_std
    return z


def _isolation_forest_flags(df: pd.DataFrame) -> pd.Series:
    """Flags the most multivariate-outlying days across spend/ctr/clicks/cpa
    jointly, by Mahalanobis distance from the group's mean — a dependency-
    free stand-in for the IsolationForest-based score this replaced (same
    ~MULTIVARIATE_CONTAMINATION fraction flagged), dropping the scipy/
    scikit-learn dependency (~160MB) that pushed the AgentCore deploy
    artifact over its 250MB size limit."""
    features = df[["spend", "ctr", "clicks"]].copy()
    features["cpa_filled"] = df["cpa"].fillna(features["spend"].max() * 2)  # tracking failures -> sentinel-high CPA
    if len(features) < 8:
        return pd.Series(False, index=df.index)
    values = features.to_numpy(dtype=float)
    centered = values - values.mean(axis=0)
    cov = np.cov(values, rowvar=False)
    inv_cov = np.linalg.pinv(cov)
    distances = np.sqrt(np.einsum("ij,jk,ik->i", centered, inv_cov, centered))
    threshold = np.quantile(distances, 1 - MULTIVARIATE_CONTAMINATION)
    return pd.Series(distances >= threshold, index=df.index)


def detect_anomalies(daily_df: pd.DataFrame) -> list[dict]:
    """Flag anomalous days per line item, then group consecutive/repeat
    flags of the same type into one finding per (io_id, anomaly_type) with
    first_seen, last_seen, and count — never one finding per day.
    """
    if daily_df.empty:
        return []

    flagged_days = []
    for io_id, grp in daily_df.groupby("io_id"):
        grp = grp.sort_values("day_index").reset_index(drop=True)

        spend_z = _zscore_flags(grp["spend"])
        ctr_z = _zscore_flags(grp["ctr"])
        cpa_z = _zscore_flags(grp["cpa"].bfill().ffill())
        tracking_fail = (grp["clicks"] > grp["clicks"].median() * 0.3) & (grp["conversions"] == 0)
        iso_flags = _isolation_forest_flags(grp)

        for i, row in grp.iterrows():
            day_types = []
            if tracking_fail.iloc[i]:
                day_types.append("tracking_failure")
            elif pd.notna(spend_z.iloc[i]) and abs(spend_z.iloc[i]) > Z_THRESHOLD:
                day_types.append("spend_spike" if spend_z.iloc[i] > 0 else "underdelivery")
            if pd.notna(ctr_z.iloc[i]) and abs(ctr_z.iloc[i]) > Z_THRESHOLD and "tracking_failure" not in day_types:
                day_types.append("unusual_ctr")
            if pd.notna(cpa_z.iloc[i]) and abs(cpa_z.iloc[i]) > Z_THRESHOLD and "tracking_failure" not in day_types:
                day_types.append("unusual_cpa")
            if not day_types and iso_flags.iloc[i]:
                day_types.append("multivariate_anomaly")

            for t in day_types:
                flagged_days.append({
                    "io_id": io_id, "mp_row_id": row["mp_row_id"], "day_index": int(row["day_index"]),
                    "date": row["date"], "anomaly_type": t,
                    "spend": row["spend"], "impressions": row["impressions"], "clicks": row["clicks"],
                    "conversions": row["conversions"], "ctr": row["ctr"], "cpa": row["cpa"],
                })

    if not flagged_days:
        return []

    flagged_df = pd.DataFrame(flagged_days)
    findings = []
    for (io_id, atype), grp in flagged_df.groupby(["io_id", "anomaly_type"]):
        grp = grp.sort_values("date")
        first, last = grp.iloc[0], grp.iloc[-1]
        findings.append({
            "io_id": io_id, "mp_row_id": first["mp_row_id"], "anomaly_type": atype,
            "description": ANOMALY_DESCRIPTIONS.get(atype, "Unusual multivariate pattern flagged by Isolation Forest."),
            "first_seen": grp["date"].min(), "last_seen": grp["date"].max(), "count": len(grp),
            "evidence_days": grp[["date", "spend", "impressions", "clicks", "conversions", "ctr", "cpa"]].to_dict("records"),
            "detector": "rolling z-score (window=7, threshold=2.5)" if atype != "multivariate_anomaly" else "Isolation Forest",
        })
    return findings


def evaluate_detection(findings: list[dict], answer_key: pd.DataFrame) -> dict:
    """Score detected findings against the planted answer key: did we catch
    each planted anomaly (by io_id + type), anywhere in its finding's date range."""
    if answer_key.empty:
        return {"status": "no_answer_key"}

    hits, misses = [], []
    for _, truth in answer_key.iterrows():
        match = next((f for f in findings if f["io_id"] == truth["io_id"] and f["anomaly_type"] == truth["anomaly_type"]
                      and f["first_seen"] <= truth["date"] <= f["last_seen"]), None)
        (hits if match else misses).append(truth.to_dict())

    detected_types = {(f["io_id"], f["anomaly_type"]) for f in findings}
    planted_types = {(r["io_id"], r["anomaly_type"]) for _, r in answer_key.iterrows()}
    false_positives = [f for f in findings if (f["io_id"], f["anomaly_type"]) not in planted_types]

    return {
        "status": "ok", "planted": len(answer_key), "caught": len(hits), "missed": len(misses),
        "misses": misses, "false_positives": [{"io_id": f["io_id"], "anomaly_type": f["anomaly_type"]} for f in false_positives],
    }


# ---- Recommend action (Sonnet), no approval wiring yet ---------------------

_FALLBACK_RECOMMENDATIONS = {
    "spend_spike": ("A bid, budget cap, or targeting change likely widened delivery eligibility, "
                     "or invalid traffic inflated impressions.",
                     "Review recent setting changes on this line and consider capping daily spend "
                     "until the spike is explained."),
    "underdelivery": ("Bid too low, budget cap too tight, or inventory/targeting restrictions are "
                       "limiting delivery.",
                       "Loosen bid or targeting constraints, or escalate to the trafficker if "
                       "inventory availability is the bottleneck."),
    "tracking_failure": ("A conversion tag/Floodlight firing issue or broken landing page — not a "
                          "real demand drop, since clicks stayed normal.",
                          "Verify the Floodlight tag and landing page are live before changing bids "
                          "or budget on this line."),
    "unusual_cpa": ("Conversion volume moved relative to spend — possibly a landing page issue, "
                     "audience fatigue, or a tracking undercount.",
                     "Check for a concurrent tracking_failure finding on this line; if tracking is "
                     "healthy, review the landing page and audience fatigue."),
    "unusual_ctr": ("Creative fatigue, a bid/placement change surfacing different inventory, or "
                     "click fraud.",
                     "Review creative rotation and placement mix; check for bot traffic if CTR "
                     "spiked sharply."),
    "multivariate_anomaly": ("Isolation Forest flagged an unusual combination of spend/CTR/CPA that "
                              "no single metric threshold caught on its own.",
                              "Review this period's full delivery profile manually before acting."),
}


def recommend_action(finding: dict) -> dict:
    """Ask Sonnet for a likely cause + recommended action for one grouped
    finding. Falls back to a deterministic template if the model call fails
    — the action feed must never go blank just because Bedrock is briefly
    unavailable. This does NOT queue or approve anything; Phase 3 wires that.
    """
    fallback_cause, fallback_action = _FALLBACK_RECOMMENDATIONS.get(
        finding["anomaly_type"], ("Unclear from the data alone.", "Needs manual review.")
    )
    try:
        import json

        from model.load import load_model
        from specialists.llm_resilience import call_with_retry
        from strands import Agent

        agent = Agent(
            model=load_model(),
            system_prompt=(
                "You are a campaign monitoring analyst. Given one grouped anomaly finding for a "
                "DSP line item, reply with ONLY a JSON object: "
                '{"likely_cause": "<one sentence>", "recommended_action": "<one sentence, concrete>"}. '
                "No markdown, no extra text."
            ),
        )
        prompt = (
            f"Anomaly type: {finding['anomaly_type']}\n"
            f"Line item (Io Id): {finding['io_id']}\n"
            f"First seen: {finding['first_seen']}, last seen: {finding['last_seen']}, "
            f"occurred on {finding['count']} day(s)\n"
            f"Sample day evidence: {finding['evidence_days'][0]}\n"
        )
        raw = str(call_with_retry(agent, prompt)).strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("Model reply had no JSON object")
        parsed = json.loads(raw[start:end + 1])
        cause = parsed.get("likely_cause")
        action = parsed.get("recommended_action")
        if not isinstance(cause, str) or not isinstance(action, str) or not cause.strip() or not action.strip():
            raise ValueError("Model reply missing required string fields")
        return {
            "likely_cause": cause,
            "recommended_action": action,
            "generated_by": "Sonnet",
        }
    except Exception:
        return {"likely_cause": fallback_cause, "recommended_action": fallback_action, "generated_by": "fallback template (model call failed)"}


def run_monitoring(run_id: str = "provided-files", matches: list[dict] | None = None,
                    io_df: pd.DataFrame | None = None, mp_df: pd.DataFrame | None = None) -> dict:
    """Phase 2 entry point: reuse Phase 1's matches, generate the SYNTHETIC
    30-day history with planted anomalies, detect + group findings, get a
    recommendation per finding, and persist everything. No approval wiring.

    matches/io_df/mp_df let callers outside the real-provided-files path
    (the generic pipeline) pass their own canonical match/DSP/MP data instead
    of re-reading provided_data's hardcoded real files.
    """
    from db import get_conn, init_schema
    from specialists import provided_data

    init_schema()
    if matches is None:
        conn = get_conn()
        matches = conn.execute(
            "SELECT * FROM provided_mp_dsp_match WHERE run_id = ?", [run_id]
        ).fetchdf().to_dict("records")
        conn.close()
    if io_df is None or mp_df is None:
        dsp = provided_data.load_dsp_export()
        io_df = io_df if io_df is not None else dsp["io"]
        mp_df = mp_df if mp_df is not None else provided_data.load_media_plan()

    daily_df, answer_key_df = generate_synthetic_daily_history(matches, io_df, mp_df)
    findings = detect_anomalies(daily_df)
    for f in findings:
        rec = recommend_action(f)
        f["likely_cause"] = rec["likely_cause"]
        f["recommended_action"] = rec["recommended_action"]
    evaluation = evaluate_detection(findings, answer_key_df)

    conn = get_conn()
    conn.execute("DELETE FROM synthetic_daily_history WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM synthetic_answer_key WHERE run_id = ?", [run_id])
    conn.execute("DELETE FROM monitoring_findings WHERE run_id = ?", [run_id])
    for _, r in daily_df.iterrows():
        conn.execute(
            "INSERT INTO synthetic_daily_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [r["io_id"], r["mp_row_id"], int(r["day_index"]), r["date"], r["spend"], r["impressions"],
             r["clicks"], r["conversions"], r["ctr"], r["cpa"], bool(r["is_synthetic"]), run_id],
        )
    for _, r in answer_key_df.iterrows():
        conn.execute(
            "INSERT INTO synthetic_answer_key VALUES (?, ?, ?, ?, ?, ?)",
            [r["io_id"], int(r["day_index"]), r["date"], r["anomaly_type"], r["description"], run_id],
        )
    import json as _json
    for f in findings:
        conn.execute(
            "INSERT INTO monitoring_findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [f["io_id"], f["mp_row_id"], f["anomaly_type"], f["description"], f["first_seen"], f["last_seen"],
             f["count"], f["detector"], _json.dumps(f["evidence_days"], default=str),
             f["likely_cause"], f["recommended_action"], run_id],
        )
    conn.close()

    return {
        "status": "ok", "synthetic": True, "daily_rows": len(daily_df),
        "answer_key": answer_key_df.to_dict("records"), "findings": findings, "evaluation": evaluation,
    }
