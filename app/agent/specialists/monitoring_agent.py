"""Deterministic performance monitoring agent (N11 benchmark, Phases
3-4): daily CTR/CPC/CPA/CVR metrics, rolling-baseline anomaly detection
(spend spike/drop, underdelivery, tracking failure, CTR/CPA anomalies),
grouped into one incident per campaign+type, with severity and an
estimated money-at-risk, feeding evidence-based recommendations. Every
number here is a deterministic rule — no LLM is involved in detection,
severity, or the recommended numbers; an LLM (if used at all, see
orchestrator.py) only phrases the same facts in plain language.
"""
from datetime import date, timedelta

import pandas as pd

from specialists import agency_pacing

MIN_BASELINE_DAYS = 5
BASELINE_WINDOW = 7
ROBUST_Z_SCALE = 1.4826  # scales MAD to approximate a normal-distribution stdev

ANOMALY_TYPES = [
    "spend_spike", "spend_drop", "underdelivery", "tracking_failure", "ctr_anomaly", "cpa_anomaly",
]


# ---- Daily metrics (deterministic, divide-by-zero safe) -------------------

def _safe_ratio(num, den):
    if num is None or den is None or pd.isna(num) or pd.isna(den) or den == 0:
        return None
    return num / den


def compute_daily_metrics(performance_df: pd.DataFrame) -> pd.DataFrame:
    """Per-row CTR/CPC/CPA/CVR from whatever optional columns are present.
    None (rendered as "-" by the dashboard) when an input is missing or
    the denominator is zero — never a crash, never a fabricated 0."""
    df = performance_df.copy()
    for col in ("impressions", "clicks", "conversions"):
        if col not in df.columns:
            df[col] = None
    df["ctr"] = [_safe_ratio(c, i) for c, i in zip(df["clicks"], df["impressions"])]
    df["cpc"] = [_safe_ratio(cost, c) for cost, c in zip(df["cost"], df["clicks"])]
    df["cpa"] = [_safe_ratio(cost, cv) for cost, cv in zip(df["cost"], df["conversions"])]
    df["cvr"] = [_safe_ratio(cv, c) for cv, c in zip(df["conversions"], df["clicks"])]
    return df


def _robust_z(value: float, baseline_values: list) -> tuple[float | None, float | None]:
    """Median + MAD (scaled) robust z-score — resistant to one outlier
    dragging the baseline, unlike mean/stdev. Returns (z, median), or
    (None, None) when there aren't enough clean baseline days yet
    ("insufficient history" rather than a guess)."""
    vals = [v for v in baseline_values if v is not None and pd.notna(v)]
    if len(vals) < MIN_BASELINE_DAYS:
        return None, None
    s = pd.Series(vals, dtype="float64")
    median = float(s.median())
    mad = float((s - median).abs().median())
    if mad == 0:
        z = 0.0 if value == median else (float("inf") if value > median else float("-inf"))
    else:
        z = (value - median) / (mad * ROBUST_Z_SCALE)
    return z, median


# ---- Per-day flagging -------------------------------------------------------

def _flag_day(campaign: dict, day_row: pd.Series, baseline: pd.DataFrame, flight_status: str) -> list[dict]:
    """Evaluate every detector for one campaign-day against its own
    trailing baseline. Returns 0+ flags (a day can trip more than one
    detector, e.g. a spend spike AND a CPA anomaly on the same day)."""
    flags = []

    def _flag(anomaly_type, value, baseline_median, z, note):
        flags.append({
            "account": campaign["account"], "platform": campaign.get("platform"),
            "io_id": campaign.get("io_id"), "market": campaign.get("market"),
            "date": day_row["day"], "anomaly_type": anomaly_type, "value": value,
            "baseline_median": baseline_median, "z_score": z, "note": note,
        })

    cost_baseline = baseline["cost"].tolist()
    if len(cost_baseline) >= MIN_BASELINE_DAYS:
        z, median = _robust_z(day_row["cost"], cost_baseline)
        if z is not None:
            if z > 3 or (median and day_row["cost"] > 2 * median):
                _flag("spend_spike", day_row["cost"], median, z, f"Cost {day_row['cost']:.2f} vs baseline {median:.2f}")
            elif z < -3 or (median and day_row["cost"] < 0.3 * median) or \
                    (day_row["cost"] == 0 and flight_status == "Live"):
                _flag("spend_drop", day_row["cost"], median, z, f"Cost {day_row['cost']:.2f} vs baseline {median:.2f}")
    # else: insufficient history for spend detectors on this day — silently
    # skipped (surfaced once per campaign by the caller, not per day).

    clicks_ok = pd.notna(day_row.get("clicks"))
    conversions_ok = pd.notna(day_row.get("conversions"))
    if clicks_ok and conversions_ok:
        clicks_baseline = baseline["clicks"].dropna().tolist() if "clicks" in baseline.columns else []
        clicks_z, clicks_median = (_robust_z(day_row["clicks"], clicks_baseline)
                                    if len(clicks_baseline) >= MIN_BASELINE_DAYS else (None, None))
        clicks_in_normal_range = clicks_z is None or abs(clicks_z) < 2
        if day_row["conversions"] == 0 and day_row["clicks"] > 0 and clicks_in_normal_range:
            _flag("tracking_failure", 0, clicks_median, clicks_z,
                  f"{day_row['clicks']:.0f} clicks but 0 conversions — possible tag/Floodlight issue")
        elif clicks_median and clicks_in_normal_range:
            conv_baseline = baseline["conversions"].dropna().tolist() if "conversions" in baseline.columns else []
            if len(conv_baseline) >= MIN_BASELINE_DAYS:
                conv_z, conv_median = _robust_z(day_row["conversions"], conv_baseline)
                if conv_median and day_row["conversions"] < 0.2 * conv_median:
                    _flag("tracking_failure", day_row["conversions"], conv_median, conv_z,
                          f"Conversions down {(1 - day_row['conversions'] / conv_median) * 100:.0f}% "
                          f"with stable clicks — possible tracking issue")

    if pd.notna(day_row.get("ctr")):
        ctr_baseline = baseline["ctr"].dropna().tolist() if "ctr" in baseline.columns else []
        target_ctr = campaign.get("target_ctr")
        reference = None
        if len(ctr_baseline) >= MIN_BASELINE_DAYS:
            z, median = _robust_z(day_row["ctr"], ctr_baseline)
            reference = median
            if z is not None and (abs(z) > 3 or (median and abs(day_row["ctr"] - median) / median > 0.4)):
                _flag("ctr_anomaly", day_row["ctr"], median, z,
                      f"CTR {day_row['ctr']:.2%} vs baseline {median:.2%}")
                reference = None  # already flagged vs baseline; don't double-flag vs target too
        if reference is None and target_ctr and len(ctr_baseline) < MIN_BASELINE_DAYS:
            if abs(day_row["ctr"] - target_ctr) / target_ctr > 0.4:
                _flag("ctr_anomaly", day_row["ctr"], target_ctr, None,
                      f"CTR {day_row['ctr']:.2%} vs target {target_ctr:.2%}")

    if pd.notna(day_row.get("cpa")):
        cpa_baseline = baseline["cpa"].dropna().tolist() if "cpa" in baseline.columns else []
        target_cpa = campaign.get("target_cpa")
        reference = None
        if len(cpa_baseline) >= MIN_BASELINE_DAYS:
            z, median = _robust_z(day_row["cpa"], cpa_baseline)
            reference = median
            if z is not None and (z > 3 or (median and day_row["cpa"] > 1.4 * median)):
                _flag("cpa_anomaly", day_row["cpa"], median, z,
                      f"CPA {day_row['cpa']:.2f} vs baseline {median:.2f}")
                reference = None
        if reference is None and target_cpa and len(cpa_baseline) < MIN_BASELINE_DAYS:
            if day_row["cpa"] > 1.4 * target_cpa:
                _flag("cpa_anomaly", day_row["cpa"], target_cpa, None,
                      f"CPA {day_row['cpa']:.2f} vs target {target_cpa:.2f}")

    return flags


def detect_flags(setup_rows: list[dict], performance_df: pd.DataFrame, as_of: date,
                  window: int = BASELINE_WINDOW) -> list[dict]:
    """Day-level flags for every live campaign in Setup, against that
    campaign's own trailing baseline (joined on ID when available, else
    account+platform — same join agency_pacing.compute_pacing_table
    uses). A campaign with no performance rows, or fewer than
    MIN_BASELINE_DAYS of history, simply produces no flags for the
    detectors that need a baseline — never an error."""
    clean = agency_pacing.normalize_spend(performance_df)
    metrics = compute_daily_metrics(clean)
    flags = []
    for s in setup_rows:
        campaign_rows = agency_pacing._spend_for(metrics, s["account"], s.get("platform"), s.get("io_id"))
        if campaign_rows.empty:
            continue
        series = campaign_rows.sort_values("day").reset_index(drop=True)
        flight_status = agency_pacing._flight_status(as_of, s["start_date"], s["end_date"]) \
            if s.get("start_date") and s.get("end_date") else "Live"
        for i in range(len(series)):
            baseline = series.iloc[max(0, i - window):i]
            flags.extend(_flag_day(s, series.loc[i], baseline, flight_status))
    return flags


# ---- Grouping consecutive flagged days into one incident per campaign+type

def group_into_incidents(flags: list[dict], setup_by_key: dict) -> list[dict]:
    """Collapse consecutive flagged days of the same campaign+type into
    ONE incident (first/last date, days affected, peak value) — per the
    ask, never one card per day."""
    by_group: dict[tuple, list[dict]] = {}
    for f in flags:
        key = (agency_pacing._clean_key(f.get("io_id")) or
               f"{agency_pacing._clean_key(f['account'])}|{agency_pacing._clean_key(f.get('platform'))}",
               f["anomaly_type"])
        by_group.setdefault(key, []).append(f)

    incidents = []
    for (campaign_key, anomaly_type), day_flags in by_group.items():
        day_flags.sort(key=lambda f: f["date"])
        run = [day_flags[0]]
        for f in day_flags[1:]:
            if (f["date"] - run[-1]["date"]).days <= 1:
                run.append(f)
            else:
                incidents.append(_build_incident(run, anomaly_type, setup_by_key.get(campaign_key)))
                run = [f]
        incidents.append(_build_incident(run, anomaly_type, setup_by_key.get(campaign_key)))
    return incidents


def _money_at_risk(anomaly_type: str, run: list[dict]) -> tuple[float, str]:
    """Estimated dollars wasted or under-delivered across the incident's
    days — the exact formula a hover tooltip should show."""
    if anomaly_type == "spend_spike":
        amount = sum(max(0, f["value"] - (f["baseline_median"] or 0)) for f in run)
        return round(amount, 2), "Sum of (daily cost − baseline median cost) over the incident's days"
    if anomaly_type in ("spend_drop", "underdelivery"):
        amount = sum(max(0, (f["baseline_median"] or 0) - f["value"]) for f in run)
        return round(amount, 2), "Sum of (baseline median cost − daily cost) over the incident's days — estimated under-delivered spend"
    if anomaly_type == "cpa_anomaly":
        amount = sum(max(0, (f["value"] - (f["baseline_median"] or 0))) for f in run if f["value"])
        return round(amount, 2), "Sum of (daily CPA − baseline CPA) — estimated extra cost per conversion, not scaled by volume"
    return 0.0, "No direct spend impact estimated for this anomaly type"


def _severity(z_scores: list, money_at_risk: float, total_budget: float | None) -> str:
    """High/Medium/Low from deviation size and money at risk relative to
    the campaign's own budget — a $50 spike on a $500 flight matters more
    than on a $50,000 one."""
    max_abs_z = max((abs(z) for z in z_scores if z is not None and not pd.isna(z)), default=0)
    budget_ratio = (money_at_risk / total_budget) if total_budget else 0
    if max_abs_z >= 5 or budget_ratio >= 0.10:
        return "High"
    if max_abs_z >= 3 or budget_ratio >= 0.03 or money_at_risk >= 100:
        return "Medium"
    return "Low"


def _build_incident(run: list[dict], anomaly_type: str, campaign: dict | None) -> dict:
    money_at_risk, formula = _money_at_risk(anomaly_type, run)
    total_budget = campaign.get("total_budget") if campaign else None
    peak = max(run, key=lambda f: abs(f["value"]) if f["value"] is not None else 0)
    return {
        "account": run[0]["account"], "platform": run[0].get("platform"), "io_id": run[0].get("io_id"),
        "market": run[0].get("market"), "anomaly_type": anomaly_type,
        "first_date": run[0]["date"], "last_date": run[-1]["date"], "days_affected": len(run),
        "peak_value": peak["value"], "baseline_median": peak["baseline_median"],
        "severity": _severity([f["z_score"] for f in run], money_at_risk, total_budget),
        "money_at_risk": money_at_risk, "money_at_risk_formula": formula,
        "evidence": [{"date": f["date"], "value": f["value"], "baseline_median": f["baseline_median"],
                      "z_score": f["z_score"], "note": f["note"]} for f in run],
    }


def detect_monitoring_anomalies(setup_rows: list[dict], performance_df: pd.DataFrame, as_of: date,
                                 window: int = BASELINE_WINDOW) -> list[dict]:
    """Entry point: day-level flags -> grouped incidents, one per
    campaign+anomaly-type, sorted by severity then money at risk."""
    setup_by_key = {agency_pacing._join_key(s)[1]: s for s in setup_rows}
    flags = detect_flags(setup_rows, performance_df, as_of, window)
    incidents = group_into_incidents(flags, setup_by_key)
    severity_rank = {"High": 0, "Medium": 1, "Low": 2}
    incidents.sort(key=lambda i: (severity_rank.get(i["severity"], 3), -i["money_at_risk"]))
    return incidents


# ---- Underdelivery/overspend incidents, sourced from Phase 2's pacing -----

def build_underdelivery_incidents(pacing_rows: list[dict]) -> list[dict]:
    """Underdelivery/overspend-risk rows from the pacing table (Phase 2),
    reshaped into the same incident shape as the anomaly detectors above
    so they land in the same Action Feed/recommendations/queue path. Not
    a separate detector — underdelivery is derived straight from pacing,
    per the ask."""
    incidents = []
    for r in pacing_rows:
        if not (r.get("underdelivery_risk") or r.get("overspend_risk")):
            continue
        # Was wrongly labeled "spend_spike" — that's the real daily-level
        # detector's type (detect_monitoring_anomalies, above), a different
        # signal with a different formula. Reusing its name here made a
        # pacing-derived overspend-risk incident indistinguishable from a
        # genuine daily spend spike, which is exactly what let the same
        # IO's risk get double-counted in a combined money-at-risk total
        # (see build_money_at_risk_breakdown's dedup, which relies on this
        # label to tell the two apart).
        atype = "underdelivery" if r.get("underdelivery_risk") else "overspend_risk"
        shortfall = (r["total_budget"] - r["projected_spend"]) if r.get("projected_spend") is not None else None
        money_at_risk = abs(shortfall) if shortfall is not None else 0.0
        incidents.append({
            "account": r["account"], "platform": r.get("platform"), "io_id": r.get("io_id"),
            "market": r.get("market"), "anomaly_type": atype,
            "first_date": r["start_date"], "last_date": r["end_date"], "days_affected": r["days_passed"],
            "peak_value": r.get("projected_spend"), "baseline_median": r.get("total_budget"),
            "severity": _severity([], money_at_risk, r.get("total_budget")),
            "money_at_risk": round(money_at_risk, 2),
            "money_at_risk_formula": "abs(Total Budget − Projected end-of-flight spend)",
            "evidence": [{"date": r["date"], "value": r.get("spend_till_date"),
                          "baseline_median": r.get("forecasted_spend"), "z_score": None,
                          "note": f"Pacing {r.get('pacing')}, status {r['status']}"}],
        })
    return incidents


# ---- Money-at-risk breakdown (dedups QA/Pacing/Monitoring, N11 ask) -------

def _parse_currency(value) -> float | None:
    """Only a plain number/currency string becomes a dollar amount — text
    like "Active" or "Amount (currency)" (QA's expected/actual for non-money
    rules) returns None rather than a bogus parse."""
    import re

    if value is None:
        return None
    s = str(value).strip()
    if not re.fullmatch(r"-?\$?[\d,]+(?:\.\d+)?", s):
        return None
    try:
        return float(s.replace("$", "").replace(",", ""))
    except ValueError:
        return None


def build_money_at_risk_breakdown(qa_fails: list[dict], pacing_rows: list[dict],
                                   incidents: list[dict]) -> list[dict]:
    """One entry per source (QA / Pacing / Monitoring) that actually has a
    dollar amount, each carrying its own formula for transparency. Dedups
    Pacing and Monitoring on the same (account, platform): a pacing row's
    Over/Underpacing risk and its corresponding build_underdelivery_incidents
    incident are the same risk counted twice (one "Pacing" recommendation,
    one "Monitoring" incident) — the Monitoring copy is kept in the
    breakdown for transparency but marked counted=False so it isn't
    double-summed. QA entries only ever contribute abs(expected-actual)
    computed from parseable currency, never a raw full budget/spend figure."""
    entries = []
    pacing_keys = set()

    for r in pacing_rows:
        if r.get("status") not in ("Overpacing", "Underpacing"):
            continue
        total_budget, projected_spend = r.get("total_budget"), r.get("projected_spend")
        if total_budget is None or projected_spend is None:
            continue
        key = (str(r.get("account") or "").lower(), str(r.get("platform") or "").lower())
        pacing_keys.add(key)
        entries.append({
            "source": "Pacing", "io": r.get("io_id") or r.get("account"),
            "amount": round(abs(total_budget - projected_spend), 2),
            "formula": "abs(Total Budget − Projected end-of-flight spend)",
            "counted": True,
        })

    for inc in incidents:
        key = (str(inc.get("account") or "").lower(), str(inc.get("platform") or "").lower())
        dup = inc.get("anomaly_type") in ("underdelivery", "overspend_risk") and key in pacing_keys
        entries.append({
            "source": "Monitoring", "io": inc.get("io_id") or inc.get("account"),
            "amount": round(inc.get("money_at_risk") or 0.0, 2),
            "formula": inc.get("money_at_risk_formula") or "",
            "counted": not dup,
            **({"reason": "Already counted under Pacing for the same account/platform"} if dup else {}),
        })

    for f in qa_fails:
        expected, actual = _parse_currency(f.get("expected")), _parse_currency(f.get("actual"))
        if expected is None or actual is None:
            continue
        entries.append({
            "source": "QA", "io": f.get("io_id") or f.get("mp_row_id"),
            "amount": round(abs(expected - actual), 2),
            "formula": "abs(expected − actual), rule {}".format(f.get("rule_id")),
            "counted": True,
        })

    return entries


def money_at_risk_total(entries: list[dict]) -> float:
    """Sum of only the entries not flagged as a duplicate of another
    source's same-account/platform risk."""
    return round(sum(e["amount"] for e in entries if e.get("counted")), 2)


# ---- Recommendations (deterministic cause + action; LLM only phrases) -----

_CAUSE_AND_ACTION = {
    "spend_spike": lambda inc: (
        "Likely cause: a bid/budget change or a tracking duplication pushed delivery well above baseline.",
        f"Cap or pause {inc['account']}: cost is {inc['peak_value']:.2f}/day vs a {inc['baseline_median']:.2f} baseline."),
    "spend_drop": lambda inc: (
        "Likely cause: the campaign was paused, lost budget/bid competitiveness, or delivery stalled.",
        f"Check {inc['account']}'s budget, bid, and pacing settings — spend dropped to {inc['peak_value']:.2f}/day "
        f"vs a {inc['baseline_median']:.2f} baseline."),
    "underdelivery": lambda inc: (
        "Likely cause: daily budget or bid is too low to spend the planned budget by the flight end date.",
        f"Raise {inc['account']}'s daily budget to land on budget by the flight end date."),
    "overspend_risk": lambda inc: (
        "Likely cause: daily budget or bid is too high, projected to overshoot the flight's total budget.",
        f"Lower {inc['account']}'s daily budget to land on budget by the flight end date."),
    "tracking_failure": lambda inc: (
        "Likely cause: the conversion tag/Floodlight stopped firing while clicks kept coming in.",
        f"Check the conversion tag/Floodlight on {inc['account']} since {inc['first_date']}."),
    "ctr_anomaly": lambda inc: (
        "Likely cause: creative fatigue, a targeting change, or a placement/inventory shift.",
        f"Review targeting/creative for {inc['account']}: CTR is {inc['peak_value']:.2%} vs a "
        f"{inc['baseline_median']:.2%} baseline/target."),
    "cpa_anomaly": lambda inc: (
        "Likely cause: a conversion-rate drop or an efficiency change pushed cost per acquisition up.",
        f"Cap or pause {inc['account']}: CPA is {inc['peak_value']:.2f} vs a {inc['baseline_median']:.2f} "
        f"baseline/target ({inc['peak_value'] / inc['baseline_median']:.1f}x)." if inc["baseline_median"] else
        f"Cap or pause {inc['account']}: CPA is {inc['peak_value']:.2f}, no baseline available."),
}


def build_monitoring_recommendations(incidents: list[dict]) -> list[dict]:
    """One recommendation per incident: deterministic cause + a concrete
    numeric action, expected vs actual, evidence, and expected impact —
    the LLM (if anywhere in the pipeline) only rephrases these same facts,
    never invents a cause or a number."""
    recs = []
    for inc in incidents:
        cause_fn = _CAUSE_AND_ACTION.get(inc["anomaly_type"])
        cause, action = cause_fn(inc) if cause_fn else ("Unrecognized anomaly type.", "Review manually.")
        recs.append({
            "account": inc["account"], "platform": inc.get("platform"), "market": inc.get("market"),
            "anomaly_type": inc["anomaly_type"], "severity": inc["severity"],
            "finding": f"{inc['anomaly_type'].replace('_', ' ').title()} — {inc['days_affected']} day(s), "
                       f"{inc['first_date']} to {inc['last_date']}",
            "evidence": inc["evidence"],
            "expected": f"Baseline/target {inc['baseline_median']:.2f}" if inc["baseline_median"] else "No baseline available",
            "actual": f"Peak value {inc['peak_value']:.2f}" if inc["peak_value"] is not None else "-",
            "cause": cause, "proposed_change": action,
            "expected_impact": f"Estimated money at risk: {inc['money_at_risk']:.2f} ({inc['money_at_risk_formula']})",
            "money_at_risk": inc["money_at_risk"],
        })
    return recs


# ---- Evaluation against a labelled replay ----------------------------------

def evaluate_against_labels(incidents: list[dict], labels_df: pd.DataFrame | None) -> dict:
    """Precision/recall per anomaly type against a labelled Incidents
    sheet, plus the specific missed (false-negative) and false (false-
    positive) incidents with a reason — "evaluated on labelled replay",
    never fabricated when there are no labels at all."""
    if labels_df is None or labels_df.empty:
        return {"status": "no_labels", "by_type": {}, "missed": [], "false_positives": []}

    labelled = set()
    for _, r in labels_df.iterrows():
        akey = agency_pacing._clean_key(r.get("account"))
        d = agency_pacing.normalization.parse_date_ambiguous(r.get("date"))["date"]
        atype = str(r.get("anomaly_type") or "").strip().lower().replace(" ", "_")
        if akey and d and atype:
            labelled.add((akey, d, atype))

    detected = set()
    for inc in incidents:
        akey = agency_pacing._clean_key(inc["account"])
        d = inc["first_date"]
        while d <= inc["last_date"]:
            detected.add((akey, d, inc["anomaly_type"]))
            d += timedelta(days=1)

    by_type = {}
    for atype in ANOMALY_TYPES:
        labelled_t = {k for k in labelled if k[2] == atype}
        detected_t = {k for k in detected if k[2] == atype}
        tp = len(labelled_t & detected_t)
        fp = len(detected_t - labelled_t)
        fn = len(labelled_t - detected_t)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        by_type[atype] = {"precision": precision, "recall": recall, "true_positives": tp,
                           "false_positives": fp, "false_negatives": fn}

    missed = [{"account": k[0], "date": k[1], "anomaly_type": k[2], "reason": "Not detected by any rule"}
              for k in (labelled - detected)]
    false_positives = [{"account": k[0], "date": k[1], "anomaly_type": k[2],
                         "reason": "Flagged by a detector but not in the labelled replay"}
                        for k in (detected - labelled)]
    return {"status": "evaluated on labelled replay", "by_type": by_type,
            "missed": missed, "false_positives": false_positives}
