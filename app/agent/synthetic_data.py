import random
from datetime import date, timedelta

from db import get_conn, reset_schema

CHANNELS = ["Paid Search", "Paid Social", "Display", "CTV", "Audio"]
GEOS = ["US-National", "US-NE", "US-SE", "US-West", "US-Midwest"]
CAMPAIGN_NAME = "Winter Launch 2026"
CAMPAIGN_DAYS = 14


def _daterange(start: date, days: int):
    for i in range(days):
        yield start + timedelta(days=i)


def generate(num_line_items: int = 6, seed: int | None = None) -> dict:
    """Generate a random media plan + daily performance with injected setup errors.

    Returns a summary dict including the injected ground-truth errors, so the
    Evaluation specialist can score detection accuracy against something real.
    """
    rng = random.Random(seed)
    reset_schema()
    conn = get_conn()

    start_date = date.today() - timedelta(days=CAMPAIGN_DAYS)
    line_items = []
    for i in range(num_line_items):
        line_item_id = f"LI-{1000 + i}"
        planned_budget = rng.choice([5000, 8000, 10000, 15000, 20000, 25000])
        channel = rng.choice(CHANNELS)
        planned_geo = rng.choice(GEOS)
        creative_id = f"CR-{rng.randint(100, 999)}"
        line_items.append({
            "line_item_id": line_item_id,
            "campaign": CAMPAIGN_NAME,
            "channel": channel,
            "planned_budget": planned_budget,
            "planned_geo": planned_geo,
            "start_date": start_date,
            "end_date": start_date + timedelta(days=CAMPAIGN_DAYS - 1),
            "creative_id": creative_id,
        })
        conn.execute(
            "INSERT INTO media_plan VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [line_item_id, CAMPAIGN_NAME, channel, planned_budget, planned_geo,
             start_date, start_date + timedelta(days=CAMPAIGN_DAYS - 1), creative_id],
        )

    # Pick which line items get which injected error (distinct line items where possible)
    error_pool = rng.sample(line_items, k=min(3, len(line_items)))
    budget_error_li = error_pool[0]["line_item_id"]
    targeting_error_li = error_pool[1]["line_item_id"] if len(error_pool) > 1 else error_pool[0]["line_item_id"]
    tracking_error_li = error_pool[2]["line_item_id"] if len(error_pool) > 2 else error_pool[0]["line_item_id"]

    ground_truth = [
        (budget_error_li, "budget_pacing",
         f"{budget_error_li} overspends pace by >50% starting day 5"),
        (targeting_error_li, "targeting_mismatch",
         f"{targeting_error_li} serves in wrong geo (live config drifted from plan) from day 3"),
        (tracking_error_li, "tracking_gap",
         f"{tracking_error_li} has zero conversions despite clicks — pixel/tracking not firing"),
    ]
    for li, etype, desc in ground_truth:
        conn.execute("INSERT INTO ground_truth_errors VALUES (?, ?, ?)", [li, etype, desc])

    for li in line_items:
        daily_budget = li["planned_budget"] / CAMPAIGN_DAYS
        for day_num, day in enumerate(_daterange(start_date, CAMPAIGN_DAYS)):
            # normal pacing with noise
            spend = max(0, rng.gauss(daily_budget, daily_budget * 0.1))
            if li["line_item_id"] == budget_error_li and day_num >= 4:
                spend *= 1.7  # overspend pace from day 5 onward

            clicks = max(0, int(rng.gauss(200, 40)))
            conversions = max(0, int(clicks * rng.uniform(0.02, 0.06)))

            actual_geo = li["planned_geo"]
            if li["line_item_id"] == targeting_error_li and day_num >= 2:
                actual_geo = rng.choice([g for g in GEOS if g != li["planned_geo"]])

            if li["line_item_id"] == tracking_error_li:
                conversions = 0  # tracking never fires for this line item

            conn.execute(
                "INSERT INTO daily_performance VALUES (?, ?, ?, ?, ?, ?, ?)",
                [li["line_item_id"], day, round(spend, 2), clicks, conversions,
                 actual_geo, li["creative_id"]],
            )

    conn.close()
    return {
        "campaign": CAMPAIGN_NAME,
        "start_date": str(start_date),
        "days": CAMPAIGN_DAYS,
        "line_items": [li["line_item_id"] for li in line_items],
        "injected_ground_truth_errors": [
            {"line_item_id": li, "error_type": etype, "description": desc}
            for li, etype, desc in ground_truth
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(generate(), indent=2, default=str))
