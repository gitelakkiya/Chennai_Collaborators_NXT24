"""Generates a SECOND synthetic test media plan + matching DSP export, with a
deliberately different layout from the real provided files, to prove the
generic ingestion pipeline works on more than just the one client's format:

  - A metadata header block above the real header row (different row count
    than the real media plan's).
  - Different column names entirely (e.g. "Line" not "Media", "Budget (EUR)"
    not "Total budget").
  - Euro currency with European thousands/decimal separators (€45.000,00).
  - DD/MM dates, including at least one genuinely ambiguous one (day<=12).
  - One line item with a missing required field (blank budget).
  - A totals/footer row after a blank separator row.
  - The DSP export is a CSV (not XLSX) with its own different column names
    and a stable io_id, to prove CSV + XLSX both work through the same path.

Writes to agentcore/data/test_fixtures/ (synthetic data only, no client data).
"""
import os

import pandas as pd

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "test_fixtures")
MP_PATH = os.path.join(OUT_DIR, "second_media_plan.xlsx")
DSP_PATH = os.path.join(OUT_DIR, "second_dsp_export.csv")


def generate():
    os.makedirs(OUT_DIR, exist_ok=True)

    header_block = [
        ["Nordic Retailer — Spring Campaign Media Plan", None, None, None, None, None, None],
        ["Prepared by: Media Team", None, None, None, None, None, None],
        [None, None, None, None, None, None, None],
    ]
    header_row = ["Line", "Channel", "Flight Start", "Flight End", "Budget (EUR)", "Ad Format", "Target Audience"]
    data_rows = [
        ["Display Prospecting", "Programmatic Display", "03/04/2026", "30/04/2026", "€45.000,00", "Banner", "18-34 Nordic"],
        ["Video Awareness", "Programmatic Video", "01/04/2026", "30/04/2026", "€60.000,00", "Bumper", "25-54 Nordic"],
        ["Social Retargeting", "Social", "05/04/2026", "20/04/2026", None, "Carousel", "All"],  # missing budget
        ["Native Content", "Native", "10/04/2026", "30/04/2026", "€22.500,00", "Native", "25-44 Nordic"],
    ]
    footer_block = [[None] * 7, ["Total", None, None, None, "€127.500,00", None, None]]

    rows = header_block + [header_row] + data_rows + footer_block
    pd.DataFrame(rows).to_excel(MP_PATH, header=False, index=False)

    dsp_rows = pd.DataFrame([
        {"InsertionOrderID": "9000001", "InsertionOrderName": "Nordic Display Prospecting Q2",
         "Budget": "45000", "Currency": "EUR", "FlightStart": "2026-04-03", "FlightEnd": "2026-04-30",
         "Status": "Active", "SpendToDate": "18000", "CreativeFormat": "Banner", "Audience": "18-34 Nordic"},
        {"InsertionOrderID": "9000002", "InsertionOrderName": "Nordic Video Awareness Q2",
         "Budget": "60000", "Currency": "EUR", "FlightStart": "2026-04-01", "FlightEnd": "2026-04-30",
         "Status": "Active", "SpendToDate": "31000", "CreativeFormat": "Bumper", "Audience": "25-54 Nordic"},
        {"InsertionOrderID": "9000004", "InsertionOrderName": "Nordic Native Content Q2",
         "Budget": "22500", "Currency": "EUR", "FlightStart": "2026-04-10", "FlightEnd": "2026-04-30",
         "Status": "Paused", "SpendToDate": "4000", "CreativeFormat": "Native", "Audience": "25-44 Nordic"},
    ])
    dsp_rows.to_csv(DSP_PATH, index=False)

    return {"mp_path": MP_PATH, "dsp_path": DSP_PATH}


if __name__ == "__main__":
    result = generate()
    print(f"Wrote {result['mp_path']}")
    print(f"Wrote {result['dsp_path']}")
