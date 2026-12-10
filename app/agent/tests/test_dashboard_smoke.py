"""Streamlit AppTest smoke tests for dashboard/app.py: render the whole
script (every st.tabs() body executes on every run, regardless of which tab
is visually selected) with sample data and assert no exception anywhere.
Exists to catch the add_vline "Addition/subtraction of integers ... with
Timestamp" crash class — a chart-construction bug that AppTest catches but
a plain import/syntax check cannot, since it only fails once a chart is
actually built with real data.
"""
import io
import os
from datetime import date

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "dashboard", "app.py")


class _FakeUploadedFile:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _sample_pacing_workbook_bytes() -> bytes:
    """A Setup + Spend + Labels workbook exercising performance columns
    (impressions/clicks/conversions) and a labelled incidents sheet, with a
    spend spike on days 8-9 after a 7-day baseline — the exact shape that
    drives the cumulative-spend-vs-budget chart and its "as of" marker."""
    setup = pd.DataFrame([{
        "Campaign": "Acme", "Start Date": date(2026, 1, 1), "End Date": date(2026, 1, 31),
        "Total Budget": 3100.0, "Platform": "DV360", "Market": "SE",
    }])
    spend_rows = [
        {"Date": date(2026, 1, d), "Campaign": "Acme", "Cost": 100.0, "Platform": "DV360",
         "Impressions": 10000, "Clicks": 100, "Conversions": 10}
        for d in range(1, 8)
    ]
    spend_rows += [
        {"Date": date(2026, 1, d), "Campaign": "Acme", "Cost": 400.0, "Platform": "DV360",
         "Impressions": 10000, "Clicks": 100, "Conversions": 10}
        for d in (8, 9)
    ]
    spend = pd.DataFrame(spend_rows)
    labels = pd.DataFrame([
        {"Campaign": "Acme", "Date": date(2026, 1, 8), "Anomaly Type": "spend_spike", "Platform": "DV360"},
        {"Campaign": "Acme", "Date": date(2026, 1, 9), "Anomaly Type": "spend_spike", "Platform": "DV360"},
    ])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        setup.to_excel(writer, sheet_name="Setup", index=False)
        spend.to_excel(writer, sheet_name="Spend", index=False)
        labels.to_excel(writer, sheet_name="Labels", index=False)
    return buf.getvalue()


def _fake_file_uploader(label, *args, **kwargs):
    if kwargs.get("key") == "pacing_primary_upload":
        return _FakeUploadedFile("sample_pacing_workbook.xlsx", _sample_pacing_workbook_bytes())
    return None


def _find_button(at, label_substring: str):
    for b in at.button:
        if label_substring in b.label:
            return b
    raise AssertionError(f"No button found with label containing {label_substring!r}")


@pytest.fixture
def patched_file_uploader(monkeypatch):
    import streamlit as st
    monkeypatch.setattr(st, "file_uploader", _fake_file_uploader)


def test_every_tab_renders_with_sample_data_no_exception(patched_file_uploader):
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception, f"Initial render raised: {[e.value for e in at.exception]}"

    # Drive the Pacing & Monitoring tab: pick an as-of date inside the
    # sample data's range, then run the agent — this is what used to crash
    # on the cumulative-spend chart's "today" marker.
    at.date_input(key="pacing_as_of").set_value(date(2026, 1, 20))
    at.run(timeout=60)
    assert not at.exception, f"After setting as-of date: {[e.value for e in at.exception]}"

    run_button = _find_button(at, "Run pacing & monitoring")
    run_button.click()
    at.run(timeout=60)
    assert not at.exception, f"After running pacing & monitoring: {[e.value for e in at.exception]}"

    # Generate synthetic data for the Sandbox tab so its findings-by-error
    # chart (the other wrapped chart in the app) also gets exercised.
    generate_button = _find_button(at, "Generate sample campaign")
    generate_button.click()
    at.run(timeout=60)
    assert not at.exception, f"After generating sandbox sample data: {[e.value for e in at.exception]}"


def test_home_cards_guided_demo_queue_and_copilot_quick_prompts(patched_file_uploader):
    """Exercises the new UI-polish surface end to end: Home tab nav-hint
    buttons, the sidebar's Guided Demo toggle + "Load demo data" (which runs
    both agents without any file upload), approving/rejecting an item in
    the Approval Queue cards, and a Copilot quick-prompt chip."""
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception

    # Home tab: "Open ... ->" buttons set a nav hint and must not crash.
    _find_button(at, "Open Pre-launch QA").click()
    at.run(timeout=60)
    assert not at.exception, f"After clicking Home's QA nav button: {[e.value for e in at.exception]}"
    _find_button(at, "Open Pacing & Monitoring").click()
    at.run(timeout=60)
    assert not at.exception, f"After clicking Home's Pacing nav button: {[e.value for e in at.exception]}"

    # Guided demo: toggle on, then "Load demo data" (QA full review + the
    # sample pacing/monitoring data), then step through Next/Previous.
    at.toggle(key="guided_demo_toggle").set_value(True)
    at.run(timeout=60)
    assert not at.exception, f"After enabling guided demo: {[e.value for e in at.exception]}"

    _find_button(at, "Load demo data").click()
    at.run(timeout=60)
    assert not at.exception, f"After Load demo data: {[e.value for e in at.exception]}"

    for _ in range(6):
        next_buttons = [b for b in at.button if b.label == "Next ▶" and not b.disabled]
        if not next_buttons:
            break
        next_buttons[0].click()
        at.run(timeout=60)
        assert not at.exception, f"After guided-demo Next: {[e.value for e in at.exception]}"

    # Approval Queue: approve one pending item and reject another, each with
    # a mandatory reason, via the card's text input + button.
    for decision_label, approve in (("✅ Approve", True), ("❌ Reject", False)):
        decide_buttons = [b for b in at.button if b.label == decision_label]
        if not decide_buttons:
            continue
        button = decide_buttons[0]
        reason_key = button.key.replace("approve-", "reason-").replace("reject-", "reason-")
        matching_inputs = [ti for ti in at.text_input if ti.key == reason_key]
        if matching_inputs:
            matching_inputs[0].set_value("Verified in the demo — approving/rejecting for the walkthrough.")
            at.run(timeout=60)
        button = [b for b in at.button if b.key == button.key][0]
        if not button.disabled:
            button.click()
            at.run(timeout=60)
            assert not at.exception, f"After {decision_label}: {[e.value for e in at.exception]}"

    # Copilot quick prompts: clicking a chip queues it as the next prompt.
    quick_prompt_buttons = [b for b in at.button if b.label == "What needs my approval?"]
    assert quick_prompt_buttons, "Expected a 'What needs my approval?' quick-prompt chip in the Copilot tab"
    quick_prompt_buttons[0].click()
    at.run(timeout=60)
    assert not at.exception, f"After clicking a Copilot quick prompt: {[e.value for e in at.exception]}"
