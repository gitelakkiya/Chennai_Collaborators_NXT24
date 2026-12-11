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

from specialists import provided_data

APP_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "dashboard", "app.py")
PROVIDED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "provided")


class _FakeUploadedFile:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self.size = len(data)
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _provided_file_bytes(filename: str) -> bytes:
    with open(os.path.join(PROVIDED_DIR, filename), "rb") as f:
        return f.read()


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
    key = kwargs.get("key")
    if key == "pacing_primary_upload":
        return _FakeUploadedFile("sample_pacing_workbook.xlsx", _sample_pacing_workbook_bytes())
    if key == "generic_mp_upload":
        return _FakeUploadedFile(provided_data.MEDIA_PLAN_FILE, _provided_file_bytes(provided_data.MEDIA_PLAN_FILE))
    if key == "generic_dsp_upload":
        return _FakeUploadedFile(provided_data.SDF_EXPORT_FILE, _provided_file_bytes(provided_data.SDF_EXPORT_FILE))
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

    # Upload & Mapping: run the real-files QA & monitoring pipeline too, so
    # the Pre-launch QA / Approval Queue tabs' charts/tables get exercised
    # with an actual active run.
    qa_run_button = _find_button(at, "Run QA & monitoring")
    qa_run_button.click()
    at.run(timeout=60)
    assert not at.exception, f"After running QA & monitoring: {[e.value for e in at.exception]}"


def test_home_cards_active_run_queue_and_copilot_quick_prompts(patched_file_uploader):
    """Exercises the UI-polish surface end to end: Home tab nav-hint
    buttons, creating an active run via the real-files upload flow,
    approving/rejecting an item in the Approval Queue cards, and a Copilot
    quick-prompt chip."""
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

    _create_active_run(at)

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


class _EchoingAgent:
    """Overrides the suite's default canned-response fake Agent (see
    conftest.py's autouse _no_real_bedrock_calls) so a test can see exactly
    what prompt/context reached the model — proving the dashboard-built,
    id-citing context actually made it into the call, not just that
    *some* response came back."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, prompt, *a, **k):
        return f"ECHO: {prompt}"


QUICK_PROMPTS = [
    "What failed in pre-launch QA?",
    "Which campaigns are overpacing?",
    "Any tracking issues?",
    "What needs my approval?",
    "Summarise today for my manager",
]


def _create_active_run(at):
    """Drives the real 3-uploader flow (fed the bundled real client files by
    patched_file_uploader) to produce an active QA run, then runs the
    Pacing & Monitoring tab's own agent (fed a sample pacing workbook) — the
    replacement for the old Guided-Demo "Load demo data" shortcut, now that
    the dashboard never auto-loads anything."""
    _find_button(at, "Run QA & monitoring").click()
    at.run(timeout=60)
    assert not at.exception, f"After Run QA & monitoring: {[e.value for e in at.exception]}"

    run_button = _find_button(at, "Run pacing & monitoring")
    run_button.click()
    at.run(timeout=60)
    assert not at.exception, f"After Run pacing & monitoring: {[e.value for e in at.exception]}"


def _last_assistant_message(at):
    assistant_messages = [m for m in at.chat_message if m.name == "assistant"]
    assert assistant_messages, "Expected at least one assistant chat message"
    return assistant_messages[-1]


def _last_assistant_message_text(at) -> str:
    msg = _last_assistant_message(at)
    return "\n".join(m.value for m in msg.markdown)


def _last_assistant_message_path_caption(at) -> str:
    msg = _last_assistant_message(at)
    captions = list(msg.caption)
    assert captions, "Expected a 'via ...' path caption on the assistant message"
    return captions[0].value


def test_all_five_quick_prompts_return_grounded_answers_via_local_fallback(
    patched_file_uploader, monkeypatch
):
    """With no deployed AgentCore runtime reachable in this sandboxed test
    env (no .bedrock_agentcore.yaml / ARN), every quick prompt must fall
    back to the local grounded_reasoning/grounded_lookup call, carrying the
    SAME dashboard-built context an AgentCore call would have gotten — and
    the response actually has to reflect that context (an id), not just
    not-crash."""
    import agentcore_client
    import strands

    monkeypatch.setattr(strands, "Agent", _EchoingAgent)
    # Force the AgentCore leg to fail regardless of whether a real deployed
    # runtime ARN happens to be configured in this environment — this test
    # is specifically about the local-fallback wiring, not a live network call.
    monkeypatch.setattr(
        agentcore_client, "invoke_agentcore",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated: no deployed runtime")),
    )

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception

    _create_active_run(at)

    for quick_prompt in QUICK_PROMPTS:
        buttons = [b for b in at.button if b.label == quick_prompt]
        assert buttons, f"Expected a quick-prompt chip labeled {quick_prompt!r}"
        buttons[0].click()
        at.run(timeout=60)
        assert not at.exception, f"After {quick_prompt!r}: {[e.value for e in at.exception]}"

        path_caption = _last_assistant_message_path_caption(at)
        reply = _last_assistant_message_text(at)
        assert "via local fallback" in path_caption or "via deterministic summary" in path_caption, (
            f"Expected a local-fallback/deterministic-summary path caption for {quick_prompt!r}, got: {path_caption!r}"
        )
        if quick_prompt != "Summarise today for my manager":
            # The echoing fake Agent returns "ECHO: <prompt we sent>" — so
            # finding an id marker in the reply proves the grounded,
            # id-bearing context (not just the bare question) reached the model.
            assert "::" in reply, (
                f"Expected an id citation (contains '::') to reach the model for {quick_prompt!r}, got: {reply!r}"
            )
        else:
            # Deterministic-first: never routed through a model/AgentCore at
            # all, so it can never say it "couldn't produce a summary".
            assert "couldn't produce a summary" not in reply.lower()
            assert "could not" not in reply.lower()


def test_summarise_quick_prompt_never_times_out_and_never_says_it_failed(
    patched_file_uploader, monkeypatch
):
    """Regression for the "Summarise today for my manager" timeout bug:
    even if the Haiku polish step is slow, the deterministic summary must
    still render promptly and never read as a failure."""
    import time

    import strands

    class _SlowAgent:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            time.sleep(2)
            return "too slow to matter"

    monkeypatch.setattr(strands, "Agent", _SlowAgent)

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception

    _create_active_run(at)

    buttons = [b for b in at.button if b.label == "Summarise today for my manager"]
    assert buttons, "Expected the 'Summarise today for my manager' quick-prompt chip"
    buttons[0].click()
    at.run(timeout=60)
    assert not at.exception

    reply = _last_assistant_message_text(at)
    assert "could not" not in reply.lower()
    assert "couldn't" not in reply.lower()


def test_quick_prompt_answers_via_a_simulated_successful_agentcore_call(
    patched_file_uploader, monkeypatch
):
    """Simulates a successful deployed AgentCore runtime (no real ARN/
    credentials exist in this sandboxed test environment) by monkeypatching
    agentcore_client.invoke_agentcore directly, proving the dashboard's
    AgentCore-path wiring (payload shape, context forwarded, response
    threaded back into the chat) works end to end when the remote call
    succeeds, not just when it falls back."""
    import agentcore_client

    captured = {}

    def _fake_invoke_agentcore(prompt, session_id=None, context=None, mode=None):
        captured.update(prompt=prompt, session_id=session_id, context=context, mode=mode)
        return f"AGENTCORE ECHO: {context}"

    monkeypatch.setattr(agentcore_client, "invoke_agentcore", _fake_invoke_agentcore)

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=60)
    assert not at.exception

    _create_active_run(at)

    buttons = [b for b in at.button if b.label == "What needs my approval?"]
    assert buttons, "Expected the 'What needs my approval?' quick-prompt chip"
    buttons[0].click()
    at.run(timeout=60)
    assert not at.exception

    path_caption = _last_assistant_message_path_caption(at)
    reply = _last_assistant_message_text(at)
    assert "via AgentCore runtime" in path_caption
    assert "AGENTCORE ECHO:" in reply
    assert captured.get("context"), "Expected a non-empty grounded context to be forwarded to AgentCore"
    assert "::" in captured["context"], "Expected the forwarded context to contain id-bearing lines"
