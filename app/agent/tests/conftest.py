"""Shared pytest fixtures for the regression suite: an isolated DuckDB per
test (so tests never touch the real local dev DB or each other), and a fake
DynamoDB resource (no AWS calls, no network) for governance/idempotency
tests. Test fixture files: the real provided files (checked into
agentcore/data/provided/) and the second-layout media plan/DSP export
(agentcore/data/test_fixtures/), both already used to prove the pipelines
work outside of unit tests.
"""
import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class _FakeBedrockAgent:
    """Default stand-in for strands.Agent in every test — no real Bedrock
    call, no network, no cost, deterministic. recommend_action's shape is
    the common case; other callers of Agent(...) in these tests don't
    inspect the string response (chat/explain tests mock it explicitly
    where the content matters)."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return '{"likely_cause": "stubbed likely cause (test)", "recommended_action": "stubbed recommended action (test)"}'


@pytest.fixture(autouse=True)
def _no_real_bedrock_calls(monkeypatch):
    """Autouse so the regression suite never makes a real Bedrock call by
    default (slow, costs money, non-deterministic, needs AWS creds). Tests
    that care about a specific model response/failure monkeypatch
    strands.Agent themselves afterward, which overrides this."""
    import strands

    monkeypatch.setattr(strands, "Agent", _FakeBedrockAgent)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Point CAMPAIGN_DB_PATH at a fresh file per test and reset the db
    module's cached path so every test starts from a clean schema."""
    db_file = str(tmp_path / "test_campaign.duckdb")
    monkeypatch.setenv("CAMPAIGN_DB_PATH", db_file)
    import db
    monkeypatch.setattr(db, "DB_PATH", db_file)
    db.init_schema()
    yield db_file


class FakeDynamoTable:
    def __init__(self, name, key_name):
        self.name = name
        self.key_name = key_name
        self.items: dict[str, dict] = {}

    def get_item(self, Key):
        item = self.items.get(Key[self.key_name])
        return {"Item": copy.deepcopy(item)} if item else {}

    def put_item(self, Item):
        self.items[Item[self.key_name]] = copy.deepcopy(Item)

    def update_item(self, Key, UpdateExpression, ExpressionAttributeNames, ExpressionAttributeValues):
        item = self.items[Key[self.key_name]]
        # Minimal "SET #s = :s, reason = :r, decided_at = :d, actor = :a" support.
        name_map = ExpressionAttributeNames
        assignments = UpdateExpression.replace("SET ", "").split(",")
        for a in assignments:
            field, value_ref = [p.strip() for p in a.split("=")]
            field = name_map.get(field, field)
            item[field] = ExpressionAttributeValues[value_ref]

    def scan(self):
        return {"Items": [copy.deepcopy(v) for v in self.items.values()]}

    def delete_item(self, Key):
        self.items.pop(Key[self.key_name], None)


class FakeDynamoResource:
    """Drop-in fake for boto3.resource("dynamodb") covering exactly the
    calls real_governance.py makes: ensure_tables()'s create/list/wait, and
    Table().get_item/put_item/update_item/scan."""

    def __init__(self):
        self._tables: dict[str, FakeDynamoTable] = {}
        self.tables = self._TablesProxy(self)
        self.meta = self._MetaProxy(self)

    def Table(self, name):
        return self._tables[name]

    class _TablesProxy:
        def __init__(self, parent):
            self._parent = parent

        def all(self):
            return [type("T", (), {"name": n})() for n in self._parent._tables]

    class _MetaProxy:
        def __init__(self, parent):
            self._parent = parent
            self.client = self._Client(parent)

        class _Client:
            def __init__(self, parent):
                self._parent = parent

            def create_table(self, TableName, KeySchema, **kwargs):
                key_name = KeySchema[0]["AttributeName"]
                self._parent._tables[TableName] = FakeDynamoTable(TableName, key_name)

            def get_waiter(self, name):
                return type("W", (), {"wait": lambda self, **kw: None})()


@pytest.fixture
def fake_dynamo(monkeypatch):
    """Patch real_governance's DynamoDB resource factory with an in-memory
    fake, so governance/idempotency tests run with no AWS access at all."""
    from specialists import real_governance

    fake = FakeDynamoResource()
    monkeypatch.setattr(real_governance, "_dynamodb", lambda: fake)
    return fake


PROVIDED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "provided")
FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "agentcore", "data", "test_fixtures")


@pytest.fixture
def second_fixture_bytes():
    with open(os.path.join(FIXTURES_DIR, "second_media_plan.xlsx"), "rb") as f:
        mp_bytes = f.read()
    with open(os.path.join(FIXTURES_DIR, "second_dsp_export.csv"), "rb") as f:
        dsp_bytes = f.read()
    return mp_bytes, dsp_bytes


@pytest.fixture
def provided_files_bytes():
    """The real client media brief + SDF export, as raw bytes — for testing
    the generic Upload & Mapping tab's auto-detection/routing against the
    exact files it's meant to recognize."""
    from specialists import provided_data

    with open(os.path.join(PROVIDED_DIR, provided_data.MEDIA_PLAN_FILE), "rb") as f:
        mp_bytes = f.read()
    with open(os.path.join(PROVIDED_DIR, provided_data.SDF_EXPORT_FILE), "rb") as f:
        dsp_bytes = f.read()
    return mp_bytes, dsp_bytes


@pytest.fixture
def provided_checklist_bytes():
    """The real bundled QA checklist workbook, as raw bytes — for testing
    the new Excel checklist uploader's parser against the exact file it's
    meant to reproduce identically."""
    from specialists import provided_data

    with open(os.path.join(PROVIDED_DIR, provided_data.QA_CHECKLIST_FILE), "rb") as f:
        return f.read()


@pytest.fixture
def provided_pacing_bytes():
    """The real bundled pacing doc workbook, as raw bytes — for testing the
    new Excel pacing-sheet uploader's parser against the exact file it's
    meant to reproduce identically."""
    from specialists import pacing_engine

    with open(os.path.join(PROVIDED_DIR, pacing_engine.PACING_DOC_FILE), "rb") as f:
        return f.read()
