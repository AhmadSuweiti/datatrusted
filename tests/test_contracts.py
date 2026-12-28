import json
from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from datatrusted import DataContract, SourceReceipt, check_sources


def check(contract, df, *receipts):
    return contract.check(df, receipts=receipts, run_id="run")


def receipt(source, rows, run="run"):
    return SourceReceipt(source, run, rows)


def test_contract_owns_configuration_and_revision():
    sources = ["audio", "web"]
    columns = ["id"]
    not_null = ["id"]
    unique = ["id"]
    contract = DataContract("reports", "1", sources, columns, not_null, unique)
    rows = pd.DataFrame({"source": ["audio"], "id": [1], "notes": [None]})
    receipts = (receipt("audio", 1), receipt("web", 0))
    before = check(contract, rows, *receipts)
    sources.append("private-feed")
    columns.append("missing-column")
    not_null.append("notes")
    unique.append("absent")
    assert check(contract, rows, *receipts).to_dict() == before.to_dict()
    assert before.passed
    assert contract.expected_sources == ("audio", "web")
    assert contract.not_null == ("id",)
    with pytest.raises(FrozenInstanceError):
        contract.revision = "changed"
    strict = DataContract("reports", "2", ("audio", "web"), not_null=not_null)
    after = check(strict, rows, *receipts)
    assert not after.passed
    assert after.revision == "2"
    assert [(i.code, i.rule) for i in after.input.issues] == [
        ("validation_failed", "not_null")
    ]


def test_same_snapshot_different_terminal_receipt():
    contract = DataContract("reports", "1", ("audio", "web"), unique=("id",))
    frame = pd.DataFrame({"source": ["audio"], "id": ["private-raw-id"]})
    original = frame.copy()
    assert check(contract, frame, receipt("audio", 1), receipt("web", 0)).passed
    result = check(contract, frame, receipt("audio", 1), receipt("web", None))
    assert not result.passed and result.input.passed and not result.sources.passed
    assert result.sources.issues[0].code == "source_fetch_failed"
    payload = json.loads(json.dumps(result.to_dict()))
    assert payload["passed"] is False and payload["name"] == "reports"
    assert "private-raw-id" not in json.dumps(payload)
    pd.testing.assert_frame_equal(frame, original)


def test_raw_source_roster_independent_of_discovery():
    sources = tuple(f"source-{i}" for i in range(52))
    receipts = tuple(receipt(source, 1) for source in sources[:50])
    frame = pd.DataFrame({"source": sources[:50], "id": range(50)})
    assert check_sources(
        frame, expected_sources=sources[:50], receipts=receipts, run_id="run",
    ).passed
    contract = DataContract("monthly", "1", sources, unique=("id",))
    result = check(contract, frame, *receipts)
    assert not result.passed and result.input.passed
    assert [i.code for i in result.sources.issues] == ["missing_receipt"] * 2
    # Legitimate roster change is explicit new policy, not inferred from rows.
    revised = DataContract("monthly", "2", sources[:50], unique=("id",))
    assert check(revised, frame, *receipts).passed


def test_schema_blocks_even_if_receipts_are_complete():
    contract = DataContract("reports", "1", ("audio",), not_null=("id",), unique=("id",))
    both = check(contract, pd.DataFrame({"source": ["audio", "audio"], "id": [1, 1]}),
                 receipt("audio", 2))
    assert not both.passed and both.sources.passed
    assert [(i.code, i.rule) for i in both.input.issues] == [("validation_failed", "unique")]
    missing = check(contract, pd.DataFrame({"source": ["audio"]}), receipt("audio", 1))
    assert not missing.passed
    assert any(i.code == "missing_column" and i.column == "id" for i in missing.input.issues)


def test_allow_empty_explicitly_and_custom_source_column():
    rows = pd.DataFrame({"feed": [], "id": []})
    defaults = DataContract("reports", "1", ("audio",), source_column="feed")
    permissive = DataContract("reports", "2", ("audio",), source_column="feed", min_rows=0)
    assert not check(defaults, rows, receipt("audio", 0)).passed
    assert check(permissive, rows, receipt("audio", 0)).passed
    assert not check(permissive, rows, receipt("audio", None)).passed


@pytest.mark.parametrize("kwargs", [
    {"expected_sources": []},
    {"expected_sources": ["audio", "audio"]},
    {"expected_sources": "audio"},
    {"expected_sources": [""]},
    {"required_columns": "id"},
    {"not_null": [None]},
    {"unique": ["id", "id"]},
    {"min_rows": True},
    {"min_rows": -1},
    {"source_column": ""},
    {"revision": ""},
])
def test_rejects_bad_configuration_at_construction(kwargs):
    fields = {"name": "reports", "revision": "1", "expected_sources": ["audio"]}
    with pytest.raises((TypeError, ValueError)):
        DataContract(**{**fields, **kwargs})


def test_generator_configuration_is_snapshotted_once():
    contract = DataContract("reports", "1", iter(["audio"]), not_null=iter(["id"]))
    rows = pd.DataFrame({"source": ["audio"], "id": [None]})
    for _ in range(2):
        assert not check(contract, rows, receipt("audio", 1)).passed


@pytest.mark.parametrize("frame", [
    pd.DataFrame([["audio", 1, 2]], columns=["source", "id", "id"]),
    pd.DataFrame([["audio", 1]], columns=pd.MultiIndex.from_tuples([
        ("source", "value"), ("id", "value"),
    ])),
])
def test_ambiguous_headers_never_pass(frame):
    contract = DataContract("reports", "1", ("audio",), unique=("id",))
    result = check(contract, frame, receipt("audio", 1))
    assert not result.passed
    assert not result.input.passed
