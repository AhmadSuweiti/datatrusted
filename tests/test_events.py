import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from datatrusted import (
    DataContract, InputCheck, InputIssue, SourceReceipt,
    check_freshness, check_input, check_sources, validation_event,
)

NOW = datetime(2026, 12, 28, tzinfo=timezone.utc)


def test_minimal_event_excludes_local_diagnostic_metadata():
    rows = pd.DataFrame({"private_column": ["private_value"]})
    check = check_input(rows, expected_values={"private_column": ("private_value", "private_missing")})
    empty = pd.DataFrame({"source": []})
    source = check_sources(empty, expected_sources=("private_feed",),
                           receipts=(SourceReceipt("private_feed", "private_run", 3),),
                           run_id="private_run")
    assert "private_missing" in json.dumps(check.to_dict())
    assert "private_feed" in json.dumps(source.to_dict())
    event = validation_event(check, source, check)
    assert event == {"passed": False, "issue_codes": [
        "missing_expected_values", "source_row_count_mismatch",
    ]}
    assert "private" not in json.dumps(event)


def test_combined_contract_and_freshness_are_both_authoritative():
    rows = pd.DataFrame({"source": ["private_feed"], "id": [1]})
    contract = DataContract("private_name", "private_revision", ("private_feed",))
    result = contract.check(rows, receipts=(SourceReceipt("private_feed", "run", 1),), run_id="run")
    fresh = check_freshness(NOW, as_of=NOW, max_age=timedelta(0))
    stale = check_freshness(NOW-timedelta(seconds=1), as_of=NOW, max_age=timedelta(0))
    assert validation_event(result, fresh) == {"passed": True, "issue_codes": []}
    assert validation_event(result, stale) == {
        "passed": False, "issue_codes": ["freshness_timestamp_stale"]
    }


def test_unknown_codes_are_not_echoed_and_duplicates_collapse():
    issue = InputIssue("private-unrecognized-code")
    event = validation_event(InputCheck(1, 1, (issue, issue)))
    assert event == {"passed": False, "issue_codes": ["other_blocking_issue"]}


def test_empty_or_unrecognized_input_cannot_look_like_passing_check():
    with pytest.raises(ValueError):
        validation_event()
    with pytest.raises(TypeError):
        validation_event({"passed": True})
