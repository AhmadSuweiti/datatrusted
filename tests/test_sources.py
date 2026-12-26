import json

import pandas as pd
import pytest

from datatrusted import SourceReceipt, check_sources


def check(frame, *receipts):
    return check_sources(frame, expected_sources=("audio", "web"), receipts=receipts, run_id="new")


def receipt(source, rows, run="new"):
    return SourceReceipt(source, run, rows)


def test_identical_payload_passes_for_empty_fetch_and_fails_for_timeout():
    frame = pd.DataFrame({"source": ["audio"]})
    assert check(frame, receipt("audio", 1), receipt("web", 0)).passed
    result = check(frame, receipt("audio", 1), receipt("web", None))
    assert json.loads(json.dumps(result.to_dict())) == {
        "passed": False,
        "issues": [{"code": "source_fetch_failed", "source": "web"}],
    }
    assert frame.to_dict("list") == {"source": ["audio"]}


@pytest.mark.parametrize(
    ("web_receipts", "code"),
    [
        ((), "missing_receipt"),
        ((receipt("web", 0, "old"),), "stale_receipt"),
        ((receipt("web", 0), receipt("web", 0)), "duplicate_receipt"),
        ((receipt("web", 1),), "source_row_count_mismatch"),
    ],
)
def test_incomplete_or_inconsistent_receipts_block(web_receipts, code):
    result = check(pd.DataFrame({"source": ["audio"]}), receipt("audio", 1), *web_receipts)
    assert [(issue.source, issue.code) for issue in result.issues] == [("web", code)]
    if code == "source_row_count_mismatch":
        assert result.issues[0].reported_rows == 1
        assert result.issues[0].actual_rows == 0


def test_equal_total_can_conceal_wrong_source_counts():
    frame = pd.DataFrame({"source": ["audio", "web", "web"]})
    result = check(frame, receipt("audio", 2), receipt("web", 1))
    assert [issue.source for issue in result.issues] == ["audio", "web"]
    assert all(issue.code == "source_row_count_mismatch" for issue in result.issues)


def test_an_empty_batch_can_be_complete():
    frame = pd.DataFrame({"source": pd.Series([], dtype="string")})
    assert check(frame, receipt("audio", 0), receipt("web", 0)).passed


def test_unexpected_sources_and_invalid_labels_are_blocked_and_not_echoed():
    frame = pd.DataFrame({"source": ["audio", None, "private-id", 123]})
    result = check(frame, receipt("audio", 1), receipt("web", 0), receipt("private-id", 1))
    assert [issue.code for issue in result.issues] == [
        "unexpected_receipt", "invalid_row_source", "unexpected_row_source",
    ]
    assert "private-id" not in json.dumps(result.to_dict())


@pytest.mark.parametrize(
    ("frame", "code"),
    [
        (pd.DataFrame({"other": ["audio"]}), "missing_source_column"),
        (pd.DataFrame([["audio", "audio"]], columns=["source", "source"]), "ambiguous_source_column"),
    ],
)
def test_absent_or_ambiguous_source_column(frame, code):
    assert [issue.code for issue in check(frame, receipt("audio", 1), receipt("web", 0)).issues] == [code]


@pytest.mark.parametrize("rows", [-1, True, 1.5])
def test_receipt_requires_nonnegative_integer_or_none(rows):
    with pytest.raises(ValueError):
        receipt("audio", rows)


@pytest.mark.parametrize("expected", [(), ("audio", "audio"), (" ",), "audio"])
def test_expected_sources_must_be_unambiguous(expected):
    with pytest.raises((TypeError, ValueError)):
        check_sources(pd.DataFrame(), expected_sources=expected, receipts=[], run_id="new")


def test_only_a_verified_terminal_page_can_publish_same_length_batch():
    # Synthetic provider uses an explicit terminal cursor (None), not a size heuristic.
    first_page = list(range(1_000))

    def load(pages, run_id):
        records = []
        cursor = "first"
        try:
            while cursor is not None:
                page = pages[cursor]
                if isinstance(page, TimeoutError):
                    raise page
                ids, cursor = page
                records.extend(ids)
        except TimeoutError:
            rows = None
        else:
            rows = len(records)
        return pd.DataFrame({"record_id": records}).assign(source="audio"), SourceReceipt(
            "audio", run_id, rows
        )

    accepted = []
    for run_id, pages in (
        ("terminal", {"first": (first_page, None)}),
        ("timeout", {"first": (first_page, "later"), "later": TimeoutError()}),
        ("short-page", {"first": (first_page[:500], "later"), "later": (first_page[500:], None)}),
    ):
        candidate, outcome = load(pages, run_id)
        assert candidate["record_id"].tolist() == first_page
        verdict = check_sources(
            candidate, expected_sources=("audio",), receipts=(outcome,), run_id=run_id
        )
        if verdict.passed:
            accepted.append(run_id)
        if run_id == "timeout":
            assert [issue.code for issue in verdict.issues] == ["source_fetch_failed"]
            assert accepted == ["terminal"]

    assert accepted == ["terminal", "short-page"]
