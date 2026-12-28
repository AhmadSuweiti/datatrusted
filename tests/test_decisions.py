import json

import pandas as pd
import pytest

from datatrusted import DecisionExample, DecisionModel, InputCheck, InputIssue, Validator, check_input


def test_incomplete_source_batch_suggests_retry_without_overriding_verdict():
    frame = pd.DataFrame({"source": ["a"]})
    check = check_input(frame, expected_values={"source": ["a", "private-source"]})
    model = DecisionModel()
    recommendation = model.recommend(check, retries_remaining=1)
    assert recommendation.action == "retry_source"
    assert not check.passed
    exported = json.loads(json.dumps(recommendation.to_dict()))
    assert exported["issue_codes"] == ["missing_expected_values"]
    assert "private-source" not in json.dumps(exported)
    assert model.recommend(check).action == "review_data"
    assert model.recommend(check).reason_code == "retry_not_allowed"


def test_schema_and_row_errors_get_distinct_actions():
    frame = pd.DataFrame({"id": [1, 1]})
    model = DecisionModel()
    assert model.recommend(check_input(frame, required_columns=["source"])).action == "inspect_schema"
    assert model.recommend(check_input(frame, validator=Validator().unique("id"))).action == "review_data"


def test_passing_batch_needs_no_recommendation():
    check = check_input(pd.DataFrame({"downloads": [0]}))
    assert DecisionModel().recommend(check).action == "no_action"


def test_known_cases_can_override_starter_advice():
    check = check_input(pd.DataFrame({"source": ["a"]}), expected_values={"source": ["a", "b"]})
    model = DecisionModel([DecisionExample(("missing_expected_values",), "review_data")])
    result = model.recommend(check, retries_remaining=2)
    assert result.action == "review_data"
    assert result.reason_code == "model_match"


def test_model_uses_overlap_for_an_unseen_combination():
    check = InputCheck(0, 1, tuple(InputIssue(code) for code in ("a", "b", "c")))
    model = DecisionModel([
        DecisionExample(("a", "b"), "inspect_schema"),
        DecisionExample(("c",), "review_data"),
    ])
    assert model.recommend(check).action == "inspect_schema"


def test_unknown_weak_or_contested_case_requests_review():
    check = InputCheck(0, 1, tuple(InputIssue(code) for code in ("a", "b")))
    assert DecisionModel([DecisionExample(("c",), "inspect_schema")]).recommend(check).reason_code == "unfamiliar_issues"

    examples = [
        DecisionExample(("a",), "inspect_schema"),
        DecisionExample(("b",), "review_data"),
    ]
    assert DecisionModel(examples).recommend(check).reason_code == "weak_match"

    conflicts = [
        DecisionExample(("a", "b"), "inspect_schema"),
        DecisionExample(("a", "b"), "review_data"),
    ]
    assert DecisionModel(conflicts).recommend(check).reason_code == "ambiguous_match"


def test_model_cannot_suggest_retry_for_a_structural_failure():
    check = check_input(pd.DataFrame({"a": [1]}), required_columns=["source"])
    model = DecisionModel([DecisionExample(("missing_column",), "retry_source")])
    action = model.recommend(check, retries_remaining=2)
    assert (action.action, action.reason_code) == ("review_data", "retry_not_allowed")


def test_rejects_bad_configuration():
    with pytest.raises(ValueError):
        DecisionModel([])
    with pytest.raises(ValueError):
        DecisionModel([DecisionExample((), "review_data")])
    with pytest.raises(ValueError):
        DecisionModel([DecisionExample(("missing_column",), "publish")])
    with pytest.raises(ValueError):
        DecisionModel().recommend(InputCheck(1, 1, ()), retries_remaining=-1)


def test_contract_failure_cannot_be_hidden_by_passing_input():
    from datatrusted import DataContract, SourceReceipt

    frame = pd.DataFrame({"source": ["audio"], "id": [1]})
    contract = DataContract("report", "1", ("audio", "web"), unique=("id",))
    failed = contract.check(frame, receipts=(
        SourceReceipt("audio", "run", 1), SourceReceipt("web", "run", None),
    ), run_id="run")
    assert failed.input.passed and not failed.passed
    model = DecisionModel()
    assert model.recommend(failed, retries_remaining=1).action == "review_data"
    assert model.recommend(failed.sources, retries_remaining=1).action == "review_data"
    decision = model.recommend(failed, retries_remaining=1, transient_fetch_failure=True)
    assert decision.action == "retry_source"
    assert decision.issue_codes == ("source_fetch_failed",)
    assert not failed.passed
    assert model.recommend(failed, transient_fetch_failure=True).action == "review_data"
    good = contract.check(frame, receipts=(
        SourceReceipt("audio", "run", 1), SourceReceipt("web", "run", 0),
    ), run_id="run")
    assert model.recommend(good).action == "no_action"


def test_model_abstains_on_failed_fetch_with_structural_failure():
    from datatrusted import DataContract, SourceReceipt

    frame = pd.DataFrame({"source": ["audio"], "id": [None]})
    policy = DataContract("report", "1", ("audio", "web"), not_null=("id",))
    result = policy.check(frame, receipts=(
        SourceReceipt("audio", "run", 1), SourceReceipt("web", "run", None),
    ), run_id="run")
    assert not result.passed
    model = DecisionModel([
        DecisionExample(("source_fetch_failed", "validation_failed"), "retry_source")
    ])
    decision = model.recommend(result, retries_remaining=1, transient_fetch_failure=True)
    assert decision.action == "review_data"
    assert decision.reason_code == "retry_not_allowed"


def test_stale_or_missing_receipt_is_not_automatically_retryable():
    from datatrusted import SourceReceipt, check_sources

    rows = pd.DataFrame({"source": ["audio"]})
    model = DecisionModel()
    for receipts in ((), (SourceReceipt("audio", "old", 1),)):
        result = check_sources(rows, expected_sources=("audio",), receipts=receipts, run_id="run")
        assert not result.passed
        assert model.recommend(result, retries_remaining=3, transient_fetch_failure=True).action == "review_data"


def test_example_codes_are_snapshotted_and_checked():
    codes = ["missing_column"]
    model = DecisionModel([DecisionExample(codes, "inspect_schema")])
    codes.clear()
    check = check_input(pd.DataFrame({"id": [1]}), required_columns=["missing"])
    assert model.recommend(check).action == "inspect_schema"
    with pytest.raises(ValueError):
        DecisionModel([DecisionExample(iter(()), "review_data")])
    with pytest.raises(TypeError):
        model.recommend(check, transient_fetch_failure=1)
