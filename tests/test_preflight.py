import json

import pandas as pd
import pytest

from datatrusted import Validator, check_input


def test_clean_batch_passes_even_if_metrics_are_zero():
    df = pd.DataFrame({"source": ["a", "b"], "downloads": [0, 0]})
    result = check_input(
        df, expected_values={"source": ["b", "a"]}, validator=Validator().non_negative("downloads")
    )
    assert json.loads(json.dumps(result.to_dict())) == {
        "passed": True, "row_count": 2, "min_rows": 1, "issues": [],
    }


def test_valid_rows_can_fail_coverage_and_missing_values_are_sorted():
    df = pd.DataFrame({"source": pd.Series(["a", pd.NA, "a"], dtype="string"), "downloads": [1, 2, 3]})
    result = check_input(df, expected_values={"source": (source for source in ["c", "b", "a", "b"])})
    assert not result.passed
    assert result.to_dict()["issues"] == [
        {"code": "missing_expected_values", "column": "source", "missing_values": ["b", "c"]},
    ]


def test_blocks_empty_and_ambiguous_columns_unless_empty_is_permitted():
    empty = pd.DataFrame({"source": []})
    assert check_input(empty).issues[0].code == "too_few_rows"
    assert check_input(empty, min_rows=0).passed
    duplicate = pd.DataFrame([["x", "y"]], columns=["source", "source"])
    assert check_input(duplicate).issues[0].code == "duplicate_column_names"


def test_reports_missing_manifest_and_required_columns_once():
    result = check_input(
        pd.DataFrame({"a": [1]}),
        required_columns=["source", "episode_id"],
        expected_values={"source": ["x"]},
    )
    assert [(issue.code, issue.column) for issue in result.issues] == [
        ("missing_column", "source"), ("missing_column", "episode_id"),
    ]


def test_payload_omits_samples_and_does_not_modify_data():
    df = pd.DataFrame({"token": ["not-for-the-agent", "not-for-the-agent"]})
    snapshot = df.copy()
    result = check_input(df, validator=Validator().unique("token"))
    assert result.to_dict()["issues"] == [
        {"code": "validation_failed", "column": "token", "rule": "unique", "affected_rows": 2},
    ]
    assert "not-for-the-agent" not in json.dumps(result.to_dict())
    pd.testing.assert_frame_equal(df, snapshot)


def test_bad_config_is_not_mistaken_for_a_valid_batch():
    df = pd.DataFrame({"source": ["a"]})
    with pytest.raises(TypeError):
        check_input(df, expected_values={"source": "a"})
    with pytest.raises(TypeError):
        check_input(df, expected_values={"source": [1]})
    with pytest.raises(ValueError):
        check_input(df, min_rows=-1)


@pytest.mark.parametrize("values", [
    ["2020-01-01T01:00:00+01:00", "2099-01-01T02:00:00+02:00"],
    ["2020-01-01T01:00:00", "2099-01-01T02:00:00+02:00"],
    ["not-a-date", "2020-01-01"],
])
def test_date_rule_blocks_unparseable_batch_without_raising(values):
    df = pd.DataFrame({"dt": values})
    result = check_input(df, validator=Validator().date_not_in_future("dt"))
    assert not result.passed
    assert result.to_dict()["issues"] == [{
        "code": "validation_failed", "column": "dt",
        "rule": "date_not_in_future", "affected_rows": 0,
    }]


def test_repeated_refresh_never_silently_drops_coverage():
    partial = pd.DataFrame({"source": ["audio"]})
    one_shot = {"source": iter(("audio", "web"))}
    assert not check_input(partial, expected_values=one_shot).passed
    with pytest.raises(ValueError, match="Expected values must not be empty"):
        check_input(partial, expected_values=one_shot)

    reusable = {"source": ("audio", "web")}
    for _ in range(2):
        assert not check_input(partial, expected_values=reusable).passed
    assert check_input(pd.DataFrame({"source": ["audio", "web"]}), expected_values=reusable).passed
    assert check_input(partial, expected_values={}).passed


def test_hierarchical_columns_never_satisfy_a_row_value_check():
    columns = pd.MultiIndex.from_tuples([("source", "audio"), ("source", "web")])
    frame = pd.DataFrame([["editorial", "editorial"]], columns=columns)
    for kwargs in (
        {"required_columns": ("source",)},
        {"expected_values": {"source": ("web",)}},
        {"validator": Validator().unique("source")},
    ):
        result = check_input(frame, **kwargs)
        assert not result.passed
        assert [issue.code for issue in result.issues] == ["hierarchical_column_names"]
    assert check_input(pd.DataFrame({"source": ["web"]}), expected_values={"source": ("web",)}).passed
    assert not check_input(pd.DataFrame({"source": ["editorial"]}), expected_values={"source": ("web",)}).passed
    rows = pd.MultiIndex.from_tuples([("today", 1)])
    assert check_input(pd.DataFrame({"source": ["web"]}, index=rows), expected_values={"source": ("web",)}).passed
