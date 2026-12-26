"""Tests for datatrusted.joins."""

from __future__ import annotations

import pandas as pd
import pytest

from datatrusted.joins import check_join


class TestCheckJoin:
    def test_clean_one_to_one_join(self):
        left = pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]})
        right = pd.DataFrame({"id": [1, 2, 3], "b": [10, 20, 30]})
        report = check_join(left, right, on="id")
        assert report.left_duplicates == 0
        assert report.right_duplicates == 0
        assert report.unmatched_left == 0
        assert report.unmatched_right == 0
        assert report.is_many_to_many is False
        assert report.warnings == []

    def test_detects_left_duplicates(self):
        left = pd.DataFrame({"id": [1, 1, 2], "a": ["x", "x2", "y"]})
        right = pd.DataFrame({"id": [1, 2], "b": [10, 20]})
        report = check_join(left, right, on="id")
        assert report.left_duplicates == 1
        assert any("left" in w.lower() for w in report.warnings)

    def test_detects_right_duplicates(self):
        left = pd.DataFrame({"id": [1, 2], "a": ["x", "y"]})
        right = pd.DataFrame({"id": [1, 1, 2], "b": [10, 11, 20]})
        report = check_join(left, right, on="id")
        assert report.right_duplicates == 1

    def test_detects_many_to_many(self):
        left = pd.DataFrame({"id": [1, 1, 2], "a": ["x", "x2", "y"]})
        right = pd.DataFrame({"id": [1, 1, 2], "b": [10, 11, 20]})
        report = check_join(left, right, on="id")
        assert report.is_many_to_many is True
        assert any("many-to-many" in w.lower() for w in report.warnings)

    def test_detects_unmatched_left_keys(self):
        left = pd.DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]})
        right = pd.DataFrame({"id": [1, 2], "b": [10, 20]})
        report = check_join(left, right, on="id")
        assert report.unmatched_left == 1  # id=3 has no match

    def test_detects_unmatched_right_keys(self):
        left = pd.DataFrame({"id": [1, 2], "a": ["x", "y"]})
        right = pd.DataFrame({"id": [1, 2, 3], "b": [10, 20, 30]})
        report = check_join(left, right, on="id")
        assert report.unmatched_right == 1

    def test_missing_key_column_adds_warning(self):
        left = pd.DataFrame({"id": [1, 2]})
        right = pd.DataFrame({"other_id": [1, 2]})
        report = check_join(left, right, on="id")
        assert any("not found in right" in w for w in report.warnings)

    def test_composite_key(self):
        left = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 1], "val": [10, 20, 30]})
        right = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 1], "info": ["x", "y", "z"]})
        report = check_join(left, right, on=["a", "b"])
        assert report.left_duplicates == 0
        assert report.right_duplicates == 0
        assert report.unmatched_left == 0

    def test_to_dict_keys(self):
        left = pd.DataFrame({"id": [1, 2]})
        right = pd.DataFrame({"id": [1, 2]})
        report = check_join(left, right, on="id")
        d = report.to_dict()
        assert "on" in d
        assert "left_duplicates" in d
        assert "is_many_to_many" in d
        assert "warnings" in d

    def test_shapes_recorded(self):
        left = pd.DataFrame({"id": [1, 2, 3]})
        right = pd.DataFrame({"id": [1, 2], "extra": ["a", "b"]})
        report = check_join(left, right, on="id")
        assert report.left_shape == (3, 1)
        assert report.right_shape == (2, 2)

    def test_string_key_normalised_to_list(self):
        left = pd.DataFrame({"id": [1]})
        right = pd.DataFrame({"id": [1]})
        report = check_join(left, right, on="id")
        assert isinstance(report.on, list)
        assert report.on == ["id"]

    def test_duplicates_on_disjoint_keys_are_not_many_to_many(self):
        left = pd.DataFrame({"id": [1, 1, 2]})
        right = pd.DataFrame({"id": [1, 2, 2]})
        report = check_join(left, right, on="id")
        assert report.left_duplicates == report.right_duplicates == 1
        assert not report.is_many_to_many

    def test_composite_join_is_not_checked_using_only_available_keys(self):
        left = pd.DataFrame({"id": [1, 1], "date": ["Mon", "Tue"]})
        right = pd.DataFrame({"id": [1, 1]})
        report = check_join(left, right, on=["id", "date"])
        assert not report.is_many_to_many
        assert report.left_duplicates == report.right_duplicates == 0
        assert any("not checked" in warning for warning in report.warnings)

    def test_null_keys_match_and_expand_like_pandas_merge(self):
        left = pd.DataFrame({"id": [1, None, None]})
        right = pd.DataFrame({"id": [2, float("nan"), float("nan")]})
        report = check_join(left, right, on="id")
        assert report.is_many_to_many
        assert report.left_duplicates == report.right_duplicates == 1
        assert report.unmatched_left == report.unmatched_right == 1
        assert any("null" in warning.lower() for warning in report.warnings)

    @pytest.mark.parametrize("left_ambiguous,right_ambiguous", [
        (True, True), (True, False), (False, True),
    ])
    def test_ambiguous_requested_key_is_not_checked(self, left_ambiguous, right_ambiguous):
        ambiguous = pd.DataFrame([[1, 10], [2, 20]], columns=["id", "id"])
        clean = pd.DataFrame({"id": [1, 2]})
        left = ambiguous if left_ambiguous else clean
        right = ambiguous if right_ambiguous else clean
        with pytest.raises(ValueError):
            left.merge(right, on="id")
        report = check_join(left, right, on="id")
        assert any("Join not checked" in warning for warning in report.warnings)
        assert any("ambiguous in left" in warning for warning in report.warnings) == left_ambiguous
        assert any("ambiguous in right" in warning for warning in report.warnings) == right_ambiguous
        assert report.left_duplicates == report.right_duplicates == 0
        assert report.unmatched_left == report.unmatched_right == 0

    def test_ambiguous_composite_key_is_not_checked(self):
        left = pd.DataFrame([[1, "Mon", "Tue"]], columns=["id", "day", "day"])
        right = pd.DataFrame({"id": [1], "day": ["Mon"]})
        report = check_join(left, right, on=["id", "day"])
        assert any("['day'] ambiguous in left" in warning for warning in report.warnings)
        assert any("Join not checked" in warning for warning in report.warnings)

    def test_unrelated_duplicate_payload_columns_are_allowed(self):
        left = pd.DataFrame([[1, 10, 20], [2, 30, 40]], columns=["id", "val", "val"])
        right = pd.DataFrame({"id": [1, 2]})
        assert len(left.merge(right, on="id")) == 2
        assert check_join(left, right, on="id").warnings == []

    def test_partial_multiindex_key_is_not_checked(self):
        columns = pd.MultiIndex.from_tuples([("id", "a"), ("id", "b")])
        frame = pd.DataFrame([[1, 10], [2, 20]], columns=columns)
        with pytest.raises(ValueError):
            frame.merge(frame, on="id")
        report = check_join(frame, frame, on="id")
        assert any("ambiguous in left" in warning for warning in report.warnings)
        assert any("Join not checked" in warning for warning in report.warnings)

    @pytest.mark.parametrize("left_collision,right_collision", [
        (True, False), (False, True), (True, True),
    ])
    def test_key_shared_with_row_index_name_is_not_checked(self, left_collision, right_collision):
        left = pd.DataFrame({"id": [1], "x": [3]})
        right = pd.DataFrame({"id": [1], "y": [5]})
        if left_collision:
            left = left.rename_axis("id")
        if right_collision:
            right = right.rename_axis("id")
        with pytest.raises(ValueError):
            left.merge(right, on="id")
        report = check_join(left, right, on="id")
        assert any("Join not checked" in warning for warning in report.warnings)
        assert any("ambiguous in left" in warning for warning in report.warnings) == left_collision
        assert any("ambiguous in right" in warning for warning in report.warnings) == right_collision

    def test_composite_key_shared_with_index_name_is_not_checked(self):
        left = pd.DataFrame({"id": [1], "region": ["a"]}).rename_axis("region")
        right = pd.DataFrame({"id": [1], "region": ["a"]})
        with pytest.raises(ValueError):
            left.merge(right, on=["id", "region"])
        report = check_join(left, right, on=["id", "region"])
        assert any("['region'] ambiguous in left" in warning for warning in report.warnings)
        assert any("Join not checked" in warning for warning in report.warnings)

    def test_key_shared_with_row_multiindex_level_is_not_checked(self):
        left = pd.DataFrame({"id": [1]}, index=pd.MultiIndex.from_tuples([(5, 6)], names=["a", "id"]))
        right = pd.DataFrame({"id": [1]})
        with pytest.raises(ValueError):
            left.merge(right, on="id")
        report = check_join(left, right, on="id")
        assert any("ambiguous in left" in warning for warning in report.warnings)
        assert any("Join not checked" in warning for warning in report.warnings)

    def test_non_key_index_name_is_allowed(self):
        left = pd.DataFrame({"id": [1]}).rename_axis("record")
        right = pd.DataFrame({"id": [1]}).rename_axis("other")
        assert len(left.merge(right, on="id")) == 1
        assert check_join(left, right, on="id").warnings == []
