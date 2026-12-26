"""
Join integrity checks.

Before merging two DataFrames, verify that the join keys behave as expected:
no unexpected duplicates, no unmatched rows, and no accidental many-to-many
fan-out.
"""

from __future__ import annotations

from collections import Counter
from typing import List, Union

import pandas as pd
from pandas.api.types import is_scalar

from datatrusted.models import JoinReport

_NULL_KEY = object()


def check_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: Union[str, List[str]],
) -> JoinReport:
    """Analyse the integrity of a potential join between *left* and *right*.

    Parameters
    ----------
    left:
        Left DataFrame.
    right:
        Right DataFrame.
    on:
        Column name(s) to join on. Can be a single string or a list.
        Each requested key must select exactly one column on each side, and
        must not also name a row index level.
        As in pandas merge, missing key values match other missing values.
        If a key is missing or ambiguous, a 'Join not checked' warning is
        returned; the zero-valued counts are not a successful audit.

    Returns
    -------
    JoinReport
    """
    if isinstance(on, str):
        on = [on]

    warnings: List[str] = []

    # ------------------------------------------------------------------
    # Validate that all requested key columns exist and are unambiguous
    # ------------------------------------------------------------------
    missing_left = [c for c in on if c not in left.columns]
    missing_right = [c for c in on if c not in right.columns]

    if missing_left:
        warnings.append(
            f"Key column(s) {missing_left} not found in left DataFrame."
        )
    if missing_right:
        warnings.append(
            f"Key column(s) {missing_right} not found in right DataFrame."
        )

    ambiguous_left = [
        c for c in on
        if c in left.columns and (c in left.index.names or not isinstance(left[c], pd.Series))
    ]
    ambiguous_right = [
        c for c in on
        if c in right.columns and (c in right.index.names or not isinstance(right[c], pd.Series))
    ]

    if ambiguous_left:
        warnings.append(f"Key column(s) {ambiguous_left} ambiguous in left DataFrame.")
    if ambiguous_right:
        warnings.append(f"Key column(s) {ambiguous_right} ambiguous in right DataFrame.")

    if missing_left or missing_right or ambiguous_left or ambiguous_right or not on:
        warnings.append("Join not checked: supply all key columns uniquely in both DataFrames.")
        return JoinReport(
            on=on,
            left_shape=left.shape,
            right_shape=right.shape,
            left_duplicates=0,
            right_duplicates=0,
            unmatched_left=0,
            unmatched_right=0,
            is_many_to_many=False,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Duplicate key detection
    # ------------------------------------------------------------------
    left_key_counts = _key_counts(left, on)
    right_key_counts = _key_counts(right, on)
    left_dup_keys = {key for key, count in left_key_counts.items() if count > 1}
    right_dup_keys = {key for key, count in right_key_counts.items() if count > 1}
    left_duplicates = sum(left_key_counts[key] - 1 for key in left_dup_keys)
    right_duplicates = sum(right_key_counts[key] - 1 for key in right_dup_keys)

    if left_duplicates:
        warnings.append(
            f"Left DataFrame has {left_duplicates} extra row(s) with duplicate "
            f"join keys on {on}. Matching keys can expand a right join."
        )
    if right_duplicates:
        warnings.append(
            f"Right DataFrame has {right_duplicates} extra row(s) with duplicate "
            f"join keys on {on}. Matching keys can expand a left join."
        )
    if any(_NULL_KEY in key for key in left_key_counts) or any(
        _NULL_KEY in key for key in right_key_counts
    ):
        warnings.append("Null join keys detected. pandas can match null keys to each other.")

    is_many_to_many = bool(left_dup_keys & right_dup_keys)
    if is_many_to_many:
        warnings.append(
            "At least one matching key is duplicated on both sides: "
            "this is a many-to-many join that can multiply rows for that key."
        )

    only_in_left = left_key_counts.keys() - right_key_counts.keys()
    only_in_right = right_key_counts.keys() - left_key_counts.keys()
    unmatched_left = sum(left_key_counts[key] for key in only_in_left)
    unmatched_right = sum(right_key_counts[key] for key in only_in_right)

    if unmatched_left > 0:
        warnings.append(
            f"{unmatched_left} row(s) in the left DataFrame have no matching "
            f"key in the right DataFrame ({len(only_in_left)} distinct key(s) unmatched). "
            "An inner join will drop these rows."
        )
    if unmatched_right > 0:
        warnings.append(
            f"{unmatched_right} row(s) in the right DataFrame have no matching "
            f"key in the left DataFrame ({len(only_in_right)} distinct key(s) unmatched). "
            "An inner join will drop these rows."
        )

    return JoinReport(
        on=on,
        left_shape=left.shape,
        right_shape=right.shape,
        left_duplicates=left_duplicates,
        right_duplicates=right_duplicates,
        unmatched_left=unmatched_left,
        unmatched_right=unmatched_right,
        is_many_to_many=is_many_to_many,
        warnings=warnings,
    )


def _key_counts(df: pd.DataFrame, keys: List[str]) -> Counter:
    """Count composite keys; treat pandas missing scalars as a common value."""
    return Counter(
        tuple(_NULL_KEY if is_scalar(value) and pd.isna(value) else value for value in row)
        for row in df[keys].itertuples(index=False, name=None)
    )
