"""A JSON-ready input gate for agent and batch workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import pandas as pd

from datatrusted.rules import Validator


@dataclass(frozen=True)
class InputIssue:
    """A blocking condition with a stable code and no sampled row values."""

    code: str
    column: Optional[str] = None
    missing_values: Tuple[str, ...] = ()
    rule: Optional[str] = None
    affected_rows: Optional[int] = None


@dataclass(frozen=True)
class InputCheck:
    """Preflight result; passing means the supplied checks passed, not that data is true."""

    row_count: int
    min_rows: int
    issues: Tuple[InputIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        """Return a JSON-ready decision without raw rows or validation samples."""
        details = []
        for issue in self.issues:
            item: dict[str, Any] = {"code": issue.code}
            if issue.column is not None:
                item["column"] = issue.column
            if issue.missing_values:
                item["missing_values"] = list(issue.missing_values)
            if issue.rule is not None:
                item["rule"] = issue.rule
            if issue.affected_rows is not None:
                item["affected_rows"] = issue.affected_rows
            details.append(item)
        return {
            "passed": self.passed,
            "row_count": self.row_count,
            "min_rows": self.min_rows,
            "issues": details,
        }


def check_input(
    df: pd.DataFrame,
    *,
    required_columns: Sequence[str] = (),
    expected_values: Optional[Mapping[str, Iterable[str]]] = None,
    min_rows: int = 1,
    validator: Optional[Validator] = None,
) -> InputCheck:
    """Check input before publishing it or exposing it to an agent.

    Values in each manifest column must be strings (for example, source IDs).
    Every expected value must appear at least once; extra values are allowed.
    Column headers must be flat (not a pandas column MultiIndex).
    Each manifest entry must contain at least one value. Use tuples or lists
    for repeated checks; a consumed iterator cannot supply a coverage policy.
    Use a Validator for row-level requirements such as uniqueness or non-null
    values. An empty batch is blocked by default; explicitly set min_rows=0
    if it is allowed. The core checks are deterministic; a supplied validator
    may depend on time or external state. The core gate does not use a model,
    network access, or data mutation.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("check_input expects a pandas DataFrame.")
    if type(min_rows) is not int or min_rows < 0:
        raise ValueError("min_rows must be a nonnegative integer.")
    if isinstance(required_columns, (str, bytes)):
        raise TypeError("required_columns must be a sequence of column names.")

    issues = []
    row_count = len(df)

    if row_count < min_rows:
        issues.append(InputIssue(code="too_few_rows"))
    if not df.columns.is_unique:
        issues.append(InputIssue(code="duplicate_column_names"))
        return InputCheck(row_count, min_rows, tuple(issues))
    if isinstance(df.columns, pd.MultiIndex):
        issues.append(InputIssue(code="hierarchical_column_names"))
        return InputCheck(row_count, min_rows, tuple(issues))

    manifest = expected_values if expected_values is not None else {}
    for column in dict.fromkeys([*required_columns, *manifest]):
        if column not in df.columns:
            issues.append(InputIssue(code="missing_column", column=column))

    for column, values in manifest.items():
        if isinstance(values, (str, bytes)):
            raise TypeError("Expected values must be an iterable of strings, not one string.")
        expected = set()
        for value in values:
            if not isinstance(value, str):
                raise TypeError("Expected values must be strings.")
            expected.add(value)
        if not expected:
            raise ValueError(
                "Expected values must not be empty. Use a list or tuple for repeated checks, "
                "or omit the manifest entry if no coverage check is intended."
            )
        if column not in df.columns:
            continue
        seen = {value for value in df[column] if isinstance(value, str)}
        if missing := tuple(sorted(expected - seen)):
            issues.append(InputIssue(code="missing_expected_values", column=column, missing_values=missing))

    if validator is not None:
        for violation in validator.validate(df).violations:
            issues.append(InputIssue(
                code="validation_failed",
                column=violation.column,
                rule=violation.rule,
                affected_rows=violation.affected_rows,
            ))

    return InputCheck(row_count, min_rows, tuple(issues))
