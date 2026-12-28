"""Reusable, declarative policy for validating raw agent/reporting batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import pandas as pd

from datatrusted.preflight import InputCheck, check_input
from datatrusted.rules import Validator
from datatrusted.sources import SourceCheck, SourceReceipt, check_sources


def _identifier(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string.")


def _snapshot(values: Iterable[str], field: str) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field} must be an iterable of strings, not one string.")
    snapshot = tuple(values)
    for value in snapshot:
        _identifier(value, field)
    if len(set(snapshot)) != len(snapshot):
        raise ValueError(f"{field} must not contain duplicates.")
    return snapshot


@dataclass(frozen=True)
class ContractCheck:
    """Local decision with separate receipt and input check details."""

    name: str
    revision: str
    sources: SourceCheck
    input: InputCheck

    @property
    def passed(self) -> bool:
        return self.sources.passed and self.input.passed

    def to_dict(self) -> dict:
        """Detailed local diagnostics, not an automatically safe logging payload."""
        return {
            "name": self.name,
            "revision": self.revision,
            "passed": self.passed,
            "sources": self.sources.to_dict(),
            "input": self.input.to_dict(),
        }


@dataclass(frozen=True)
class DataContract:
    """A reusable policy for source receipts, columns, row count and row rules.

    Configuration sequences are copied to immutable tuples at construction.
    The caller owns contract names and revisions; they are labels, not proof of
    version identity. Use an independent expected-source roster, not one built
    from the batch or its discovered receipts.

    Only built-in not-null and single-column uniqueness rules are included.
    They imply their columns are required. No mutable Validator, custom code,
    clock, or network is stored. For other rules use check_input separately.
    This policy checks a raw source-labeled batch, not data freshness, request
    scope, receipt authenticity, or permission to publish.
    """

    name: str
    revision: str
    expected_sources: Iterable[str]
    required_columns: Iterable[str] = ()
    not_null: Iterable[str] = ()
    unique: Iterable[str] = ()
    min_rows: int = 1
    source_column: str = "source"

    def __post_init__(self) -> None:
        for field in ("name", "revision", "source_column"):
            _identifier(getattr(self, field), field)
        for field in ("expected_sources", "required_columns", "not_null", "unique"):
            object.__setattr__(self, field, _snapshot(getattr(self, field), field))
        if not self.expected_sources:
            raise ValueError("expected_sources must not be empty.")
        if type(self.min_rows) is not int or self.min_rows < 0:
            raise ValueError("min_rows must be a nonnegative integer.")

    def check(
        self,
        df: pd.DataFrame,
        *,
        receipts: Iterable[SourceReceipt],
        run_id: str,
    ) -> ContractCheck:
        """Evaluate both gates against the same raw snapshot; never mutate it."""
        validator = Validator()
        for column in self.not_null:
            validator.not_null(column)
        for column in self.unique:
            validator.unique(column)
        required = tuple(dict.fromkeys((
            self.source_column, *self.required_columns, *self.not_null, *self.unique,
        )))
        sources = check_sources(
            df, expected_sources=self.expected_sources, receipts=receipts,
            run_id=run_id, source_column=self.source_column,
        )
        table = check_input(
            df, required_columns=required, min_rows=self.min_rows, validator=validator,
        )
        return ContractCheck(self.name, self.revision, sources, table)
