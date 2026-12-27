"""Check that a batch agrees with fetch metadata recorded by its loader."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

import pandas as pd


def _require_id(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


@dataclass(frozen=True)
class SourceReceipt:
    """One terminal fetch outcome per source per run; None means the fetch failed."""

    source: str
    run_id: str
    rows: Optional[int]

    def __post_init__(self) -> None:
        _require_id(self.source, "source")
        _require_id(self.run_id, "run_id")
        if self.rows is not None and (type(self.rows) is not int or self.rows < 0):
            raise ValueError("rows must be a nonnegative integer or None.")


@dataclass(frozen=True)
class SourceIssue:
    """A blocking condition; source, when present, is a configured source ID."""

    code: str
    source: Optional[str] = None
    reported_rows: Optional[int] = None
    actual_rows: Optional[int] = None


@dataclass(frozen=True)
class SourceCheck:
    """A JSON-ready verdict; it does not fetch, retry, or persist anything."""

    issues: tuple[SourceIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "issues": [
                {key: value for key, value in asdict(issue).items() if value is not None}
                for issue in self.issues
            ],
        }


def check_sources(
    df: pd.DataFrame,
    *,
    expected_sources: Iterable[str],
    receipts: Iterable[SourceReceipt],
    run_id: str,
    source_column: str = "source",
) -> SourceCheck:
    """Require fresh successful receipts and reconcile counts against the payload.

    Use a unique run ID per batch and collect receipts from the loader, not the
    payload or an agent. Pass raw fetched rows with loader-assigned source IDs,
    before transformations that change counts. A successful zero-row source
    needs no placeholder row. For retries, pass just the terminal receipt for
    each source. Use check_input separately for schema, row rules and minimum size.
    This checks consistency, not the authenticity of provided receipts or rows.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("check_sources expects a pandas DataFrame.")
    _require_id(run_id, "run_id")
    _require_id(source_column, "source_column")
    if isinstance(expected_sources, (str, bytes)):
        raise TypeError("expected_sources must be an iterable of source IDs.")
    expected: set[str] = set()
    for source in expected_sources:
        _require_id(source, "expected source")
        if source in expected:
            raise ValueError("expected_sources must not contain duplicates.")
        expected.add(source)
    if not expected:
        raise ValueError("expected_sources must not be empty.")

    issues = []
    by_source: dict[str, list[SourceReceipt]] = defaultdict(list)
    unexpected_receipt = False
    for receipt in receipts:
        if not isinstance(receipt, SourceReceipt):
            raise TypeError("receipts must contain SourceReceipt objects.")
        if receipt.source in expected:
            by_source[receipt.source].append(receipt)
        else:
            unexpected_receipt = True
    if unexpected_receipt:
        issues.append(SourceIssue("unexpected_receipt"))

    labels = df.get(source_column)
    counts: Optional[Counter[str]] = None
    if labels is None:
        issues.append(SourceIssue("missing_source_column"))
    elif not isinstance(labels, pd.Series):
        issues.append(SourceIssue("ambiguous_source_column"))
    else:
        counts = Counter()
        invalid = 0
        unexpected = 0
        for label in labels:
            if not isinstance(label, str) or not label.strip():
                invalid += 1
            elif label not in expected:
                unexpected += 1
            else:
                counts[label] += 1
        if invalid:
            issues.append(SourceIssue("invalid_row_source", actual_rows=invalid))
        if unexpected:
            issues.append(SourceIssue("unexpected_row_source", actual_rows=unexpected))

    for source in sorted(expected):
        matches = by_source[source]
        if not matches:
            issues.append(SourceIssue("missing_receipt", source))
        elif len(matches) > 1:
            issues.append(SourceIssue("duplicate_receipt", source))
        else:
            receipt = matches[0]
            if receipt.run_id != run_id:
                issues.append(SourceIssue("stale_receipt", source))
            elif receipt.rows is None:
                issues.append(SourceIssue("source_fetch_failed", source))
            elif counts is not None and receipt.rows != counts[source]:
                issues.append(SourceIssue("source_row_count_mismatch", source, receipt.rows, counts[source]))

    return SourceCheck(tuple(issues))
