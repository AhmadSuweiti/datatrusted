"""Deliberately minimal validation events for caller-selected destinations."""

from __future__ import annotations

from typing import Union

from datatrusted.contracts import ContractCheck
from datatrusted.freshness import FreshnessCheck
from datatrusted.preflight import InputCheck
from datatrusted.sources import SourceCheck

ValidationCheck = Union[InputCheck, SourceCheck, ContractCheck, FreshnessCheck]

# Explicit review list; do not echo unknown strings as codes.
_SHARED_CODES = frozenset({
    "too_few_rows", "duplicate_column_names", "hierarchical_column_names",
    "missing_column", "missing_expected_values", "validation_failed",
    "unexpected_receipt", "missing_source_column", "ambiguous_source_column",
    "invalid_row_source", "unexpected_row_source", "missing_receipt",
    "duplicate_receipt", "stale_receipt", "source_fetch_failed",
    "source_row_count_mismatch", "freshness_timestamp_missing",
    "freshness_timestamp_invalid", "freshness_timestamp_future",
    "freshness_timestamp_stale",
})


def validation_event(*checks: ValidationCheck) -> dict:
    """Return a combined verdict and allowlisted unique issue codes.

    Only the supplied checks are represented. No source, contract, run or
    column identifiers, counts, timestamps, values, custom text or advisory
    decisions are emitted. Unknown issue codes collapse to a fixed fallback.
    This does not log, publish or authorize anything; even minimal events can
    expose operational information. The caller must approve the destination.
    """
    if not checks:
        raise ValueError("At least one validation check is required.")
    codes = set()
    for check in checks:
        if isinstance(check, ContractCheck):
            issues = (*check.sources.issues, *check.input.issues)
        elif isinstance(check, (InputCheck, SourceCheck, FreshnessCheck)):
            issues = check.issues
        else:
            raise TypeError("Expected input, source, contract or freshness check results.")
        for issue in issues:
            code = issue.code
            codes.add(code if type(code) is str and code in _SHARED_CODES
                      else "other_blocking_issue")
    return {"passed": all(check.passed for check in checks), "issue_codes": sorted(codes)}
