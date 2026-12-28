"""Deterministic age checks for caller-supplied, trusted timestamp metadata."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple


@dataclass(frozen=True)
class FreshnessIssue:
    """A fixed issue code, without timestamps or dataset identifiers."""

    code: str


@dataclass(frozen=True)
class FreshnessCheck:
    """An age-check verdict; not a full refresh or publication decision."""

    issues: Tuple[FreshnessIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {"passed": self.passed, "issues": [{"code": i.code} for i in self.issues]}


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Use a timezone-aware datetime.")
    return value.astimezone(timezone.utc)


def check_freshness(
    observed_at: Optional[datetime],
    *,
    as_of: datetime,
    max_age: timedelta,
) -> FreshnessCheck:
    """Check that the supplied observation is between as_of-max_age and as_of.

    Both boundaries are inclusive. Reference time is provided by the caller,
    not read from the system clock. Invalid configuration raises ValueError;
    missing, malformed, naive, future or too-old observations fail the check.
    The caller must choose trustworthy metadata with the right meaning:
    fetch completion time is not an upstream data watermark. This function
    neither verifies a reporting window nor proves a source is complete.
    """
    try:
        reference = _utc(as_of)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("as_of must be a valid timezone-aware datetime.") from exc
    if not isinstance(max_age, timedelta) or not max_age >= timedelta(0):
        raise ValueError("max_age must be a nonnegative timedelta.")
    if observed_at is None:
        return FreshnessCheck((FreshnessIssue("freshness_timestamp_missing"),))
    try:
        observed = _utc(observed_at)
        if observed > reference:
            return FreshnessCheck((FreshnessIssue("freshness_timestamp_future"),))
        if reference - observed > max_age:
            return FreshnessCheck((FreshnessIssue("freshness_timestamp_stale"),))
    except (TypeError, ValueError, OverflowError):
        return FreshnessCheck((FreshnessIssue("freshness_timestamp_invalid"),))
    return FreshnessCheck(())
