"""Offline fictional report adapter: freshness, exact scope and final readiness.

Only this imaginary provider defines complete_before as a scoped exclusive
boundary of data ready to publish. Do not map a real provider's generic
ingestion progress to that field without verifying its semantics.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from numbers import Integral
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from datatrusted import DataContract, DecisionModel, SourceReceipt, check_freshness, validation_event

UTC = timezone.utc
AMMAN = ZoneInfo("Asia/Amman")
AS_OF = datetime(2026, 12, 31, 23, tzinfo=UTC)
FETCHED = AS_OF - timedelta(minutes=5)
KEY = ("source", "clip", "month", "platform")
COLUMNS = (*KEY, "downloads")
POLICY = DataContract(
    "fictional-reports", "1", ("one", "two"),
    required_columns=COLUMNS, not_null=KEY, min_rows=0,
)


@dataclass(frozen=True)
class Scope:
    dataset: str
    start: datetime
    end: datetime

    def __post_init__(self):
        for value in (self.start, self.end):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("Expected aware window boundaries")
        object.__setattr__(self, "start", self.start.astimezone(UTC))
        object.__setattr__(self, "end", self.end.astimezone(UTC))
        if not self.start < self.end:
            raise ValueError("Expected a nonempty half-open window")


def ready(progress: Optional[datetime], expected: Scope) -> bool:
    if progress is None or progress.tzinfo is None or progress.utcoffset() is None:
        return False
    return expected.end <= progress.astimezone(UTC) <= AS_OF


def evaluate(rows, expected, returned, receipts, run, fetched_at, complete_before,
             last_good, consume, *, transient=False):
    contract = POLICY.check(rows, receipts=receipts, run_id=run)
    fresh = check_freshness(fetched_at, as_of=AS_OF, max_age=timedelta(minutes=10))
    # The advisory recommendation knows only the supplied contract. A
    # no_action recommendation is NOT permission to use wrong-period data.
    advice = DecisionModel().recommend(
        contract, retries_remaining=1, transient_fetch_failure=transient,
    )
    if not contract.passed:
        reason = "contract_failed"
    elif not fresh.passed:
        reason = "freshness_failed"
    elif returned != expected:
        reason = "scope_mismatch"
    elif not ready(complete_before, expected):
        reason = "window_not_ready"
    elif not all(isinstance(value, str) and value.strip()
                 for col in KEY for value in rows[col]):
        reason = "invalid_bucket_key"
    elif not all(isinstance(value, Integral) and not isinstance(value, bool) and value >= 0
                 for value in rows["downloads"]):
        reason = "invalid_download_count"
    elif rows.duplicated(subset=list(KEY), keep=False).any():
        reason = "duplicate_bucket"
    else:
        reason = "accepted"

    if reason == "accepted":
        consume(rows)
        # Scope-keyed local demo only, not durable/atomic storage. Caller must
        # serialize updates or guard against out-of-order snapshot promotion.
        last_good[expected] = (run, rows.copy())
        outcome = "published"
    else:
        outcome = "retained" if expected in last_good else "unavailable"
    # Share only fixed reasons and allowlisted gate codes. No raw rows, run
    # IDs, timestamps, scope IDs or counts. Retained scope/age must be shown
    # separately to authorized report readers, never silently called current.
    event = {"outcome": outcome, "reason": reason,
             "validation": validation_event(contract, fresh)}
    return event, advice.action


def main():
    dec = Scope("fictional-monthly", datetime(2026, 12, 1, tzinfo=AMMAN),
                datetime(2027, 1, 1, tzinfo=AMMAN))
    assert dec.start == datetime(2026, 11, 30, 21, tzinfo=UTC)
    assert dec.end == datetime(2026, 12, 31, 21, tzinfo=UTC)
    wrong = Scope(dec.dataset, datetime(2026, 12, 1, tzinfo=UTC),
                  datetime(2027, 1, 1, tzinfo=UTC))
    quarter = Scope("fictional-quarterly", datetime(2026, 10, 1, tzinfo=AMMAN),
                    datetime(2027, 1, 1, tzinfo=AMMAN))
    empty = pd.DataFrame(columns=COLUMNS)
    prior = {}
    calls = []
    def consume(rows):
        calls.append(int(rows["downloads"].sum()))

    scenarios = (
        ("wrong", empty, dec, wrong, (0, 0), FETCHED, AS_OF,
         "scope_mismatch", "unavailable", "no_action", False),
        ("ready-zero", empty, dec, dec, (0, 0), FETCHED, dec.end,
         "accepted", "published", "no_action", False),
        ("pending", empty, dec, dec, (0, 0), FETCHED, dec.end-timedelta(hours=1),
         "window_not_ready", "retained", "no_action", False),
        ("unknown-progress", empty, dec, dec, (0, 0), FETCHED, None,
         "window_not_ready", "retained", "no_action", False),
        ("stale-fetch", empty, dec, dec, (0, 0), AS_OF-timedelta(hours=1), AS_OF,
         "freshness_failed", "retained", "no_action", False),
        ("timeout", empty, dec, dec, (0, None), FETCHED, AS_OF,
         "contract_failed", "retained", "retry_source", True),
    )
    # Each row is a source-scoped report bucket, not a raw download event.
    # Fictional mutually distinct counts; no real cross-provider metric claim.
    buckets = pd.DataFrame([
        ("one", "A", "2026-10", "Apple", 10),
        ("one", "A", "2026-10", "Spotify", 7),
        ("one", "A", "2026-11", "Apple", 9),
        ("two", "A", "2026-10", "Apple", 4),
    ], columns=COLUMNS)
    changed_count = pd.concat([buckets, buckets.iloc[:1].assign(downloads=99)], ignore_index=True)
    invalid_count = buckets.copy()
    invalid_count.loc[0, "downloads"] = -1
    invalid_key = buckets.copy()
    invalid_key.loc[0, "platform"] = None
    scenarios += (
        ("distinct-buckets", buckets, quarter, quarter, (3, 1), FETCHED, quarter.end,
         "accepted", "published", "no_action", False),
        ("duplicate-bucket", changed_count, quarter, quarter, (4, 1), FETCHED, quarter.end,
         "duplicate_bucket", "retained", "no_action", False),
        ("invalid-count", invalid_count, quarter, quarter, (3, 1), FETCHED, quarter.end,
         "invalid_download_count", "retained", "no_action", False),
        ("null-key", invalid_key, quarter, quarter, (3, 1), FETCHED, quarter.end,
         "contract_failed", "retained", "review_data", False),
    )
    for run, rows, scope, actual, counts, fetched, progress, reason, outcome, action, transient in scenarios:
        receipts = tuple(SourceReceipt(source, run, count)
                         for source, count in zip(("one", "two"), counts))
        before = len(calls)
        event, advice = evaluate(rows, scope, actual, receipts, run, fetched, progress,
                                 prior, consume, transient=transient)
        assert event["reason"] == reason and event["outcome"] == outcome, (run, event)
        assert advice == action, (run, advice)
        assert len(calls) - before == (outcome == "published"), (run, calls)
        print(run, event["outcome"], event["reason"])
    assert calls == [0, 30]
    assert prior[dec][0] == "ready-zero" and prior[quarter][0] == "distinct-buckets"


if __name__ == "__main__":
    main()
