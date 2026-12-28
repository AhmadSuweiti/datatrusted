"""Offline example: use an independent roster for every reporting refresh.

The fictional provider may return fewer records than requested. Following its
advertised continuation is the loader's responsibility. A matching receipt
for every discovered source is not evidence that discovery was complete.
"""
import pandas as pd

from datatrusted import DataContract, SourceReceipt, check_sources

ROSTER = tuple(f"feed-{i:02}" for i in range(52))
POLICY = DataContract(
    name="monthly-report",
    revision="1",
    expected_sources=ROSTER,
    not_null=("record_id",),
    unique=("record_id",),
)


def discover(*, skip_continuation=False, timeout=False, extra_page=False):
    # Fictional response: you requested 200, but the first page has 50.
    pages = {
        0: (ROSTER[:50], 50),
        50: (ROSTER[50:], 52 if extra_page else None),
        200: ((), None),
    }
    if timeout:
        pages[50 if not extra_page else 52] = TimeoutError()
    cursor = 0
    ids = []
    seen = set()
    while cursor is not None:
        if cursor in seen:
            return tuple(ids), False
        seen.add(cursor)
        response = pages[cursor]
        if isinstance(response, TimeoutError):
            return tuple(ids), False
        records, continuation = response
        ids.extend(records)
        cursor = cursor + 200 if skip_continuation and continuation is not None else continuation
    return tuple(ids), True


def replay(run, **scenario):
    discovered, terminal = discover(**scenario)
    # Our fictional fetch succeeds with one record for each discovered source.
    rows = pd.DataFrame({"source": discovered, "record_id": discovered})
    receipts = tuple(SourceReceipt(source, run, 1) for source in discovered)
    self_derived = check_sources(
        rows, expected_sources=discovered, receipts=receipts, run_id=run,
    )
    result = POLICY.check(rows, receipts=receipts, run_id=run)
    accepted = terminal and result.passed
    return self_derived.passed, result.passed, accepted


def main():
    last_good = None
    for run, expected, scenario in (
        ("full", (True, True, True), {}),
        ("skipped", (True, False, False), {"skip_continuation": True}),
        ("timeout", (True, False, False), {"timeout": True}),
        # Even all 52 matching receipts don't prove the catalog is terminal.
        ("nonterminal", (True, True, False), {"timeout": True, "extra_page": True}),
    ):
        actual = replay(run, **scenario)
        assert actual == expected, (run, actual)
        naive, contract, accepted = actual
        if accepted:
            last_good = run
        print(run, "self-derived:", naive, "contract:", contract,
              "accepted:", accepted, "last good:", last_good)
    assert last_good == "full"


if __name__ == "__main__":
    main()
