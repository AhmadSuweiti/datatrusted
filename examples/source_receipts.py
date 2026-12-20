"""Replay identical data with two different source outcomes; no API key needed."""

import json

import pandas as pd

from datatrusted import SourceReceipt, Validator, check_input, check_sources


def main() -> None:
    payload = pd.DataFrame({"record_id": [1, 2], "source": ["audio", "audio"]})
    rules = Validator().unique("record_id")
    accepted_run = None
    for run_id, web_rows in [("web-empty", 0), ("web-timeout", None)]:
        coverage = check_sources(
            payload,
            expected_sources=("audio", "web"),
            receipts=[SourceReceipt("audio", run_id, 2), SourceReceipt("web", run_id, web_rows)],
            run_id=run_id,
        )
        table = check_input(payload, required_columns=("record_id",), validator=rules)
        accepted = coverage.passed and table.passed
        if accepted:
            accepted_run = run_id  # A real caller can atomically replace its saved snapshot here.
        print(json.dumps({
            "run": run_id,
            "accepted": accepted,
            "retained_run": accepted_run,
            "issues": [issue.code for issue in (*coverage.issues, *table.issues)],
        }))


if __name__ == "__main__":
    main()
