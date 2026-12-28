"""Offline Airtable-shaped refresh recipe; no network, credentials or SDK.

See https://airtable.com/developers/web/api/list-records. A terminal page can
mean the end of a maxRecords-limited or filtered request, not the whole table.
The caller owns request scope and schema verification; datatrusted checks
receipt consistency, not whether the provider returned every intended record.
"""

import json
from copy import deepcopy

import pandas as pd

from datatrusted import SourceReceipt, Validator, check_input, check_sources

SOURCE = "catalog"
FIELDS = {"fldExampleRate": "number"}
FULL_REQUEST = {
    "base": "appExample",
    "table": "tblExampleCatalog",
    "params": {"fields": list(FIELDS), "returnFieldsByFieldId": True},
}
COLUMNS = ("record_id", "rate", "source")


def refresh(previous, *, run_id, request, readable_schema, fetch_page):
    """Return (last-good frame, issues). Publish only a complete accepted refresh.

    The real adapter must use this exact request on every page (only the
    offset changes). Independently verify schema AND readable field projection;
    a schema response alone cannot establish field access. This example
    models that verified information with synthetic metadata.
    """
    # A preview/filter is a different dataset. Do not overwrite this snapshot.
    if request != FULL_REQUEST:
        return previous, ["request_scope_mismatch"]
    if readable_schema != FIELDS:
        return previous, ["schema_or_projection_mismatch"]

    rows = []
    offsets = set()
    offset = None
    try:
        while True:
            page = fetch_page(deepcopy(request), offset)
            records = page["records"]
            if not isinstance(records, list):
                raise ValueError("invalid records array")
            for record in records:
                record_id = record["id"]
                fields = record["fields"]
                if not isinstance(record_id, str) or not record_id:
                    raise ValueError("invalid record ID")
                if not isinstance(fields, dict) or not fields.keys() <= FIELDS.keys():
                    raise ValueError("unexpected field projection")
                # Blank numeric cells may be absent; only after checking the
                # requested/readable field may we interpret omission as null.
                rate = fields.get("fldExampleRate")
                if rate is not None and type(rate) not in (int, float):
                    raise ValueError("unexpected rate type")
                rows.append((record_id, rate, SOURCE))
            if "offset" not in page:
                break
            offset = page["offset"]
            if not isinstance(offset, str) or not offset or offset in offsets:
                raise ValueError("invalid or repeated offset")
            offsets.add(offset)
        frame = pd.DataFrame(rows, columns=COLUMNS)
        frame["rate"] = frame["rate"].astype("Float64")
        receipt = SourceReceipt(SOURCE, run_id, len(rows))
    except (KeyError, TypeError, ValueError, OverflowError, TimeoutError):
        # In production also handle the chosen HTTP client's transport/status
        # errors. Never publish a partial refresh or label it a success.
        frame = pd.DataFrame(columns=COLUMNS)
        receipt = SourceReceipt(SOURCE, run_id, None)

    coverage = check_sources(
        frame, expected_sources=(SOURCE,), receipts=[receipt], run_id=run_id
    )
    table = check_input(
        frame, required_columns=COLUMNS, min_rows=0,
        validator=Validator().unique("record_id"),
    )
    issues = [issue.code for issue in (*coverage.issues, *table.issues)]
    return (previous if issues else frame), issues


def main():
    pages = {
        None: {"records": [{"id": "recDemo1", "fields": {}}], "offset": "page2"},
        "page2": {"records": [{"id": "recDemo2", "fields": {"fldExampleRate": 0}}]},
    }

    def fetch_page(request, offset):
        # Simulates an API returning identical pages with or without a cap
        # exactly equal to the observed row count.
        return deepcopy(pages[offset])

    capped = deepcopy(FULL_REQUEST)
    capped["params"]["maxRecords"] = 2
    for offset in (None, "page2"):
        assert fetch_page(FULL_REQUEST, offset) == fetch_page(capped, offset)

    snapshot, issues = refresh(None, run_id="complete", request=FULL_REQUEST,
                               readable_schema=FIELDS, fetch_page=fetch_page)
    assert not issues and snapshot["rate"].isna().tolist() == [True, False]
    assert snapshot["rate"].iloc[1] == 0
    print(json.dumps({"case": "complete", "accepted": True, "rows": len(snapshot)}))

    filtered = deepcopy(FULL_REQUEST)
    filtered["params"]["view"] = "viwPreview"
    omitted = deepcopy(FULL_REQUEST)
    omitted["params"].pop("fields")
    wrong_table = deepcopy(FULL_REQUEST)
    wrong_table["table"] = "tblOtherCatalog"

    def timeout(request, offset):
        if offset is not None:
            raise TimeoutError()
        return fetch_page(request, offset)

    cases = [
        ("capped", capped, FIELDS, fetch_page, "request_scope_mismatch"),
        ("filtered", filtered, FIELDS, fetch_page, "request_scope_mismatch"),
        ("omitted_projection", omitted, FIELDS, fetch_page, "request_scope_mismatch"),
        ("wrong_table", wrong_table, FIELDS, fetch_page, "request_scope_mismatch"),
        ("removed_field", FULL_REQUEST, {}, fetch_page, "schema_or_projection_mismatch"),
        ("page_timeout", FULL_REQUEST, FIELDS, timeout, "source_fetch_failed"),
        ("bad_payload", FULL_REQUEST, FIELDS, lambda request, offset: {"records": {}},
         "source_fetch_failed"),
    ]
    for name, request, schema, fetch, expected in cases:
        retained, issues = refresh(snapshot, run_id=name, request=request,
                                   readable_schema=schema, fetch_page=fetch)
        assert expected in issues and retained is snapshot
        print(json.dumps({"case": name, "accepted": False, "issues": issues}))

    empty, issues = refresh(snapshot, run_id="empty", request=FULL_REQUEST,
                            readable_schema=FIELDS,
                            fetch_page=lambda request, offset: {"records": []})
    assert not issues and empty.empty and empty is not snapshot
    print(json.dumps({"case": "empty", "accepted": True, "rows": len(empty)}))


if __name__ == "__main__":
    main()
