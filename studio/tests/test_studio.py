import json
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine
from engine import StudioError, Workspace, read_csv
from server import StudioServer


def test_demo_join_and_filter():
    w = Workspace()
    original, dim, risky = w.demo()["datasets"]
    plan = w.inspect_join(original["id"], dim["id"], ["customer_id"], "left", "many_to_one")
    assert plan["allowed"]
    assert plan["report"]["unmatched_left"] == 1
    assert plan["max_output_rows"] == 8
    joined = w.join(original["id"], dim["id"], ["customer_id"], "left", "many_to_one")
    assert joined["rows"] == 8
    assert joined["parents"] == [original["id"], dim["id"]]
    assert joined["profile"]["missing_cells"] == 3
    result = w.filter(joined["id"], "amount", "gt", 100)
    assert result["rows"] == 3
    assert result["parents"] == [joined["id"]]
    assert w.get(original["id"]).frame.shape == (8, 4)
    blocked = w.inspect_join(original["id"], risky["id"], ["customer_id"], "left", "many_to_one")
    assert not blocked["allowed"] and blocked["report"]["is_many_to_many"]
    with pytest.raises(StudioError):
        w.join(original["id"], risky["id"], ["customer_id"], "left", "many_to_one")
    assert len(w.datasets) == 5


@pytest.mark.parametrize("csv", ["a,a\n1,2\n", "a,b\n1\n", "a,b\n1,2,3\n",
                                "a,b\n1,\"unterminated", "a,\n1,2\n",
                                "a,b\n\n", "a,b\n1,\x00\n"])
def test_bad_csv_rejected(csv):
    with pytest.raises(StudioError):
        read_csv(csv)


def test_valid_quoted_and_bom_header():
    frame = read_csv('\ufeff"a,b",id\n"x,y",1\n')
    assert frame.columns.tolist() == ["a,b", "id"] and frame.iloc[0, 0] == "x,y"


def test_typed_filter_and_empty_gate():
    w = Workspace()
    data = w.upload("data", "a,b,c\n1,x,true\n2,y,false\n,z,true\n")
    for args in [("a", "gt", "1.5"), ("b", "lt", "z"), ("a", "eq", float("inf")), ("c", "eq", "true")]:
        with pytest.raises(StudioError):
            w.filter(data["id"], *args)
    out = w.filter(data["id"], "a", "ne", 1)
    assert out["rows"] == 1  # missing is not a valid inequality result
    null = w.filter(data["id"], "a", "is_null", None)
    assert null["rows"] == 1
    assert w.filter(data["id"], "c", "eq", True)["rows"] == 2
    empty = w.filter(data["id"], "a", "gt", 999)
    assert empty["rows"] == 0
    assert not empty["profile"]["input_gate"]["passed"]


def test_relationship_and_size_block_before_merge(monkeypatch):
    w = Workspace()
    left = w.add("left", pd.DataFrame({"key": [1] * 4000}), [], "test")
    right = w.add("right", pd.DataFrame({"key": [1] * 4000}), [], "test")
    def unexpected(*args, **kwargs):
        raise AssertionError("Blocked join must not materialize")
    monkeypatch.setattr(pd.DataFrame, "merge", unexpected)
    for relationship in ("one_to_one", "many_to_one", "one_to_many"):
        with pytest.raises(StudioError):
            w.join(left["id"], right["id"], ["key"], "left", relationship)
    w.reset()
    left = w.upload("left", "key\n1\n2\n")
    right = w.upload("right", "key,val\n1,a\n1,b\n")
    monkeypatch.setattr(engine, "MAX_ROWS", 3)
    with pytest.raises(StudioError, match="Join blocked"):
        w.join(left["id"], right["id"], ["key"], "left", "one_to_many")


def test_null_join_and_composite_key():
    w = Workspace()
    a = w.upload("a", "a,b,v\n1,x,1\n1,y,2\n")
    b = w.upload("b", "a,b,w\n1,x,3\n1,y,4\n")
    assert not w.inspect_join(a["id"], b["id"], ["a"], "inner", "one_to_one")["allowed"]
    assert w.join(a["id"], b["id"], ["a", "b"], "inner", "one_to_one")["rows"] == 2
    c = w.upload("c", "a,b,w\n1,,3\n")
    assert not w.inspect_join(c["id"], b["id"], ["a", "b"], "inner", "many_to_one")["allowed"]


def test_preview_is_bounded_and_audit_cached(monkeypatch):
    w = Workspace()
    item = w.add("sample", pd.DataFrame({"id": range(1000)}), [], "test")
    def unexpected(*args):
        raise AssertionError("Reading a profile/preview must not rerun audit")
    monkeypatch.setattr(engine, "audit", unexpected)
    assert len(w.preview(item["id"])["rows"]) == 40
    assert w.state()["datasets"][0]["rows"] == 1000
    json.dumps(w.state(), allow_nan=False)


def test_workspace_capacity(tmp_path, monkeypatch):
    w = Workspace()
    monkeypatch.setattr(engine, "MAX_DATASETS", 1)
    w.upload("one", "a\n1\n")
    with pytest.raises(StudioError):
        w.upload("two", "b\n2\n")


def test_http_roundtrip():
    server = StudioServer(0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    opener = build_opener(ProxyHandler({}))

    def req(path, payload=None, headers=None):
        data = json.dumps(payload).encode() if payload is not None else None
        h = {"Content-Type": "application/json", "X-Datatrusted-Studio": "1"}
        h.update(headers or {})
        try:
            with opener.open(Request(base + path, data=data, headers=h), timeout=3) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            return exc.code, json.load(exc)
    try:
        assert req("/api/state")[1]["datasets"] == []
        assert req("/api/demo", {}, {"Origin": "https://example.invalid"})[0] == 403
        assert req("/api/demo", {}, {"Host": "example.invalid"})[0] == 403
        assert req("/api/demo", {}, {"X-Datatrusted-Studio": ""})[0] == 403
        status, result = req("/api/demo", {})
        assert status == 200
        orders, customers, duplicate = result["datasets"]
        params = {"left": orders["id"], "right": customers["id"], "keys": ["customer_id"],
                  "how": "left", "cardinality": "many_to_one"}
        assert req("/api/join/inspect", params)[1]["allowed"]
        status, joined = req("/api/join", params)
        assert status == 200 and joined["rows"] == 8
        result = req("/api/filter", {"dataset": joined["id"], "column": "amount",
                     "operator": "gt", "value": 100})[1]
        assert result["rows"] == 3
        assert len(req("/api/preview/" + result["id"])[1]["rows"]) == 3
        params["right"] = duplicate["id"]
        assert req("/api/join", params)[0] == 400
        assert req("/api/upload", {"name": "x", "csv": "a,a\n1,2\n"})[0] == 400
        # Explicit separator goes through the real upload endpoint, not only the parser.
        text = "\ufeffرمز;المدينة\r\n001;عمّان\r\n1;إربد"
        status, localized = req("/api/upload", {"name": "localized", "csv": text, "delimiter": ";"})
        assert status == 200 and localized["operation"] == "CSV import · semicolon"
        assert req("/api/preview/" + localized["id"])[1]["rows"] == [["001", "عمّان"], ["1", "إربد"]]
        before = req("/api/state")[1]
        assert req("/api/upload", {"name": "invalid", "csv": text, "delimiter": None})[0] == 400
        assert req("/api/state")[1] == before
        assert req("/api/reset", {})[1]["datasets"] == []
        assert req("/../../etc/passwd")[0] == 404
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

def test_import_preserves_zero_prefix_and_literal_na():
    frame = read_csv("id,region,amount\n001,NA,1\n1,,2\n")
    assert frame["id"].tolist() == ["001", "1"]
    assert frame["region"].iloc[0] == "NA"
    assert pd.isna(frame["region"].iloc[1])
    assert frame["amount"].tolist() == [1, 2]


def test_wide_integer_import_filter_and_left_join_exact_identity():
    w = Workspace()
    low, high = 2**53, 2**53 + 1
    invoices = w.upload("invoices", f"invoice,line\n{low},1\n{high},2\n")
    dimension = w.upload("dimension", f"invoice,reference\n{low},{high}\n")
    assert invoices["columns"][0]["kind"] == "integer"
    assert w.preview(invoices["id"])["rows"] == [[str(low), 1], [str(high), 2]]
    result = w.filter(invoices["id"], "invoice", "eq", str(high))
    assert w.preview(result["id"])["rows"] == [[str(high), 2]]
    for invalid in ("9007199254740990.9", 9007199254740990.9, "1e4", "0x10", True, str(2**63)):
        with pytest.raises(StudioError):
            w.filter(invoices["id"], "invoice", "eq", invalid)
    plan = w.inspect_join(invoices["id"], dimension["id"], ["invoice"], "left", "many_to_one")
    assert plan["allowed"] and plan["report"]["unmatched_left"] == 1
    result = w.join(invoices["id"], dimension["id"], ["invoice"], "left", "many_to_one")
    assert w.preview(result["id"])["rows"] == [[str(low), 1, str(high)], [str(high), 2, None]]
    nulls = w.upload("with null", f"invoice,line\n{low},1\n{high},2\n,3\n")
    assert w.preview(nulls["id"])["rows"] == [[str(low), 1], [str(high), 2], [None, 3]]
    mixed = w.upload("mixed", f"invoice,line\n{high},1\n1.5,2\n")
    assert mixed["columns"][0]["kind"] == "text"
    assert w.preview(mixed["id"])["rows"] == [[str(high), 1], ["1.5", 2]]


def test_integer_float_join_blocked_before_inspection_or_execution(monkeypatch):
    w = Workspace()
    low = 2**53
    left = w.upload("invoices", f"invoice,line\n{low},1\n{low+1},2\n")
    right = w.upload("floating", f"invoice,reference\n{low}.0,first\n")
    assert right["columns"][0]["kind"] == "number"
    def unexpected(*args, **kwargs):
        raise AssertionError("Incompatible types must not be checked or merged")
    monkeypatch.setattr(engine, "check_join", unexpected)
    monkeypatch.setattr(pd.DataFrame, "merge", unexpected)
    plan = w.inspect_join(left["id"], right["id"], ["invoice"], "left", "many_to_one")
    assert not plan["allowed"] and plan["report"] is None
    assert "incompatible column types" in plan["reasons"][0]
    with pytest.raises(StudioError):
        w.join(left["id"], right["id"], ["invoice"], "left", "many_to_one")

def test_integer_range_and_signed_boundaries():
    w = Workspace()
    lo, hi = -(2**63), 2**63 - 1
    item = w.upload("bounds", f"n,tag\n{lo},min\n{hi},max\n,missing\n")
    assert w.preview(item["id"])["rows"] == [[str(lo), "min"], [str(hi), "max"], [None, "missing"]]
    assert w.preview(w.filter(item["id"], "n", "eq", str(hi))["id"])["rows"] == [[str(hi), "max"]]
    assert w.preview(w.filter(item["id"], "n", "eq", str(lo))["id"])["rows"] == [[str(lo), "min"]]
    for value in (str(hi + 1), str(lo - 1)):
        with pytest.raises(StudioError, match="outside"):
            w.filter(item["id"], "n", "eq", value)
    text = w.upload("outside", f"n\n{hi+1}\n{hi}\n")
    assert text["columns"][0]["kind"] == "text"
    assert w.preview(text["id"])["rows"] == [[str(hi+1)], [str(hi)]]


@pytest.mark.parametrize("delimiter", [",", ";"])
@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_localized_csv_delimiter_exact_values(delimiter, bom):
    text = bom + delimiter.join(["رمز", "المدينة", "notes"]) + "\r\n" + delimiter.join(["001", "عمّان", '"a,b;c"']) + "\r\n" + delimiter.join(["1", "إربد", '"NA"'])
    w = Workspace()
    item = w.upload("localized", text, delimiter)
    assert [c["name"] for c in item["columns"]] == ["رمز", "المدينة", "notes"]
    assert w.preview(item["id"])["rows"] == [["001", "عمّان", "a,b;c"], ["1", "إربد", "NA"]]
    assert w.get(item["id"]).frame["رمز"].tolist() == ["001", "1"]
    assert item["operation"] == ("CSV import · semicolon" if delimiter == ";" else "CSV import")
    out = w.filter(item["id"], "رمز", "eq", "001")
    assert w.preview(out["id"])["rows"] == [["001", "عمّان", "a,b;c"]]


def test_csv_does_not_guess_separator_or_split_quoted_single_column():
    frame = read_csv("رمز;المدينة\r\n001;عمّان\r\n1;إربد")
    assert frame.columns.tolist() == ["رمز;المدينة"]
    assert frame.iloc[:, 0].tolist() == ["001;عمّان", "1;إربد"]
    for delimiter in (",", ";"):
        notes = read_csv('notes\r\n"عمّان; إربد, NA"\r\n', delimiter)
        assert notes.columns.tolist() == ["notes"]
        assert notes.iloc[0, 0] == "عمّان; إربد, NA"


@pytest.mark.parametrize("delimiter", [None, True, "|", "\\s+", ",;", []])
def test_invalid_csv_delimiter_rejected_without_workspace_change(delimiter):
    w = Workspace()
    prior = w.upload("prior", "a\n1\n")
    with pytest.raises(StudioError, match="CSV separator"):
        w.upload("new", "a;b\n1;2\n", delimiter)
    assert [d["id"] for d in w.state()["datasets"]] == [prior["id"]]


@pytest.mark.parametrize("text", ["a;a\n1;2\n", "a;b\n1\n", 'a;b\n1;"unterminated', "a;b\n1;2;3\n"])
def test_semicolon_malformed_csv_rejected(text):
    with pytest.raises(StudioError):
        read_csv(text, ";")
