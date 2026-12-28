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
    for args in [("a", "gt", "1"), ("b", "lt", "z"), ("a", "eq", float("inf")), ("c", "eq", "true")]:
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
