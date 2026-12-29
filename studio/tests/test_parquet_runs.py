"""Exercise actual asynchronous HTTP routes, the real DuckDB worker and catalog boundary."""
import json
import threading
import time
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from parquet_runs import DEMO_RECIPE, RunManager, RunRequestError, demo_catalog, load_catalog
from server import StudioServer


@pytest.fixture
def service():
    sources,owner=demo_catalog()
    manager=RunManager(sources,demo=True,owner=owner)
    with StudioServer(0,runs=manager) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try: yield manager,server.server_port
        finally: server.shutdown();thread.join(timeout=3)


def req(port,path,body=None,headers=None):
    data=json.dumps(body,allow_nan=False).encode() if body is not None else None
    hdr={"Content-Type":"application/json","X-Datatrusted-Studio":"1"}
    hdr.update(headers or {})
    opener=build_opener(ProxyHandler({}))
    try:
        with opener.open(Request(f"http://127.0.0.1:{port}"+path,data=data,headers=hdr),timeout=5) as r:
            return r.status,json.load(r)
    except HTTPError as exc:
        return exc.code,json.load(exc)


def payload(left="orders",right="campaigns"):
    return {"left":left,"right":right,"recipe":DEMO_RECIPE}


def wait(port,id):
    for _ in range(300):
        status,r=req(port,"/api/parquet/runs/"+id)
        assert status==200
        if r["status"] in ("succeeded","blocked","failed"):return r
        time.sleep(.02)
    pytest.fail("Worker did not complete")


def start(port,body):
    status,r=req(port,"/api/parquet/runs",body)
    assert status==202,r
    return r["id"]


def test_disabled_optional_route():
    with StudioServer(0) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            assert req(server.server_port,"/api/parquet")== (200,{"enabled":False})
            assert req(server.server_port,"/api/parquet/runs",payload())[0]==404
        finally: server.shutdown();thread.join(timeout=3)


def test_status_poll_during_paused_worker_and_repeated_runs(service,monkeypatch):
    manager,port=service
    entered,release=threading.Event(),threading.Event()
    original=manager._run_recipe
    def paused(*args):
        manager._phase(args[0],"Checking keys and executing recipe")
        entered.set()
        if not release.wait(timeout=10):raise RuntimeError("Test barrier")
        return original(*args)
    monkeypatch.setattr(manager,"_run_recipe",paused)
    try:
        id=start(port,payload())
        assert entered.wait(2)
        status,r=req(port,"/api/parquet/runs/"+id)
        assert status==200 and r["status"]=="running" and r["result"] is None
        assert req(port,"/api/parquet/runs",payload())[0]==409
        assert req(port,"/api/demo",{})[0]==409
        assert req(port,"/api/parquet/schemas",{"left":"orders","right":"campaigns"})[0]==409
        assert req(port,"/api/parquet")[1]["active"]==id
    finally:
        release.set()
    good=wait(port,id)
    assert good["status"]=="succeeded"
    expected={("101","North",2,"19500"),("102","South",2,"7500")}
    assert {tuple(x) for x in good["result"]["aggregate"]["rows"]}==expected
    assert good["result"]["join_check"]["allowed"]
    assert good["result"]["joined_rows"]==4
    monkeypatch.setattr(manager,"_run_recipe",original)
    # Previously, one persistent engine refused the 11th repeated recipe.
    for _ in range(12):
        repeat=wait(port,start(port,payload()))
        assert repeat["status"]=="succeeded" and {tuple(x) for x in repeat["result"]["aggregate"]["rows"]}==expected
    assert len(req(port,"/api/parquet")[1]["runs"])==12
    assert req(port,"/api/parquet/runs/"+id)[0]==404


def test_blocked_failed_rerun_preserve_and_exact_wire(service,monkeypatch):
    manager,port=service
    good_id=start(port,payload("precision_orders","precision_campaigns"))
    good=wait(port,good_id)
    assert good["status"]=="succeeded"
    assert {tuple(r) for r in good["result"]["aggregate"]["rows"]}=={
        ("9007199254740992","A",2,"9223372036854775809"),("9007199254740993","B",2,"3")}
    preview=good["result"]["left_preview"]["rows"]
    assert any(r[2] is None for r in preview)
    assert {r[2]["non_finite"] for r in preview if isinstance(r[2],dict)}=={"NaN","Infinity","-Infinity"}
    blocked=wait(port,start(port,payload("orders","duplicates")))
    assert blocked["status"]=="blocked" and blocked["result"] is None and "Join blocked" in blocked["error"]
    assert req(port,"/api/parquet/runs/"+good_id)[1]==good
    def fail(*args):raise RuntimeError("Synthetic worker failure")
    monkeypatch.setattr(manager,"_run_recipe",fail)
    failed=wait(port,start(port,payload()))
    assert failed["status"]=="failed" and failed["result"] is None
    assert req(port,"/api/parquet/runs/"+good_id)[1]==good


def test_catalog_request_security(service):
    manager,port=service
    status,c=req(port,"/api/parquet")
    assert status==200 and c["enabled"] and all(set(s)=={"id","name","files"} for s in c["sources"])
    assert "/tmp/" not in json.dumps(c)
    assert req(port,"/api/parquet/runs",payload(),{"Origin":"https://example.invalid"})[0]==403
    assert req(port,"/api/parquet/runs",payload(),{"Host":"example.invalid"})[0]==403
    assert req(port,"/api/parquet/runs",payload(),{"X-Datatrusted-Studio":""})[0]==403
    assert req(port,"/api/parquet/runs",payload("/etc/passwd","campaigns"))[0]==400
    assert req(port,"/api/parquet/runs",payload()|{"filename":"/tmp/file.parquet"})[0]==400
    assert req(port,"/api/parquet/runs",payload()|{"recipe":DEMO_RECIPE|{"raw_sql":"SELECT 1"}})[0]==400


def test_catalog_locally_configured_relative_paths(tmp_path):
    sources,owner=demo_catalog()
    try:
        # Copy two fictional Parquet files into the test-owned catalog root.
        import shutil
        for i,s in enumerate(sources[:2]):shutil.copyfile(s.files[0],tmp_path/f"{i}.parquet")
        catalog=tmp_path/"catalog.json"
        entries=[{"id":"l","name":"Left","files":["0.parquet"]},{"id":"r","name":"Right","files":["1.parquet"]}]
        catalog.write_text(json.dumps({"sources":entries}))
        got=load_catalog(catalog)
        assert got[0].files==(tmp_path/"0.parquet",)
        entries[1]["files"]=["*.parquet"]
        catalog.write_text(json.dumps({"sources":entries}))
        with pytest.raises(RunRequestError):load_catalog(catalog)
    finally:owner.cleanup()

def test_typed_schema_and_exact_names(service):
    manager,port=service
    status,got=req(port,"/api/parquet/schemas",{"left":"header_orders","right":"header_mapping"})
    assert status==200
    assert got=={
        "header_orders":{"fields":[{"name":" Campaign ID ","dtype":"BIGINT"},{"name":"Ad, spend","dtype":"BIGINT"}]},
        "header_mapping":{"fields":[{"name":" Campaign ID ","dtype":"BIGINT"},{"name":"مدينة","dtype":"VARCHAR"}]},
    }
    assert req(port,"/api/parquet/schemas",{"left":"/tmp/file.parquet","right":"header_mapping"})[0]==400
    assert req(port,"/api/parquet/schemas",{"left":"header_orders","right":"header_mapping"},{"Origin":"https://example.invalid"})[0]==403
    recipe=DEMO_RECIPE|{"left_columns":[" Campaign ID ","Ad, spend"],"right_columns":[" Campaign ID ","مدينة"],
                        "keys":[" Campaign ID "],"group_by":["مدينة"],"sum_column":"Ad, spend"}
    good=wait(port,start(port,{"left":"header_orders","right":"header_mapping","recipe":recipe}))
    assert good["status"]=="succeeded"
    assert {tuple(r) for r in good["result"]["aggregate"]["rows"]}=={("Amman",1,"12"),("Irbid",1,"7")}
    status,wide=req(port,"/api/parquet/schemas",{"left":"wide_schema","right":"header_mapping"})
    assert status==200 and len(wide["wide_schema"]["fields"])==1000
    assert wide["wide_schema"]["fields"][-1]=={"name":"feature_0998","dtype":"INTEGER"}
    # A metadata inspection is never permission to use an incompatible source.
    blocked=wait(port,start(port,{"left":"header_orders","right":"header_wrong_type","recipe":recipe}))
    assert blocked["status"]=="blocked" and blocked["result"] is None

def test_stale_schema_rechecked_before_run(service):
    import shutil
    manager,port=service
    assert req(port,"/api/parquet/schemas",{"left":"header_orders","right":"header_mapping"})[0]==200
    shutil.copyfile(manager.sources["header_wrong_type"].files[0],manager.sources["header_mapping"].files[0])
    recipe=DEMO_RECIPE|{"left_columns":[" Campaign ID ","Ad, spend"],"right_columns":[" Campaign ID ","مدينة"],
                        "keys":[" Campaign ID "],"group_by":["مدينة"],"sum_column":"Ad, spend"}
    blocked=wait(port,start(port,{"left":"header_orders","right":"header_mapping","recipe":recipe}))
    assert blocked["status"]=="blocked" and blocked["result"] is None
    status,revised=req(port,"/api/parquet/schemas",{"left":"header_orders","right":"header_mapping"})
    assert status==200 and revised["header_mapping"]["fields"][0]["dtype"]=="VARCHAR"


def test_formula_run_coverage_and_version_roundtrip(service):
    from test_join_recipe import difference_recipe
    manager,port=service
    recipe=difference_recipe().to_dict()
    run=wait(port,start(port,{"left":"formula_revenue","right":"formula_cost","recipe":recipe}))
    assert run["status"]=="succeeded" and run["recipe"]==recipe
    result=run["result"]
    assert result["joined_rows"]==6 and result["join_check"]["unmatched_left"]==1
    assert {tuple(row) for row in result["aggregate"]["rows"]}=={
        ("A",3,2,"18446744073709551610"),("B",1,0,None),("C",1,1,"0"),("D",1,0,None)}
    bad=recipe|{"difference":recipe["difference"]|{"name":"CAMPAIGN"}}
    assert req(port,"/api/parquet/runs",{"left":"formula_revenue","right":"formula_cost","recipe":bad})[0]==400
