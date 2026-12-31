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
        assert req(port,"/api/parquet/runs/"+id+"/summary")[0]==409
        assert req(port,"/api/parquet/runs/"+id+"/executed-recipe")[0]==409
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
    assert req(port,"/api/parquet/runs/"+id+"/summary")[0]==404
    assert req(port,"/api/parquet/runs/"+id+"/executed-recipe")[0]==404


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


def test_run_scoped_summary_and_executed_recipe(service,monkeypatch):
    from datetime import datetime
    from parquet_runs import Source
    from duckdb_engine import EngineError
    manager,port=service
    original=manager.sources["orders"]
    manager.sources["orders"]=Source(original.id,"PRIVATE_SOURCE_LABEL",original.files)
    recipe_a=DEMO_RECIPE
    recipe_b=DEMO_RECIPE|{"group_by":["region"]}
    a_id=start(port,payload())
    a=wait(port,a_id)
    assert a["status"]=="succeeded"
    b_id=start(port,payload("orders","duplicates")|{"recipe":recipe_b})
    b=wait(port,b_id)
    assert b["status"]=="blocked" and b["result"] is None
    prefix="/api/parquet/runs/"
    status,summary_a=req(port,prefix+a_id+"/summary")
    assert status==200
    status,summary_b=req(port,prefix+b_id+"/summary")
    assert status==200
    assert summary_a["run_id"]==a_id and summary_b["run_id"]==b_id and a_id!=b_id
    assert set(summary_a)=={"summary_version","kind","run_id","outcome","created_at","started_at","completed_at",
                            "engine","recipe_version","result_published","timings_ms","evidence"}
    assert summary_a["summary_version"]==1 and summary_a["kind"]=="datatrusted_studio_run_summary"
    assert summary_a["outcome"]=="succeeded" and summary_a["result_published"] is True
    assert summary_a["evidence"]["input_rows"]==[4,2] and summary_a["evidence"]["joined_rows"]==4
    assert summary_a["evidence"]["join_check"]["right_duplicates"]==0
    assert summary_a["evidence"]["aggregate"]=={"groups":2,"exact":True,"contributing_rows":None}
    assert set(summary_a["timings_ms"])=={"worker_elapsed_ms","registration_ms","recipe_ms","capture_ms"}
    assert summary_b["outcome"]=="blocked" and summary_b["result_published"] is False and summary_b["evidence"] is None
    assert set(summary_b["timings_ms"])=={"worker_elapsed_ms"}
    for summary in (summary_a,summary_b):
        times=[datetime.fromisoformat(summary[field]) for field in ("created_at","started_at","completed_at")]
        assert times==sorted(times) and all(t.utcoffset().total_seconds()==0 for t in times)
        assert summary["engine"]["name"]=="duckdb" and summary["engine"]["budget"]["memory_mb"]==512
        encoded=json.dumps(summary,ensure_ascii=False)
        for private in ("PRIVATE_SOURCE_LABEL","orders","campaign_id","amount_cents","region",
                        "North","South","19500","7500","Join blocked","/tmp/"):
            assert private not in encoded
    assert req(port,prefix+a_id+"/executed-recipe")== (200,recipe_a)
    assert req(port,prefix+b_id+"/executed-recipe")== (200,recipe_b)
    # A Python caller cannot mutate the retained executed recipe via export.
    copy=manager.executed_recipe(a_id)
    copy["group_by"].clear()
    assert manager.executed_recipe(a_id)==recipe_a
    assert req(port,prefix+a_id+"/summary",headers={"Origin":"https://example.invalid"})[0]==403
    assert req(port,prefix+a_id+"/executed-recipe",headers={"Host":"example.invalid"})[0]==403
    assert req(port,prefix+"not-a-run/summary")[0]==404
    def fail(*args):
        raise EngineError("PRIVATE_FREE_TEXT_ERROR") from RuntimeError("hidden detail")
    monkeypatch.setattr(manager,"_run_recipe",fail)
    bad_id=start(port,payload())
    bad=wait(port,bad_id)
    assert bad["status"]=="failed" and "PRIVATE_FREE_TEXT_ERROR" in bad["error"]
    _,bad_summary=req(port,prefix+bad_id+"/summary")
    assert bad_summary["outcome"]=="failed" and bad_summary["evidence"] is None
    assert "PRIVATE_FREE_TEXT_ERROR" not in json.dumps(bad_summary)
    assert req(port,prefix+a_id+"/summary")== (200,summary_a)


def test_formula_summary_counts_but_never_operands(service):
    from test_join_recipe import difference_recipe
    _,port=service
    ident=start(port,{"left":"formula_revenue","right":"formula_cost","recipe":difference_recipe().to_dict()})
    assert wait(port,ident)["status"]=="succeeded"
    status,info=req(port,"/api/parquet/runs/"+ident+"/summary")
    assert status==200 and info["recipe_version"]==2
    assert info["evidence"]["joined_rows"]==6 and info["evidence"]["aggregate"]["contributing_rows"]==3
    assert info["evidence"]["join_check"]["unmatched_left"]==1
    assert "18446744073709551610" not in json.dumps(info)
    assert "revenue_cents" not in json.dumps(info) and "cost_cents" not in json.dumps(info)


def test_demo_catalog_uses_canonical_local_paths(tmp_path,monkeypatch):
    import parquet_runs
    real=tmp_path/"real"
    real.mkdir()
    alias=tmp_path/"alias"
    try:
        alias.symlink_to(real,target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks are not available.")
    class Owner:
        name=str(alias)
        def cleanup(self):pass
    monkeypatch.setattr(parquet_runs,"TemporaryDirectory",lambda **kwargs:Owner())
    sources,owner=parquet_runs.demo_catalog()
    assert all(p==p.resolve(strict=True) for s in sources for p in s.files)
    with StudioServer(0,runs=RunManager(sources,demo=True,owner=owner)) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            good=wait(server.server_port,start(server.server_port,payload()))
            assert good["status"]=="succeeded",good.get("error")
        finally:
            server.shutdown();thread.join(timeout=3)


def test_typed_source_projection_through_catalog_http(tmp_path):
    import duckdb
    def write(name,query):
        with duckdb.connect() as c:
            c.execute(f"COPY ({query}) TO ? (FORMAT PARQUET)",[str(tmp_path/name)])
    write("a.parquet","SELECT 1::BIGINT zone, TIMESTAMP '2024-01-01' pickup")
    write("b.parquet","SELECT fee,zone FROM (VALUES (NULL::INTEGER,2::BIGINT),(0,3),(300,4)) t(fee,zone)")
    write("d.parquet","SELECT zone, 'A' region FROM range(1,5) t(zone)")
    entries=[
        {"id":"facts","name":"Facts","files":["a.parquet","b.parquet"],"projection":[{"name":"zone","dtype":"BIGINT"}]},
        {"id":"dim","name":"Dimension","files":["d.parquet"]},
        {"id":"strict","name":"Strict","files":["a.parquet","b.parquet"]},
    ]
    path=tmp_path/"catalog.json";path.write_text(json.dumps({"sources":entries}))
    manager=RunManager(load_catalog(path))
    with StudioServer(0,runs=manager) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        port=server.server_port
        try:
            catalog=req(port,"/api/parquet")[1]
            assert catalog["sources"][0]["approved_projection"] is True
            assert "projection" not in catalog["sources"][0]
            assert req(port,"/api/parquet/schemas",{"left":"facts","right":"dim"})==(200,{
                "facts":{"fields":[{"name":"zone","dtype":"BIGINT"}]},
                "dim":{"fields":[{"name":"zone","dtype":"BIGINT"},{"name":"region","dtype":"VARCHAR"}]}})
            assert req(port,"/api/parquet/schemas",{"left":"strict","right":"dim"})[0]==400
            recipe=DEMO_RECIPE|{"left_columns":["zone"],"right_columns":["zone","region"],
                  "keys":["zone"],"group_by":["region"],"sum_column":"zone"}
            body={"left":"facts","right":"dim","recipe":recipe}
            good_id=start(port,body);good=wait(port,good_id)
            assert good["status"]=="succeeded",good
            assert good["result"]["input_rows"]==[4,4]
            assert good["result"]["input_columns"]==[1,2]
            assert good["result"]["aggregate"]["rows"]==[["A",4,"10"]]
            # Stale metadata cannot approve a retyped column.
            write("b.parquet","SELECT '2' zone, 300 fee")
            bad=wait(port,start(port,body))
            assert bad["status"]=="blocked" and bad["result"] is None
            assert req(port,"/api/parquet/runs/"+good_id)[1]==good
        finally:server.shutdown();thread.join(timeout=3)
    for value in (None,[],[{"name":"zone","dtype":"TIMESTAMP"}],[{"name":"zone","dtype":"BIGINT","cast":True}]):
        entries[0]["projection"]=value
        path.write_text(json.dumps({"sources":entries}))
        with pytest.raises(RunRequestError):load_catalog(path)


def test_filtered_run_counts_export_and_blocked_preserves_result(service):
    _,port=service
    rule={"side":"right","column":"region","dtype":"VARCHAR","operator":"eq","value":"North"}
    data={"version":3,"kind":"filter_inputs_then_join","recipe":DEMO_RECIPE,"filters":[rule]}
    ident=start(port,payload()|{"recipe":data});good=wait(port,ident)
    assert good["status"]=="succeeded",good
    result=good["result"]
    assert result["input_rows"]==[4,2] and result["eligible_rows"]==[4,1]
    assert result["join_check"]["unmatched_left"]==2 and result["joined_rows"]==4
    assert {tuple(r) for r in result["aggregate"]["rows"]}=={("101","North",2,"19500"),("102",None,2,"7500")}
    status,summary=req(port,"/api/parquet/runs/"+ident+"/summary")
    assert status==200 and summary["recipe_version"]==3
    assert summary["evidence"]["eligible_rows"]==[4,1]
    assert "North" not in json.dumps(summary) and "region" not in json.dumps(summary)
    assert req(port,"/api/parquet/runs/"+ident+"/executed-recipe")== (200,data)
    bad=wait(port,start(port,payload()|{"recipe":data|{"filters":[rule|{"dtype":"BIGINT","value":"1"}]}}))
    assert bad["status"]=="blocked" and bad["result"] is None
    assert req(port,"/api/parquet/runs/"+ident)[1]==good


def test_filter_cannot_bypass_raw_registration_budget(tmp_path):
    import duckdb
    from parquet_runs import Source
    def file(name,query):
        p=tmp_path/name
        with duckdb.connect() as c:c.execute(f"COPY ({query}) TO ? (FORMAT PARQUET)",[str(p)])
        return p.resolve()
    good=file("good.parquet","SELECT i::BIGINT id,(i<50) eligible FROM range(1000) t(i)")
    oversized=file("oversized.parquet","SELECT i::BIGINT id,(i<50) eligible FROM range(1200) t(i)")
    dim=file("dim.parquet","SELECT i::BIGINT id FROM range(50) t(i)")
    manager=RunManager([Source("good","Good",(good,)),Source("big","Big",(oversized,)),Source("dim","Dim",(dim,))],max_rows=1000)
    recipe={"version":3,"kind":"filter_inputs_then_join",
            "recipe":{"version":1,"kind":"join_aggregate","left_columns":["id"],"right_columns":["id"],
                      "keys":["id"],"how":"inner","cardinality":"one_to_one","group_by":[],"sum_column":None,"max_groups":100},
            "filters":[{"side":"left","column":"eligible","dtype":"BOOLEAN","operator":"eq","value":True}]}
    with StudioServer(0,runs=manager) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        port=server.server_port
        try:
            body={"left":"good","right":"dim","recipe":recipe}
            ident=start(port,body);result=wait(port,ident)
            assert result["status"]=="succeeded" and result["result"]["eligible_rows"]==[50,50]
            bad=wait(port,start(port,body|{"left":"big"}))
            assert bad["status"]=="blocked" and bad["result"] is None and "row limit" in bad["error"]
            assert req(port,"/api/parquet/runs/"+ident)[1]==result
        finally:server.shutdown();thread.join(timeout=3)


def test_measured_spill_budget_exhaustion_and_recovery(tmp_path):
    from benchmark_spill_http import rehearse
    observed=rehearse(tmp_path)
    assert observed["reference_verified"]
    assert observed["success"]["joined_rows"]==3000000
    assert observed["success"]["max_observed_query_temp_bytes"]>0
    assert observed["success"]["scratch_removed"]
    assert observed["failure"]["outcome"]=="failed"
    assert not observed["failure"]["result_published"]
    assert observed["failure"]["previous_result_preserved"] and observed["failure"]["scratch_removed"]
    assert observed["recovery"]["joined_rows"]==100 and observed["recovery"]["scratch_removed"]


def test_rss_units_and_unsupported_platform(monkeypatch):
    import benchmark_metrics as m
    assert m.rss_mib(262144,"linux")==256.0
    assert m.rss_mib(268435456,"darwin")==256.0
    assert m.rss_mib(268435456,"win32") is None
    monkeypatch.setattr(m.sys,"platform","win32")
    observed=m.peak_process_rss()
    assert observed["peak_process_rss_mib"] is None and observed["rss_collector"]=="unavailable"
