"""Smoke the extracted reviewer bundle through the actual Python CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
from threading import Thread
from time import perf_counter, sleep
from urllib.request import ProxyHandler, Request, build_opener

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--require-no-node",action="store_true")
    a=p.parse_args()
    if a.require_no_node and (shutil.which("node") or shutil.which("npm")):
        raise RuntimeError("No-Node rehearsal requires node and npm absent from PATH.")
    manifest=json.loads((ROOT/"REVIEW_MANIFEST.json").read_text())
    for name,expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    start=perf_counter()
    process=subprocess.Popen([sys.executable,"-u",str(ROOT/"studio/server.py"),"--parquet-demo","--port","0"],
                             cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        lines=queue.Queue()
        def read():
            for line in process.stdout:lines.put(line)
        Thread(target=read,daemon=True).start()
        prefix="Datatrusted Studio: "
        while True:
            line=lines.get(timeout=15)
            if line.startswith(prefix):
                base=line.removeprefix(prefix).strip()
                break
        opener=build_opener(ProxyHandler({}))
        def http(path,body=None,*,json_response=True):
            data=None if body is None else json.dumps(body).encode()
            req=Request(base+path,data=data,headers={"Content-Type":"application/json","X-Datatrusted-Studio":"1"})
            with opener.open(req,timeout=10) as response:
                return json.load(response) if json_response else response.read()
        for path in ("/","/flow.js","/flow.css","/workbench","/parquet","/app.js","/parquet.js","/style.css"):
            assert http(path,json_response=False),path
        catalog=http("/api/parquet")
        assert catalog["enabled"] and catalog["demo"]
        recipe=catalog["default_recipe"]
        startup=perf_counter()-start
        assert http("/api/state")["datasets"]==[]
        original,dimension,duplicate=http("/api/demo",{})["datasets"]
        csv_spec={"left":original["id"],"right":dimension["id"],"keys":["customer_id"],"how":"left","cardinality":"many_to_one"}
        plan=http("/api/join/inspect",csv_spec)
        assert plan["allowed"] and plan["report"]["unmatched_left"]==1
        assert not http("/api/join/inspect",csv_spec|{"right":duplicate["id"]})["allowed"]
        joined=http("/api/join",csv_spec)
        assert joined["rows"]==8
        filtered=http("/api/filter",{"dataset":joined["id"],"column":"amount","operator":"gt","value":100})
        assert filtered["rows"]==3
        def execute(left,right,spec):
            queued=http("/api/parquet/runs",{"left":left,"right":right,"recipe":spec})
            for _ in range(300):
                run=http("/api/parquet/runs/"+queued["id"])
                if run["status"] in ("succeeded","blocked","failed"):return run
                sleep(.025)
            raise RuntimeError("Timed out waiting for recipe.")
        success=execute("orders","campaigns",recipe)
        if success["status"]!="succeeded":
            # This rehearsal uses only fictional generated demo inputs.
            # Surface the real local error and rerun the same stage directly
            # for CI diagnostics rather than weakening production guards.
            from parquet_runs import RunManager, demo_catalog
            from join_recipe import parse_recipe
            sources,owner=demo_catalog()
            manager=RunManager(sources,demo=True,owner=owner)
            try:
                manager._runs["diagnostic"]={}
                manager._run_recipe("diagnostic",manager.sources["orders"],manager.sources["campaigns"],parse_recipe(recipe))
            finally:
                manager.close()
            raise AssertionError(f"Synthetic demo failed: {success['status']}: {success.get('error')}")

        assert {tuple(row) for row in success["result"]["aggregate"]["rows"]}=={("101","North",2,"19500"),("102","South",2,"7500")}
        blocked=execute("orders","duplicates",recipe|{"group_by":["region"]})
        assert blocked["status"]=="blocked" and blocked["result"] is None
        s1=http("/api/parquet/runs/"+success["id"]+"/summary")
        s2=http("/api/parquet/runs/"+blocked["id"]+"/summary")
        assert s1["result_published"] and s1["evidence"]["joined_rows"]==4
        assert not s2["result_published"] and s2["evidence"] is None and s1["run_id"]!=s2["run_id"]
        assert http("/api/parquet/runs/"+success["id"]+"/executed-recipe")==recipe
        formula={"version":2,"kind":"join_difference","left_columns":["id","campaign","revenue_cents"],
                "right_columns":["id","cost_cents"],"keys":["id"],"how":"left","cardinality":"one_to_one",
                "group_by":["campaign"],"max_groups":100,
                "difference":{"left_column":"revenue_cents","right_column":"cost_cents","name":"profit_cents"}}
        v2=execute("formula_revenue","formula_cost",formula)
        assert v2["status"]=="succeeded",v2.get("error")
        assert {tuple(row) for row in v2["result"]["aggregate"]["rows"]}=={
            ("A",3,2,"18446744073709551610"),("B",1,0,None),("C",1,1,"0"),("D",1,0,None)}
        assert http("/api/parquet/runs/"+v2["id"]+"/summary")["evidence"]["aggregate"]["contributing_rows"]==3
        print(json.dumps({"commit":manifest["source_commit"],"node_on_path":bool(shutil.which("node")),
                          "npm_on_path":bool(shutil.which("npm")),"startup_to_static_and_catalog_seconds":round(startup,3),
                          "startup_to_all_checks_seconds":round(perf_counter()-start,3),
                          "csv_demo":True,"checked_join":True,"blocked_join":True,"formula":True,"run_summary":True}))
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()


if __name__=="__main__":
    main()
