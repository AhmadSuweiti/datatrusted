"""Bounded synthetic 100M narrow benchmark through the real Studio HTTP worker."""
from pathlib import Path
import argparse
import json
import resource
import shutil
from threading import Thread
from time import perf_counter,sleep
from urllib.request import ProxyHandler,Request,build_opener

import duckdb

from parquet_runs import RunManager,load_catalog
from server import StudioServer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--rows",type=int,default=100_000)
    a=p.parse_args()
    if not 100_000<=a.rows<=100_000_000:p.error("rows must be 100,000..100,000,000")
    root=a.data_dir.absolute()
    if root.exists() or root.is_symlink() or any(c in str(root) for c in "*?[]"):
        p.error("data-dir must be fresh")
    if shutil.disk_usage(root.parent).free<4*1024**3:p.error("require 4 GiB free disk")
    root.mkdir(mode=0o700); (root/"spill").mkdir()
    fact,dim=root/"facts.parquet",root/"dimension.parquet"
    t=perf_counter()
    with duckdb.connect(config={"threads":2,"memory_limit":"512MB","temp_directory":str(root/"spill"),
          "max_temp_directory_size":"1GB","preserve_insertion_order":False}) as c:
        c.execute("COPY (SELECT i::BIGINT row_id,(i%100000)::INTEGER customer_id,(i%200)::INTEGER amount,(i%5)::TINYINT status FROM range(?) t(i)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[a.rows,str(fact)])
        c.execute("COPY (SELECT i::INTEGER customer_id,(i%100)::INTEGER region FROM range(100000) t(i)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[str(dim)])
    generation=perf_counter()-t
    assert fact.stat().st_size+dim.stat().st_size<2*1024**3
    catalog=root/"catalog.json"
    catalog.write_text(json.dumps({"sources":[{"id":"facts","name":"Facts","files":[fact.name]},
        {"id":"dimension","name":"Dimension","files":[dim.name]}]}))
    spec={"version":1,"kind":"join_aggregate","left_columns":["customer_id","amount"],
          "right_columns":["customer_id","region"],"keys":["customer_id"],"how":"inner",
          "cardinality":"many_to_one","group_by":["region"],"sum_column":"amount","max_groups":100}
    cycles,tail=divmod(a.rows,200);expected={}
    for i in range(200):
        n=cycles+int(i<tail);r=i%100
        count,total=expected.get(r,(0,0));expected[r]=(count+n,total+n*i)
    opener=build_opener(ProxyHandler({}))
    polls=0
    with StudioServer(0,runs=RunManager(load_catalog(catalog))) as server:
        t=Thread(target=server.serve_forever,daemon=True);t.start()
        base=f"http://127.0.0.1:{server.server_port}"
        def request(path,body=None):
            data=json.dumps(body).encode() if body is not None else None
            with opener.open(Request(base+path,data=data,headers={"Content-Type":"application/json","X-Datatrusted-Studio":"1"}),timeout=10) as r:
                return r.status,json.load(r)
        try:
            status,configured=request("/api/parquet")
            assert status==200 and configured["enabled"] and not configured["demo"]
            st=perf_counter()
            status,run=request("/api/parquet/runs",{"left":"facts","right":"dimension","recipe":spec})
            submit=perf_counter()-st;assert status==202
            phases=[]
            for _ in range(1200):
                _,result=request("/api/parquet/runs/"+run["id"]);polls+=1
                if not phases or phases[-1]!=result["phase"]:phases.append(result["phase"])
                if result["status"] in ("succeeded","failed","blocked"):break
                sleep(.05)
            else:raise RuntimeError("Timed out waiting for checked recipe")
            elapsed=perf_counter()-st
            assert result["status"]=="succeeded",result.get("error")
            data=result["result"]
            assert data["joined_rows"]==a.rows and data["input_rows"]==[a.rows,100000]
            assert {r:(n,int(total)) for r,n,total in data["aggregate"]["rows"]}==expected
            print(json.dumps({"rows":a.rows,"fact_columns":4,"dimension_rows":100000,
                  "fact_bytes":fact.stat().st_size,"dimension_bytes":dim.stat().st_size,
                  "generation_seconds":round(generation,4),"submit_seconds":round(submit,4),
                  "http_wall_s":round(elapsed,4),"worker_elapsed_ms":result["elapsed_ms"],
                  "registration_ms":data["registration_ms"],"recipe_ms":data["recipe_ms"],
                  "capture_ms":data["capture_ms"],"polls":polls,"phases":phases,
                  "threads":2,"buffer_mb":512,"peak_process_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
                  "groups":len(expected),"verified":True}),flush=True)
        finally:
            server.shutdown();t.join(timeout=3)


if __name__=="__main__":
    main()
