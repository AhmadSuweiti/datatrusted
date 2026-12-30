"""Synthetic exact pre-match filter, compact vs fragmented local Parquet.

Writes both layouts to a fresh directory, retains them for inspection.
No external data. Generation excluded from per-run HTTP measurements.
Requires optional DuckDB and PyArrow for footer metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from threading import Thread
from time import perf_counter,sleep
from urllib.request import ProxyHandler,Request,build_opener

import duckdb
import pyarrow.parquet as pq
from parquet_runs import RunManager,load_catalog
from server import StudioServer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True,type=Path)
    a=p.parse_args()
    root=a.data_dir.absolute()
    if root.exists() or root.is_symlink() or any(c in str(root) for c in "*?[]"):
        p.error("data-dir must be fresh and literal.")
    root.mkdir(mode=0o700)
    started=perf_counter()
    settings={"threads":2,"memory_limit":"512MB","autoload_known_extensions":False,"autoinstall_known_extensions":False}
    with duckdb.connect(config=settings) as c:
        def write(name,sql,params=()):
            c.execute(f"COPY ({sql}) TO ? (FORMAT PARQUET,COMPRESSION ZSTD,ROW_GROUP_SIZE 122880)",[*params,str(root/name)])
        query="SELECT i::BIGINT id,(i//50000)::INTEGER window_id,(i%8)::INTEGER bucket,(i%1000)::INTEGER amount FROM range(?,?) t(i)"
        write("compact.parquet",query,(0,1200000))
        parts=[]
        for i in range(24):
            name=f"part-{i:02d}.parquet";parts.append(name)
            write(name,query,(50000*i,50000*(i+1)))
        write("lookup.parquet","SELECT i::INTEGER bucket,i::INTEGER group_id FROM range(8) t(i)")
    generated=perf_counter()-started
    projection=[{"name":n,"dtype":t} for n,t in (("window_id","INTEGER"),("bucket","INTEGER"),("amount","INTEGER"))]
    layouts={"compact":["compact.parquet"],"fragmented":parts}
    path=root/"catalog.json"
    path.write_text(json.dumps({"sources":[{"id":k,"name":k,"files":v,"projection":projection} for k,v in layouts.items()]
                               +[{"id":"lookup","name":"lookup","files":["lookup.parquet"]}]}),encoding="utf-8")
    recipe={"version":3,"kind":"filter_inputs_then_join","recipe":{
        "version":1,"kind":"join_aggregate","left_columns":["bucket","amount"],"right_columns":["bucket","group_id"],
        "keys":["bucket"],"how":"inner","cardinality":"many_to_one","group_by":["group_id"],"sum_column":"amount","max_groups":100},
        "filters":[{"side":"left","column":"window_id","dtype":"INTEGER","operator":"eq","value":"23"}]}
    (root/"recipe.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
    oracle={(g,6250,str(6250*(496+g))) for g in range(8)}
    output={}
    with StudioServer(0,runs=RunManager(load_catalog(path))) as server:
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        opener=build_opener(ProxyHandler({}))
        def http(path,body=None):
            req=Request(base+path,data=None if body is None else json.dumps(body).encode(),
                        headers={"Content-Type":"application/json","X-Datatrusted-Studio":"1"})
            with opener.open(req,timeout=10) as r:return r.status,json.load(r)
        try:
            for name,files in layouts.items():
                started=perf_counter()
                status,run=http("/api/parquet/runs",{"left":name,"right":"lookup","recipe":recipe})
                assert status==202
                for polls in range(1,1201):
                    _,run=http("/api/parquet/runs/"+run["id"])
                    if run["status"] in ("succeeded","blocked","failed"):break
                    sleep(.025)
                wall=perf_counter()-started
                assert run["status"]=="succeeded",run.get("error")
                r=run["result"]
                assert r["input_rows"]==[1200000,8] and r["eligible_rows"]==[50000,8]
                assert r["join_check"]["unmatched_left"]==0 and r["joined_rows"]==50000
                assert {tuple(row) for row in r["aggregate"]["rows"]}==oracle
                metadata=[pq.ParquetFile(root/f).metadata for f in files]
                output[name]={"files":len(files),"bytes":sum((root/f).stat().st_size for f in files),
                    "row_groups":sum(m.num_row_groups for m in metadata),"input_rows":r["input_rows"],
                    "eligible_rows":r["eligible_rows"],"joined_rows":r["joined_rows"],"groups":r["aggregate"]["rows"],
                    "http_seconds":round(wall,5),"polls":polls,"registration_ms":r["registration_ms"],
                    "recipe_ms":r["recipe_ms"],"capture_ms":r["capture_ms"],"worker_ms":run["elapsed_ms"]}
        finally:server.shutdown();thread.join(timeout=3)
    print(json.dumps({"versions":{"python":platform.python_version(),"duckdb":duckdb.__version__},
        "threads":2,"buffer_mb":512,"spill_mb":1024,"generation_seconds":round(generated,5),
        "codec":"ZSTD","cache":"after generation; not cold cache","layouts":output,"reference_verified":True},allow_nan=False))


if __name__=="__main__":
    main()
