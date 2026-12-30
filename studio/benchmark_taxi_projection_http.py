"""Verify two raw public TLC files through an explicitly approved projection.

Linux benchmark; uses the independently checked Arrow/Python reference from
benchmark_taxi_http. Inputs must be local, no downloads by the application.
Writes only the lookup and catalog to a new working directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from threading import Thread
from time import perf_counter
import platform

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from benchmark_taxi_http import digest, reference, timed_run
from duckdb_engine import EngineError, ParquetEngine
from parquet_runs import RunManager, load_catalog
from server import StudioServer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trips",nargs=2,required=True,type=Path)
    p.add_argument("--zones",required=True,type=Path)
    p.add_argument("--data-dir",required=True,type=Path)
    a=p.parse_args()
    sources=[path.resolve(strict=True) for path in a.trips]
    zones=a.zones.resolve(strict=True)
    root=a.data_dir.absolute()
    if root.exists() or root.is_symlink() or any(c in str(root) for c in "*?[]"):
        p.error("data-dir must be fresh and literal.")
    root.mkdir(mode=0o700)
    hashes=[digest(path) for path in [*sources,zones]]
    start=perf_counter()
    expected=Counter()
    misses=0
    files=[]
    for source in sources:
        file,lookup,counts,unmatched,_,_=reference(source,zones)
        if file.schema_arrow.field("PULocationID").type!=pa.int32():
            raise ValueError("Expected exact int32 pickup key; refusing cast.")
        expected.update(counts)
        misses+=unmatched
        files.append(file)
    reference_s=perf_counter()-start
    total=sum(f.metadata.num_rows for f in files)
    strict_refused=False
    with ParquetEngine() as engine:
        try:engine.register_files(sources)
        except EngineError:strict_refused=True
    assert strict_refused
    right=root/"zones.parquet"
    pq.write_table(pa.table({"PULocationID":pa.array(list(lookup),type=pa.int32()),
                            "borough":pa.array(list(lookup.values()),type=pa.string())}),right)
    catalog=root/"catalog.json"
    catalog.write_text(json.dumps({"sources":[
        {"id":"trips","name":"Raw TLC files · pickup keys only","files":[str(p) for p in sources],
         "projection":[{"name":"PULocationID","dtype":"INTEGER"}]},
        {"id":"zones","name":"Zone lookup","files":[right.name]},
    ]},indent=2),encoding="utf-8")
    recipe={"version":1,"kind":"join_aggregate","left_columns":["PULocationID"],
            "right_columns":["PULocationID","borough"],"keys":["PULocationID"],"how":"left",
            "cardinality":"many_to_one","group_by":["borough"],"sum_column":None,"max_groups":100}
    (root/"recipe.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
    with StudioServer(0,runs=RunManager(load_catalog(catalog))) as server:
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            run,timing=timed_run(f"http://127.0.0.1:{server.server_port}",recipe,"zones")
            assert run["status"]=="succeeded",run.get("error")
            result=run["result"]
            assert result["input_rows"]==[total,len(lookup)] and result["input_columns"]==[1,2]
            assert result["joined_rows"]==total and result["join_check"]["unmatched_left"]==misses
            assert result["join_check"]["allowed"] and result["join_check"]["right_duplicates"]==0
            actual={borough:n for borough,n in result["aggregate"]["rows"]}
            assert actual==dict(expected) and sum(actual.values())==total
        finally:server.shutdown();thread.join(timeout=3)
    assert hashes==[digest(path) for path in [*sources,zones]]
    print(json.dumps({"sources":[{"bytes":source.stat().st_size,"sha256":sha,
         "rows":file.metadata.num_rows,"columns":file.metadata.num_columns,
         "schema":[[f.name,str(f.type)] for f in file.schema_arrow]}
        for source,sha,file in zip(sources,hashes,files)],
        "zones_sha256":hashes[-1],"strict_refused":strict_refused,
        "reference_seconds":round(reference_s,5),"joined_rows":total,"unmatched_pickups":misses,
        "borough_counts":sorted(actual.items(),key=lambda x:str(x[0])),
        "studio":timing|{"worker_ms":run["elapsed_ms"],"registration_ms":result["registration_ms"],
                         "recipe_ms":result["recipe_ms"],"capture_ms":result["capture_ms"]},
        "versions":{"python":platform.python_version(),"duckdb":duckdb.__version__,"pyarrow":pa.__version__},
        "threads":2,"buffer_mb":512,"spill_mb":1024,"reference_verified":True},allow_nan=False))


if __name__=="__main__":
    main()
