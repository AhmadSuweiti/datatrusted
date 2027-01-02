"""Reproduce a public NYC TLC pickup-zone count through the actual Studio HTTP API.

Use locally downloaded official inputs; nothing is fetched by the application.
Only a selected integer key and the public borough lookup are written to the
new work directory. Requires optional DuckDB and PyArrow for the independent
reference; not a core dependency.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import platform
import resource
from threading import Thread
from time import perf_counter, sleep
from urllib.request import ProxyHandler, Request, build_opener

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from duckdb_engine import EngineError, ParquetEngine
from parquet_runs import RunManager, load_catalog
from server import StudioServer


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def reference(trips, zones):
    """Independent Arrow column batches and Python CSV/dict/Counter oracle."""
    file=pq.ParquetFile(trips)
    field=file.schema_arrow.field("PULocationID")
    if not pa.types.is_integer(field.type):
        raise ValueError("Pickup key must already have an exact integer type.")
    lookup={}
    with zones.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            # CSV has literal 'N/A' and 'Unknown' values; never interpret
            # them as null or collapse them with a failed join.
            key=int(row["LocationID"])
            if not -(2**31)<=key<2**31 or key in lookup:
                raise ValueError("Zone lookup must have unique int32 keys.")
            borough=row["Borough"]
            if not borough.strip():
                raise ValueError("Zone lookup has an empty borough label.")
            lookup[key]=borough
    counts=Counter()
    pickup_counts=Counter()
    null_keys=0
    misses=0
    for batch in file.iter_batches(batch_size=65536,columns=["PULocationID"]):
        for key in batch.column(0).to_pylist():
            if key is None:
                null_keys+=1
                continue
            if not -(2**31)<=key<2**31:
                raise ValueError("Pickup key does not fit int32.")
            pickup_counts[key]+=1
            if key not in lookup:
                misses+=1
            counts[lookup.get(key)]+=1
    if null_keys:
        raise ValueError(f"{null_keys} null keys would be blocked by the checked join.")
    if sum(counts.values())!=file.metadata.num_rows:
        raise AssertionError("Arrow count disagrees with Parquet metadata.")
    matched=set(pickup_counts)&set(lookup)
    if not matched:
        raise ValueError("No matching zone keys; cannot validate duplicate control.")
    return file,lookup,counts,misses,len(set(lookup)-matched),min(matched)


def timed_run(base,recipe,right):
    opener=build_opener(ProxyHandler({}))
    def http(path,body=None):
        data=None if body is None else json.dumps(body).encode()
        request=Request(base+path,data=data,headers={"Content-Type":"application/json","X-Datatrusted-Studio":"1"})
        with opener.open(request,timeout=10) as response:
            return response.status,json.load(response)
    start=perf_counter()
    status,run=http("/api/parquet/runs",{"left":"trips","right":right,"recipe":recipe})
    submit=perf_counter()-start
    assert status==202
    for polls in range(1,1201):
        _,result=http("/api/parquet/runs/"+run["id"])
        if result["status"] in ("succeeded","blocked","failed"):
            return result,{"submit_seconds":round(submit,5),"http_wall_seconds":round(perf_counter()-start,5),"polls":polls}
        sleep(.025)
    raise RuntimeError("Timed out waiting for Studio run.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trips",type=Path,required=True)
    p.add_argument("--zones",type=Path,required=True)
    p.add_argument("--data-dir",type=Path,required=True)
    a=p.parse_args()
    trips=a.trips.resolve(strict=True)
    zones=a.zones.resolve(strict=True)
    root=a.data_dir.absolute()
    if root.exists() or root.is_symlink() or any(c in str(root) for c in "*?[]"):
        p.error("data-dir must be fresh and literal.")
    root.mkdir(mode=0o700)
    source_sha={"trips":digest(trips),"zones":digest(zones)}
    started=perf_counter()
    file,lookup,expected,misses,unused_zone_rows,duplicate_key=reference(trips,zones)
    reference_s=perf_counter()-started
    # The raw-file block is deliberate in the current type allowlist.
    raw_block=None
    with ParquetEngine() as engine:
        try:
            engine.register(trips)
        except EngineError as exc:
            raw_block=str(exc)

    prep_start=perf_counter()
    prepared=root/"pickup_keys.parquet"
    right=root/"zones.parquet"
    duplicate=root/"duplicate_zones.parquet"
    with duckdb.connect(config={"threads":2,"memory_limit":"512MB",
                                "autoload_known_extensions":False,"autoinstall_known_extensions":False}) as c:
        # Arrow above checked integer source type and every key's range.
        c.execute('COPY (SELECT CAST("PULocationID" AS INTEGER) AS zone_id FROM read_parquet(?,hive_partitioning=false)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)',
                  [str(trips),str(prepared)])
    def write_lookup(path,items):
        items=list(items)
        table=pa.table({"zone_id":pa.array([k for k,_ in items],type=pa.int32()),
                        "borough":pa.array([v for _,v in items],type=pa.string())})
        pq.write_table(table,path,compression="zstd")
    write_lookup(right,lookup.items())
    write_lookup(duplicate,[*lookup.items(),(duplicate_key,lookup[duplicate_key])])
    catalog=root/"catalog.json"
    catalog.write_text(json.dumps({"sources":[
        {"id":"trips","name":"TLC pickup keys","files":[prepared.name]},
        {"id":"zones","name":"Official zone lookup","files":[right.name]},
        {"id":"duplicate","name":"Duplicate zone control","files":[duplicate.name]},
    ]},indent=2),encoding="utf-8")
    prep_s=perf_counter()-prep_start
    if source_sha!={"trips":digest(trips),"zones":digest(zones)}:
        raise ValueError("Upstream input changed during preparation.")

    recipe={"version":1,"kind":"join_aggregate","left_columns":["zone_id"],
            "right_columns":["zone_id","borough"],"keys":["zone_id"],"how":"left",
            "cardinality":"many_to_one","group_by":["borough"],"sum_column":None,"max_groups":100}
    (root/"recipe.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
    with StudioServer(0,runs=RunManager(load_catalog(catalog))) as server:
        thread=Thread(target=server.serve_forever,daemon=True)
        thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            good,timing=timed_run(base,recipe,"zones")
            assert good["status"]=="succeeded",good.get("error")
            result=good["result"]
            check=result["join_check"]
            assert result["input_rows"]==[file.metadata.num_rows,len(lookup)]
            assert result["joined_rows"]==file.metadata.num_rows
            assert check["unmatched_left"]==misses and check["unmatched_right"]==unused_zone_rows
            assert check["right_duplicates"]==0 and check["allowed"]
            actual={borough:n for borough,n in result["aggregate"]["rows"]}
            assert len(actual)==len(result["aggregate"]["rows"])
            assert actual==dict(expected) and sum(actual.values())==file.metadata.num_rows
            blocked,blocked_timing=timed_run(base,recipe,"duplicate")
            assert blocked["status"]=="blocked" and blocked["result"] is None and "Right keys" in blocked["error"]
            # Prior verified result stays accessible and unchanged.
            with build_opener(ProxyHandler({})).open(base+"/api/parquet/runs/"+good["id"]) as response:
                assert json.load(response)==good
        finally:
            server.shutdown()
            thread.join(timeout=3)
    print(json.dumps({
        "sources":{"trips":{"bytes":trips.stat().st_size,"sha256":source_sha["trips"],"rows":file.metadata.num_rows,
                            "columns":file.metadata.num_columns,"pickup_key_type":str(file.schema_arrow.field("PULocationID").type),
                            "schema":[[f.name,str(f.type)] for f in file.schema_arrow]},
                   "zones":{"bytes":zones.stat().st_size,"sha256":source_sha["zones"],"rows":len(lookup)}},
        "raw_registration_refusal":raw_block,"reference_seconds":round(reference_s,5),
        "prep_seconds":round(prep_s,5),"prepared_bytes":{"trips":prepared.stat().st_size,"zones":right.stat().st_size},
        "join":{"rows":result["joined_rows"],"unmatched_pickups":misses,"unused_zone_rows":unused_zone_rows,
                "right_duplicates":check["right_duplicates"]},
        "borough_counts":sorted(actual.items(),key=lambda pair:str(pair[0])),
        "studio":timing|{"worker_ms":good["elapsed_ms"],"registration_ms":result["registration_ms"],
                         "recipe_ms":result["recipe_ms"],"capture_ms":result["capture_ms"]},
        "duplicate_control":blocked_timing|{"status":blocked["status"],"error":blocked["error"],"previous_result_preserved":True},
        "versions":{"python":platform.python_version(),"duckdb":duckdb.__version__,"pyarrow":pa.__version__},
        "threads":2,"buffer_mb":512,"spill_mb":1024,"peak_process_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
        "reference_verified":True},allow_nan=False))


if __name__=="__main__":
    main()
