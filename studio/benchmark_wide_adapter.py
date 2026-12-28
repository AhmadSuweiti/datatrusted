"""Run the actual lazy adapter on the physical wide synthetic benchmark."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import duckdb

from duckdb_engine import ParquetEngine


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True,type=Path,help="Fresh synthetic wide_bench output")
    p.add_argument("--dimension-dir",required=True,type=Path,help="New directory for synthetic dimension")
    p.add_argument("--rows",type=int,default=1_000_000)
    a=p.parse_args()
    if not 1<=a.rows<=2_000_000:
        p.error("rows must be 1..2,000,000")
    d=a.data_dir.resolve(strict=True)
    files=sorted(d.glob("fact-*.parquet"))
    if not files or any(not f.is_file() or f.is_symlink() for f in files):
        p.error("require generated synthetic Parquet files")
    target=a.dimension_dir.absolute()
    if target.exists() or target.is_symlink():
        p.error("dimension-dir must be new")
    target.mkdir(mode=0o700)
    dim=target/"dim.parquet"
    with duckdb.connect(config={"threads":2,"memory_limit":"512MB","max_temp_directory_size":"0MB"}) as c:
        c.execute("COPY (SELECT i::BIGINT row_id,(i%100)::INTEGER region FROM range(?) t(i)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[a.rows,str(dim)])
        # Direct independently structured reference query (same pinned hash).
        expected=c.execute("SELECT (i%100)::INTEGER region,count(*),sum((hash(i+2000006)%16)::UTINYINT) FROM range(?) t(i) GROUP BY 1",[a.rows]).fetchall()
    with ParquetEngine(threads=2,memory_mb=512,temp_mb=1024) as e:
        start=perf_counter()
        f,r=e.register_files(files),e.register(dim)
        register=perf_counter()-start
        assert f.rows==a.rows and len(f.columns)==1000 and r.rows==a.rows
        start=perf_counter()
        j=e.join(f.id,r.id,["row_id"],"inner","one_to_one")
        check=perf_counter()-start
        assert j.rows==a.rows and len(j.columns)==1001
        times=[]
        for _ in range(3):
            start=perf_counter()
            got=e.aggregate(j.id,group_by=["region"],sum_column="c002")
            times.append(round(perf_counter()-start,4))
            assert sorted(got["rows"])==sorted(expected)
    print(json.dumps({
        "rows":a.rows,"fact_columns":1000,"dimension_rows":a.rows,"dimension_columns":2,
        "physical_fact_bytes":sum(f.stat().st_size for f in files),"files":len(files),
        "threads":2,"engine_memory_mb":512,"register_seconds":round(register,4),
        "join_preflight_seconds":round(check,4),"join_aggregate_seconds":times,
        "checked_join_plus_first_aggregate_seconds":round(check+times[0],4),
        "groups":len(expected),"verified":True,
        "combined_process_peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
    }),flush=True)


if __name__=="__main__":
    main()
