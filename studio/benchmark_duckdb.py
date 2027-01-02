"""Exercise the actual guarded lazy adapter on generated narrow Parquet data.

Linux local benchmark; 2 threads, 512 MB DuckDB buffer budget, 1 GB spill.
No full joined output, UI, ML, or complete data audit.
"""
from pathlib import Path
from time import perf_counter
import argparse
import json
import platform
import resource
import shutil

import duckdb

from duckdb_engine import ParquetEngine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--rows", default=1_000_000, type=int)
    a = p.parse_args()
    if not 100_000 <= a.rows <= 100_000_000:
        p.error("rows must be 100,000..100,000,000")
    target = a.data_dir.absolute()
    if target.exists() or target.is_symlink() or any(c in str(target) for c in "*?[]"):
        p.error("data-dir must be a new literal directory")
    if shutil.disk_usage(target.parent).free < 4 * 1024**3:
        p.error("require at least 4 GiB free storage")
    target.mkdir(mode=0o700)
    (target / "writer-spill").mkdir()
    fact, dim = target / "fact.parquet", target / "dimension.parquet"
    start = perf_counter()
    with duckdb.connect(config={"threads":2, "memory_limit":"512MB",
              "temp_directory":str(target/"writer-spill"),"max_temp_directory_size":"1GB",
              "preserve_insertion_order":False}) as writer:
        writer.execute("""
            COPY (SELECT i::BIGINT row_id, (i%100000)::INTEGER customer_id,
                   (i%200)::INTEGER amount, (i%5)::TINYINT status
                   FROM range(?) t(i)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)
        """,[a.rows,str(fact)])
        writer.execute("""
            COPY (SELECT i::INTEGER customer_id, (i%100)::INTEGER region
                   FROM range(100000) t(i)) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)
        """,[str(dim)])
    generate = perf_counter()-start
    assert fact.stat().st_size+dim.stat().st_size < 2*1024**3

    # Compute independent reference from the period of the integer formulas,
    # without a 100M-row Python list or a second SQL query.
    expected = {}
    cycles, tail = divmod(a.rows,200)
    for residue in range(200):
        count = cycles + int(residue < tail)
        region = residue % 100
        prev = expected.get(region,(0,0))
        expected[region] = prev[0]+count, prev[1]+count*residue
    qualified = sum(cycles + int(r<tail) for r in range(100,200))
    qualified_sum = sum(r*(cycles + int(r<tail)) for r in range(100,200))

    with ParquetEngine(threads=2,memory_mb=512,temp_mb=1024) as engine:
        t = perf_counter()
        f,d = engine.register(fact),engine.register(dim)
        register = perf_counter()-t
        assert f.rows == a.rows and d.rows == 100000
        t=perf_counter()
        j=engine.join(f.id,d.id,["customer_id"],"inner","many_to_one")
        preflight=perf_counter()-t
        assert j.rows==a.rows
        aggregate_times=[]
        for _ in range(3):
            t=perf_counter()
            output=engine.aggregate(j.id,group_by=["region"],sum_column="amount")
            aggregate_times.append(round(perf_counter()-t,4))
            assert {region:(count,total) for region,count,total in output["rows"]}==expected
        t=perf_counter()
        filtered=engine.filter(f.id,"amount","gte",100)
        filter_count=perf_counter()-t
        assert filtered.rows==qualified
        t=perf_counter()
        assert engine.aggregate(filtered.id,sum_column="amount")["rows"]==[(qualified,qualified_sum)]
        filter_aggregate=perf_counter()-t
        t=perf_counter()
        preview=engine.preview(j.id,["row_id","region"],limit=40)
        preview_time=perf_counter()-t
        assert len(preview["rows"])==40 and all(row%100==region for row,region in preview["rows"])
    print(json.dumps({
        "python":platform.python_version(),"duckdb":duckdb.__version__,"rows":a.rows,
        "fact_columns":4,"dimension_rows":100000,"fact_bytes":fact.stat().st_size,"dimension_bytes":dim.stat().st_size,
        "threads":2,"engine_memory_mb":512,"spill_limit_mb":1024,
        "generate_seconds":round(generate,4),"register_seconds":round(register,4),
        "join_preflight_seconds":round(preflight,4),"join_aggregate_seconds":aggregate_times,
        "checked_join_plus_first_aggregate_seconds":round(preflight+aggregate_times[0],4),
        "filter_count_seconds":round(filter_count,4),"filter_aggregate_seconds":round(filter_aggregate,4),
        "preview_seconds":round(preview_time,4),"group_count":len(expected),"verified":True,
        "combined_process_peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
    }),flush=True)


if __name__=="__main__":
    main()
