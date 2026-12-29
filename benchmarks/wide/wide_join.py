"""Companion exact join + group-by for the synthetic wide_bench output."""
import argparse,json,resource
from pathlib import Path
from time import perf_counter
import duckdb
from wide_bench import cols

p=argparse.ArgumentParser()
p.add_argument("--data-dir",type=Path,required=True,help="Generated data directory from wide_bench")
p.add_argument("--physical-rows",type=int,default=1_000_000)
p.add_argument("--logical-rows",type=int,default=100_000_000)
a=p.parse_args()
d=a.data_dir.resolve(strict=True)
if not 1<=a.physical_rows<=2_000_000 or not 1<=a.logical_rows<=100_000_000:
    p.error("row counts exceed the benchmark limits")
if not (d/"spill").is_dir() or (d/"spill").is_symlink():
    p.error("require generated benchmark spill directory")
files=sorted(d.glob('fact-*.parquet'))
assert files and all(f.is_file() and not f.is_symlink() for f in files)
c=duckdb.connect()
c.execute("SET threads=2; SET memory_limit='512MB'; SET max_temp_directory_size='512MB'")
c.execute("SET temp_directory=?", [str(d/'spill')])
c.execute("CREATE TABLE dim AS SELECT i AS customer_id, i%100 AS region FROM range(100000) t(i)")
assert c.execute("SELECT count(*), count(DISTINCT customer_id) FROM dim").fetchone()==(100000,100000)
c.execute("CREATE VIEW wide_logical AS SELECT "+", ".join(cols())+f" FROM range({a.logical_rows}) t(i)")
for name,n,from_clause,args in [
    ("physical",a.physical_rows,"read_parquet(?)",[[str(f) for f in files]]),
    ("logical",a.logical_rows,"wide_logical",[]),
]:
    assert len(c.execute("DESCRIBE SELECT * FROM "+from_clause,args).fetchall())==1000
    q=f"SELECT d.region, count(*), sum(f.c002) FROM {from_clause} f JOIN dim d ON f.row_id%100000=d.customer_id GROUP BY d.region ORDER BY d.region"
    seconds=[]; expected=None
    for _ in range(3):
        t=perf_counter();r=c.execute(q,args).fetchall();seconds.append(round(perf_counter()-t,5))
        if expected is None: expected=r
        else: assert r==expected
    t=perf_counter()
    control=c.execute("SELECT (i%100000)%100, count(*), sum((hash(i+2000006)%16)::UTINYINT) FROM range(?) t(i) GROUP BY 1 ORDER BY 1",[n]).fetchall()
    control_s=round(perf_counter()-t,5)
    assert control==expected and sum(x[1] for x in expected)==n and len(expected)==100
    print(json.dumps(dict(kind=name,rows=n,columns=1000,scanned_columns=2,group_count=100,join_dimension_rows=100000,seconds=seconds,verification_seconds=control_s,total_count=sum(x[1] for x in expected),total_sum=sum(x[2] for x in expected),verified=True,rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))),flush=True)
c.close()
