"""Synthetic wide-table benchmark. Fresh output directory; no external datasets."""
import argparse, hashlib, json, os, resource, shutil
from pathlib import Path
from time import perf_counter
import duckdb

N_COLS = 1000
PHYSICAL_LIMIT = 2_000_000
CAP_BYTES = 4*1024**3
BATCH = 100_000
def cols():
    return ["i::BIGINT AS row_id"] + [f"(hash(i+{j*1000003})%16)::UTINYINT AS c{j:03d}" for j in range(1,N_COLS)]
def log(**d):
    print(json.dumps(d),flush=True)
def timed(con, q, args=()):
    start=perf_counter()
    result=con.execute(q,args).fetchone()
    return result, round(perf_counter()-start,5)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",required=True,type=Path)
    p.add_argument("--physical-rows",type=int,default=1_000_000)
    p.add_argument("--logical-rows",type=int,default=100_000_000)
    a=p.parse_args()
    if not 1<=a.logical_rows<=100_000_000: p.error("logical rows must be 1..100000000")
    if not 1<=a.physical_rows<=PHYSICAL_LIMIT: p.error("physical rows must be 1..2000000")
    d=a.data_dir.absolute()
    if d.exists() or d.is_symlink() or any(ch in str(d) for ch in "*?[]"): p.error("data-dir must be fresh")
    if shutil.disk_usage(d.parent).free<6*1024**3: p.error("require 6 GiB free disk")
    mem=int(next(line.split()[1] for line in open('/proc/meminfo') if line.startswith('MemAvailable:')))*1024
    if mem<2*1024**3: p.error("require 2 GiB available memory")
    d.mkdir(mode=0o700); (d/'spill').mkdir()
    c=duckdb.connect()
    c.execute("SET threads=2; SET memory_limit='768MB'; SET max_temp_directory_size='512MB'")
    c.execute("SET temp_directory=?", [str(d/'spill')])
    c.execute("SET preserve_insertion_order=false")
    expressions=", ".join(cols())
    # Logical view has 1000 real expressions, but only requested projections compute.
    c.execute(f"CREATE VIEW wide_logical AS SELECT {expressions} FROM range({a.logical_rows}) t(i)")
    schema=c.execute("DESCRIBE wide_logical").fetchall()
    assert len(schema)==1000
    q="SELECT count(*), sum(c002) FROM wide_logical WHERE c001>=8"
    logical=[]
    for repeat in range(3):
        r,s=timed(c,q);logical.append((r,s))
    assert all(x[0]==logical[0][0] for x in logical)
    plan='\n'.join(str(r) for r in c.execute("EXPLAIN "+q).fetchall())
    (d/'logical-plan.txt').write_text(plan)
    direct,_=timed(c,"SELECT count(*), sum((hash(i+2000006)%16)::UTINYINT) FROM range(?) t(i) WHERE (hash(i+1000003)%16)::UTINYINT >= 8",[a.logical_rows])
    assert direct==logical[0][0]
    log(kind="logical_projection",rows=a.logical_rows,columns=1000,seconds=[x[1] for x in logical],result=logical[0][0],verified=True)
    # Physical files are bounded independent chunks. All 1000 columns written.
    start=perf_counter()
    for at in range(0,a.physical_rows,BATCH):
        path=d/f"fact-{at:010}.parquet"
        size_so_far=sum(f.stat().st_size for f in d.glob("fact-*.parquet"))
        # One batch is <=100 MiB uncompressed + generous metadata allowance.
        if size_so_far+512*1024**2>=CAP_BYTES: raise RuntimeError("disk budget would be exceeded")
        c.execute(f"COPY (SELECT {expressions} FROM range(?,?) t(i)) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 8192)", [at,min(at+BATCH,a.physical_rows),str(path)])
        log(kind="physical_chunk",rows=min(at+BATCH,a.physical_rows),bytes=path.stat().st_size,elapsed_s=round(perf_counter()-start,3))
    gen=round(perf_counter()-start,3)
    files=str(d/'fact-*.parquet')
    size=sum(f.stat().st_size for f in d.glob("fact-*.parquet"))
    assert size<CAP_BYTES
    schema=c.execute("DESCRIBE SELECT * FROM read_parquet(?)",[files]).fetchall(); assert len(schema)==1000
    r,_=timed(c,"SELECT count(*), min(row_id), max(row_id), count(DISTINCT row_id) FROM read_parquet(?)",[files])
    assert r==(a.physical_rows,0,a.physical_rows-1,a.physical_rows),r
    log(kind="physical_shape",rows=r[0],columns=len(schema),bytes=size,generation_seconds=gen,verified=True)
    q="SELECT count(*), sum(c002) FROM read_parquet(?) WHERE c001>=8"
    proj=[]
    for _ in range(3): proj.append(timed(c,q,[files]))
    direct,_=timed(c,"SELECT count(*), sum((hash(i+2000006)%16)::UTINYINT) FROM range(?) t(i) WHERE (hash(i+1000003)%16)::UTINYINT>=8",[a.physical_rows])
    assert all(x[0]==direct for x in proj)
    log(kind="physical_projection",seconds=[x[1] for x in proj],result=direct,verified=True)
    sums=", ".join(["sum(row_id)"]+[f"sum(c{j:03d})" for j in range(1,1000)])
    q=f"SELECT {sums} FROM read_parquet(?)"
    result, secs=timed(c,q,[files])
    # Verify every column sum against direct logical computation, not metadata.
    expected,verify_s=timed(c,f"SELECT {sums} FROM (SELECT {expressions} FROM range(?) t(i))",[a.physical_rows])
    assert result==expected and len(result)==1000
    log(kind="physical_all_column_scan",columns=len(result),rows=a.physical_rows,seconds=secs,verification_seconds=verify_s,sha256=hashlib.sha256(json.dumps(result).encode()).hexdigest(),sum_of_all_column_sums=sum(result),verified=True,peak_process_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))
    c.close()
if __name__=="__main__": main()
