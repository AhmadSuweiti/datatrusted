"""Logical two-sided wide join benchmark, streamed by exact disjoint key ranges.

No external data, no physical wide input or result materialization. Every
generated key on both sides participates in the actual hash join. Only four
key/measure fields are projected. This tests a favorable pre-partitioned
workload, not arbitrary unpartitioned or full-width joins.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import duckdb

WIDTH = 1000
MAX_ROWS = 900_000_000
MAX_BATCH = 5_000_000


def fields(side):
    if side == "l":
        return ", ".join(["i::BIGINT AS id", "((i+7)%1000)::INTEGER AS amount"]
                         + [f"((i*{j+1}+{j})%10007)::INTEGER AS l{j:03d}"
                            for j in range(2,WIDTH)])
    return ", ".join(["i::BIGINT AS id", "(i%100)::INTEGER AS region",
                      "((3*i+11)%1000)::INTEGER AS score"]
                     + [f"((i*{j+17}+{j})%10009)::INTEGER AS r{j:03d}"
                        for j in range(3,WIDTH)])


def sql():
    # Right range is reversed so physical scan ordering differs; both sides
    # cover the identical key interval. Generated dummy columns are not read.
    return f"""
        WITH l AS (SELECT {fields('l')} FROM range(?,?) t(i)),
        r AS (SELECT {fields('r')} FROM
            (SELECT (?+?-1-j)::BIGINT i FROM range(?,?) t(j)))
        SELECT r.region, count(*), sum(l.amount), sum(r.score),
               sum(l.amount::HUGEINT*r.score)
        FROM l INNER JOIN r USING(id) GROUP BY r.region
    """


def bounds(start,end):
    return [start,end,start,end,start,end]


def expected(start,end):
    # Independent integer formula: both measures repeat every 1000 rows.
    out = {}
    for r in range(1000):
        count = (end-1-r)//1000 - (start-1-r)//1000
        if count:
            group = r%100
            a,b=(r+7)%1000,(3*r+11)%1000
            v=out.setdefault(group,[0,0,0,0])
            v[0]+=count; v[1]+=count*a; v[2]+=count*b; v[3]+=count*a*b
    return out


def add(totals, groups):
    for key,values in groups.items():
        v=totals.setdefault(key,[0,0,0,0])
        for i,value in enumerate(values):
            v[i]+=value


def log(**record):
    print(json.dumps(record,sort_keys=True),flush=True)


def run(rows,batch,spill_parent):
    if (type(rows) is not int or type(batch) is not int
            or not 1<=rows<=MAX_ROWS or not 1<=batch<=MAX_BATCH):
        raise ValueError("rows out of range or batch exceeds 5M")
    if shutil.disk_usage(spill_parent).free < 3*1024**3:
        raise ValueError("require at least 3 GiB free disk for bounded spill")
    with tempfile.TemporaryDirectory(prefix="dt-wide-join-",dir=spill_parent) as spill:
        with duckdb.connect(config={
            "threads":2,"memory_limit":"512MB","max_temp_directory_size":"1GB",
            "temp_directory":spill,"preserve_insertion_order":False,
            "autoinstall_known_extensions":False,"autoload_known_extensions":False
        }) as con:
            columns = []
            for side in ("l","r"):
                description=con.execute(f"DESCRIBE SELECT {fields(side)} FROM range(?) t(i)",[rows]).fetchall()
                columns.append(len(description))
            assert columns == [WIDTH,WIDTH]
            query=sql()
            plan=con.execute("EXPLAIN "+query,bounds(0,min(batch,rows))).fetchall()[0][1]
            assert "Hash Join" in plan and plan.count("RANGE")>=2,plan
            log(kind="plan",rows_per_side=rows,columns_per_side=WIDTH,plan=plan)
            start=perf_counter(); totals={}; joined=0; partitions=0; runtimes=[]
            for low in range(0,rows,batch):
                high=min(low+batch,rows)
                st=perf_counter()
                groups={k:[n,a,b,c] for k,n,a,b,c in con.execute(query,bounds(low,high)).fetchall()}
                runtimes.append(perf_counter()-st)
                assert groups == expected(low,high),f"group mismatch in [{low},{high})"
                n=sum(v[0] for v in groups.values())
                assert n==high-low
                joined+=n;partitions+=1;add(totals,groups)
                if partitions==1 or partitions%10==0 or high==rows:
                    log(kind="progress",partitions=partitions,joined=joined,elapsed_s=round(perf_counter()-start,3))
            wall=perf_counter()-start
            assert totals==expected(0,rows) and joined==rows
            log(kind="complete",rows_per_side=rows,columns_per_side=WIDTH,
                joined_rows=joined,groups=len(totals),partitions=partitions,
                partition_rows_max=batch,threads=2,memory_limit_mb=512,spill_limit_mb=1024,
                seconds=round(wall,4),query_seconds=round(sum(runtimes),4),
                max_partition_seconds=round(max(runtimes),4),
                sum_left=sum(v[1] for v in totals.values()),
                sum_right=sum(v[2] for v in totals.values()),
                sum_product=sum(v[3] for v in totals.values()),
                peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
                python=platform.python_version(),duckdb=duckdb.__version__,
                logical=True,physical_full_width=False,verified=True,
                group_digest=hashlib.sha256(json.dumps(sorted(totals.items())).encode()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,default=10_000_000)
    p.add_argument("--batch",type=int,default=MAX_BATCH)
    p.add_argument("--spill-parent",type=Path,default=Path("."))
    a=p.parse_args()
    run(a.rows,a.batch,a.spill_parent)


if __name__=="__main__":
    main()
