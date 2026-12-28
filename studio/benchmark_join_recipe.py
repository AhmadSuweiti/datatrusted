"""Physical two-wide-table replay of the saved projected join recipe.

Generate low-cardinality synthetic Parquet on disk, then run versioned
JoinRecipe through the real ParquetEngine. This is a bounded physical
rehearsal, not a physical 900M-wide benchmark.
"""
from pathlib import Path
from time import perf_counter
import argparse
import json
import resource
import shutil

import duckdb

from duckdb_engine import ParquetEngine
from join_recipe import JoinRecipe

COLS=1000
BATCH=100_000


def expressions(side):
    if side=="left":
        return ", ".join(["i::BIGINT id","((i+7)%1000)::INTEGER amount"]+
                         [f"(hash(i+{j*1000003})%16)::UTINYINT l{j:03d}" for j in range(2,COLS)])
    return ", ".join(["i::BIGINT id","(i%100)::INTEGER region","((3*i+11)%1000)::INTEGER score"]+
                     [f"(hash(i+{j*1000033})%16)::UTINYINT r{j:03d}" for j in range(3,COLS)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",required=True,type=Path)
    p.add_argument("--rows",type=int,default=100_000)
    a=p.parse_args()
    if not 1<=a.rows<=1_000_000:
        p.error("rows must be 1..1,000,000 per side")
    d=a.data_dir.absolute()
    if d.exists() or d.is_symlink() or any(c in str(d) for c in "*?[]"):
        p.error("data-dir must be a new literal path")
    if shutil.disk_usage(d.parent).free<5*1024**3:
        p.error("require at least 5GiB free storage")
    d.mkdir(mode=0o700)
    (d/"spill").mkdir()
    roster={"left":[],"right":[]}
    start=perf_counter()
    with duckdb.connect(config={
        "threads":2,"memory_limit":"768MB","temp_directory":str(d/"spill"),
        "max_temp_directory_size":"512MB","preserve_insertion_order":False
    }) as writer:
        for side,files in roster.items():
            fields=expressions(side)
            for lo in range(0,a.rows,BATCH):
                hi=min(lo+BATCH,a.rows)
                size=sum(f.stat().st_size for fs in roster.values() for f in fs)
                if size+512*1024**2>3*1024**3:
                    raise RuntimeError("Synthetic benchmark output exceeds storage budget")
                path=d/f"{side}-{lo:010d}.parquet"
                source="range(?,?) t(i)" if side=="left" else "(SELECT (?+?-1-j)::BIGINT i FROM range(?,?) t(j))"
                params=[lo,hi] if side=="left" else [lo,hi,lo,hi]
                writer.execute(f"COPY (SELECT {fields} FROM {source}) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 8192)",params+[str(path)])
                files.append(path)
                print(json.dumps({"kind":"generated","side":side,"rows":hi,"bytes":path.stat().st_size}),flush=True)
    generation=perf_counter()-start
    assert sum(f.stat().st_size for files in roster.values() for f in files)<3*1024**3
    definition=JoinRecipe.from_dict(json.loads((Path(__file__).resolve().parent/"recipes/wide_join.json").read_text()))
    expected={}
    cycles,tail=divmod(a.rows,1000)
    for residue in range(1000):
        count=cycles+int(residue<tail)
        if count:
            group=residue%100
            n,total=expected.get(group,(0,0))
            expected[group]=(n+count,total+count*((residue+7)%1000))
    with ParquetEngine(threads=2,memory_mb=512,temp_mb=1024) as engine:
        t=perf_counter()
        left,right=(engine.register_files(roster[side]) for side in ("left","right"))
        registration=perf_counter()-t
        assert left.rows==right.rows==a.rows and len(left.columns)==len(right.columns)==COLS
        times=[]
        for _ in range(3):
            t=perf_counter(); result=definition.run(engine,left.id,right.id); times.append(round(perf_counter()-t,4))
            assert result["joined_rows"]==a.rows
            check=result["join_check"]
            assert check["allowed"] and check["rows"]==a.rows
            assert all(check[k]==0 for k in ("unmatched_left","unmatched_right","left_duplicates",
                       "right_duplicates","null_left","null_right","many_to_many_keys"))
            assert result["projected_columns"]==[2,2]
            assert result["output_columns"]==["id","amount","region"]
            assert {g:(n,total) for g,n,total in result["result"]["rows"]}==expected
    print(json.dumps({
        "kind":"complete","physical":True,"rows_per_table":a.rows,"columns_per_table":COLS,
        "files_per_table":len(roster["left"]),"bytes_per_table":{
            side:sum(f.stat().st_size for f in files) for side,files in roster.items()},
        "generation_s":round(generation,4),"registration_s":round(registration,4),
        "recipe_checked_join_and_group_s":times,"groups":len(expected),"joined_rows":a.rows,
        "threads":2,"query_engine_buffer_mb":512,"generation_buffer_mb":768,
        "combined_process_peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
        "verified":True},sort_keys=True),flush=True)


if __name__=="__main__":
    main()
