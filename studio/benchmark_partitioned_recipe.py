"""Run the actual bounded partitioned recipe on generated two-wide Parquet files."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

from join_recipe import JoinRecipe
from partitioned_join import RangePartition, run_partitioned

BATCH=100_000


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True,help="Generated benchmark_join_recipe directory")
    p.add_argument("--rows",type=int,default=1_000_000)
    a=p.parse_args()
    if not 1<=a.rows<=1_000_000:
        p.error("rows must be 1..1,000,000")
    d=a.data_dir.resolve(strict=True)
    recipe=JoinRecipe.from_dict(json.loads((Path(__file__).resolve().parent/"recipes/wide_join.json").read_text()))
    roster=[]
    for low in range(0,a.rows,BATCH):
        high=min(low+BATCH,a.rows)
        roster.append(RangePartition(low,high,
                      [d/f"left-{low:010d}.parquet"],[d/f"right-{low:010d}.parquet"],high-low,high-low))
    expected={}
    cycles,tail=divmod(a.rows,1000)
    for r in range(1000):
        count=cycles+int(r<tail)
        if count:
            n,s=expected.get(r%100,(0,0))
            expected[r%100]=(n+count,s+count*((r+7)%1000))
    t=perf_counter()
    result=run_partitioned(recipe,roster,start=0,stop=a.rows,threads=2,memory_mb=512,temp_mb=1024)
    elapsed=perf_counter()-t
    assert result["input_rows"]==[a.rows,a.rows] and result["joined_rows"]==a.rows
    assert all(result["join_check"][k]==0 for k in ("unmatched_left","unmatched_right","left_duplicates",
               "right_duplicates","null_left","null_right","many_to_many_keys"))
    assert {g:(n,s) for g,n,s in result["result"]["rows"]}==expected
    print(json.dumps({"kind":"complete","physical":True,"rows_per_side":a.rows,"columns_per_side":1000,
          "partitions":len(roster),"input_bytes":sum(f.stat().st_size for part in roster for f in (*part.left_files,*part.right_files)),
          "joined_rows":result["joined_rows"],"groups":len(expected),"seconds_including_registration_range_preflight_join_reduce":round(elapsed,4),
          "threads":2,"memory_limit_mb":512,"spill_limit_mb":1024,
          "peak_rss_mib":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),"verified":True},sort_keys=True))


if __name__=="__main__":
    main()
