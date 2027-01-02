"""Bounded exact-key-range execution of a JoinRecipe on explicit Parquet pairs.

Caller-owned immutable local partitions, no automatic repartitioning or
persistent output. Contiguous range roster and declared row counts are
validated; cross-partition matches are impossible for non-null exact integer
keys verified inside disjoint ranges. This is not source completeness proof.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from duckdb_engine import EngineError, INTEGER_BOUNDS, MAX_SOURCE_FILES, ParquetEngine, _Source, _fingerprint, _ident, _int
from join_recipe import JoinRecipe


@dataclass(frozen=True)
class RangePartition:
    start: int
    stop: int
    left_files: tuple[str | Path,...]
    right_files: tuple[str | Path,...]
    left_rows: int
    right_rows: int

    def __post_init__(self):
        if type(self.start) is not int or type(self.stop) is not int or self.start >= self.stop:
            raise EngineError("Partition must have an increasing integer key interval.")
        for attr in ("left_files","right_files"):
            files=getattr(self,attr)
            if (not isinstance(files,(tuple,list)) or not 1<=len(files)<=MAX_SOURCE_FILES
                    or any(not isinstance(f,(str,Path)) for f in files)):
                raise EngineError("Partition requires explicit local files on both sides.")
            object.__setattr__(self,attr,tuple(files))
        for name in ("left_rows","right_rows"):
            _int(getattr(self,name),name,0,1_000_000_000)


def _check_range(engine,d,key,start,stop,expected_rows):
    kind=dict(d.columns).get(key)
    if kind not in INTEGER_BOUNDS:
        raise EngineError("Range partition key must be an exact integer column.")
    q=_ident(key)
    n,notnull,lo,hi=engine._run(f"SELECT count(*),count({q}),min({q}),max({q}) FROM ({d._query}) q",
                                 d._parameters,d._sources)[0]
    if n!=expected_rows or d.rows!=n:
        raise EngineError("Partition row count differs from the explicit roster.")
    if n!=notnull or (n and not (start<=lo<=hi<stop)):
        raise EngineError("Partition contains a null or out-of-range key.")


def run_partitioned(recipe,partitions,*,start,stop,threads=2,memory_mb=512,temp_mb=1024,
                    max_total_rows=1_000_000_000):
    """Execute one checked recipe per validated key interval, reduce exact groups.

    Single integer join key required. Caller declares a contiguous interval
    roster and expected counts; each side's schema remains identical across
    partitions. Files may not repeat. Partial results are not returned.
    Handles are scoped to one private engine and discarded each partition.
    Ordinary modifications are checked again before the final result.
    """
    if not isinstance(recipe,JoinRecipe) or len(recipe.keys)!=1:
        raise EngineError("Partitioned join requires a recipe with one exact integer key.")
    if type(start) is not int or type(stop) is not int or start>=stop:
        raise EngineError("Declare an increasing expected key interval.")
    max_total_rows=_int(max_total_rows,"max_total_rows",1,1_000_000_000)
    if (not isinstance(partitions,(list,tuple)) or not 1<=len(partitions)<=1000
            or any(not isinstance(p,RangePartition) for p in partitions)):
        raise EngineError("Supply a bounded explicit partition roster.")
    cursor=start
    for p in partitions:
        if p.start!=cursor:
            raise EngineError("Partition intervals must exactly cover the declared interval without overlap or gaps.")
        cursor=p.stop
    if cursor!=stop:
        raise EngineError("Partition intervals do not cover the expected end.")
    expected_left=sum(p.left_rows for p in partitions)
    expected_right=sum(p.right_rows for p in partitions)
    if max(expected_left,expected_right)>max_total_rows:
        raise EngineError("Partition roster exceeds configured total row limit.")
    if sum(len(p.left_files)+len(p.right_files) for p in partitions)>4096:
        raise EngineError("Partition roster exceeds file count limit.")

    # Snapshot the whole authorized roster before doing any work. A later
    # partition changed before opening it cannot silently become a new input.
    sources=[]; seen=set(); snapshots=[]
    for part in partitions:
        expected_sources=[]
        for filename in (*part.left_files,*part.right_files):
            try:
                path=Path(filename).resolve(strict=True)
            except (OSError,TypeError,ValueError):
                raise EngineError("Partition roster file is unavailable.") from None
            if not path.is_file() or path.suffix.lower()!=".parquet" or any(c in str(path) for c in "*?[]"):
                raise EngineError("Partition roster requires literal local Parquet filenames.")
            source=_Source(path,_fingerprint(path))
            identity=source.fingerprint[:2]
            if identity in seen:
                raise EngineError("Partition roster contains a repeated source file.")
            seen.add(identity); sources.append(source); expected_sources.append(source)
        snapshots.append(tuple(expected_sources))
    totals={}; checks={}; joined=0; schema=None
    with ParquetEngine(threads=threads,memory_mb=memory_mb,temp_mb=temp_mb,max_rows=max_total_rows) as engine:
        for p,expected_sources in zip(partitions,snapshots):
            left=engine.register_files(p.left_files); right=engine.register_files(p.right_files)
            pair_schema=(left.columns,right.columns)
            if schema is None: schema=pair_schema
            elif schema!=pair_schema:
                raise EngineError("Source schema changed across partition pairs.")
            if (*left._sources,*right._sources)!=expected_sources:
                raise EngineError("Partition source changed after roster capture.")
            _check_range(engine,left,recipe.keys[0],p.start,p.stop,p.left_rows)
            _check_range(engine,right,recipe.keys[0],p.start,p.stop,p.right_rows)
            result=recipe.run(engine,left.id,right.id)
            joined+=result["joined_rows"]
            if joined>max_total_rows:
                raise EngineError("Partitioned output exceeds configured total row limit.")
            for k in ("unmatched_left","unmatched_right","left_duplicates","right_duplicates",
                      "null_left","null_right","many_to_many_keys"):
                checks[k]=checks.get(k,0)+result["join_check"][k]
            nfields=len(recipe.group_by)
            for row in result["result"]["rows"]:
                key=row[:nfields]; count=row[nfields]
                total=row[nfields+1] if recipe.sum_column is not None else None
                entry=totals.setdefault(key,[0,None])
                entry[0]+=count
                if total is not None:
                    entry[1]=(0 if entry[1] is None else entry[1])+total
            if len(totals)>recipe.max_groups:
                raise EngineError("Combined aggregate exceeds the recipe group limit.")
            output_columns=result["output_columns"]
            output_schema=result["output_schema"]
            # Engine is private to this run; neither source nor intermediate
            # handles need to survive after this bounded partition result.
            engine._datasets.clear()
        engine._check(sources)
    if sum(entry[0] for entry in totals.values())!=joined:
        raise EngineError("Combined aggregate count differs from checked join count.")
    rows=[key+(entry[0],)+((entry[1],) if recipe.sum_column is not None else ())
          for key,entry in totals.items()]
    return {"partitions":len(partitions),"input_rows":[expected_left,expected_right],
            "joined_rows":joined,"join_check":{"allowed":True,"rows":joined,
            "output_columns":len(output_columns),**checks},"output_columns":output_columns,
            "output_schema":output_schema,
            "result":{"group_by":recipe.group_by,"sum_column":recipe.sum_column,
                      "rows":rows,"exact":True}}
