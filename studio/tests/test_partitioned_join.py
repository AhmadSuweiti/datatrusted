import pytest
from test_duckdb_engine import parquet
from test_join_recipe import recipe
from duckdb_engine import EngineError
from partitioned_join import RangePartition, run_partitioned


def sources(tmp_path):
    l0=parquet(tmp_path,"l0","SELECT * FROM (VALUES (0::BIGINT,10::INTEGER),(1::BIGINT,20::INTEGER)) t(id,amount)")
    r0=parquet(tmp_path,"r0","SELECT * FROM (VALUES (0::BIGINT,1::INTEGER),(1::BIGINT,2::INTEGER)) t(id,region)")
    l1=parquet(tmp_path,"l1","SELECT * FROM (VALUES (2::BIGINT,30::INTEGER),(3::BIGINT,40::INTEGER)) t(id,amount)")
    r1=parquet(tmp_path,"r1","SELECT * FROM (VALUES (2::BIGINT,1::INTEGER),(3::BIGINT,2::INTEGER)) t(id,region)")
    return [RangePartition(0,2,[l0],[r0],2,2),RangePartition(2,4,[l1],[r1],2,2)]


def test_checked_partitioned_recipe_combines_exact_groups(tmp_path):
    roster=sources(tmp_path)
    result=run_partitioned(recipe(),roster,start=0,stop=4)
    assert result["input_rows"]==[4,4] and result["joined_rows"]==4
    assert result["partitions"]==2
    assert set(result["result"]["rows"])=={(1,2,40),(2,2,60)}
    assert result["join_check"]["unmatched_left"]==0 and result["join_check"]["left_duplicates"]==0


def test_partition_roster_missing_or_overlapping_fails(tmp_path):
    a,b=sources(tmp_path)
    with pytest.raises(EngineError,match="expected end"):
        run_partitioned(recipe(),[a],start=0,stop=4)
    with pytest.raises(EngineError,match="without overlap or gaps"):
        run_partitioned(recipe(),[a,a,b],start=0,stop=4)
    with pytest.raises(EngineError,match="without overlap or gaps"):
        run_partitioned(recipe(),[b],start=0,stop=4)


def test_out_of_range_keys_and_wrong_counts_refused(tmp_path):
    a,b=sources(tmp_path)
    bad=parquet(tmp_path,"bad","SELECT 1::BIGINT id,30::INTEGER amount")
    with pytest.raises(EngineError,match="out-of-range"):
        run_partitioned(recipe(),[a,RangePartition(2,4,[bad],b.right_files,1,2)],start=0,stop=4)
    with pytest.raises(EngineError,match="row count"):
        run_partitioned(recipe(),[a,RangePartition(2,4,b.left_files,b.right_files,1,2)],start=0,stop=4)


def test_partition_drift_and_repeated_file_refused(tmp_path):
    a,b=sources(tmp_path)
    drift=parquet(tmp_path,"drift","SELECT 2::BIGINT id,30::BIGINT amount")
    with pytest.raises(EngineError,match="schema changed"):
        run_partitioned(recipe(),[a,RangePartition(2,4,[drift],b.right_files,1,2)],start=0,stop=4)
    with pytest.raises(EngineError,match="repeated source file"):
        run_partitioned(recipe(),[a,RangePartition(2,4,a.left_files,b.right_files,2,2)],start=0,stop=4)


def test_global_group_limit_not_just_each_partition(tmp_path):
    from join_recipe import JoinRecipe
    l0=parquet(tmp_path,"l0","SELECT 0::BIGINT id,10::INTEGER amount")
    r0=parquet(tmp_path,"r0","SELECT 0::BIGINT id,1::INTEGER region")
    l1=parquet(tmp_path,"l1","SELECT 1::BIGINT id,20::INTEGER amount")
    r1=parquet(tmp_path,"r1","SELECT 1::BIGINT id,2::INTEGER region")
    small=JoinRecipe.from_dict(recipe().to_dict()|{"max_groups":1})
    with pytest.raises(EngineError,match="Combined aggregate"):
        run_partitioned(small,[RangePartition(0,1,[l0],[r0],1,1),RangePartition(1,2,[l1],[r1],1,1)],start=0,stop=2)


def test_later_source_change_after_roster_capture_fails(tmp_path,monkeypatch):
    import os
    from duckdb_engine import ParquetEngine
    a,b=sources(tmp_path)
    later=b.left_files[0]
    original=ParquetEngine.register_files
    changed=False
    def register(self,paths):
        nonlocal changed
        result=original(self,paths)
        if not changed:
            os.utime(later,ns=(later.stat().st_atime_ns,later.stat().st_mtime_ns+1_000_000))
            changed=True
        return result
    monkeypatch.setattr(ParquetEngine,"register_files",register)
    with pytest.raises(EngineError,match="changed after roster capture"):
        run_partitioned(recipe(),[a,b],start=0,stop=4)


def test_partitioned_alias_collision_preflight(tmp_path):
    a=parquet(tmp_path,"a","SELECT * FROM (VALUES (1::BIGINT,10::INTEGER,999)) t(id,amount,k0)")
    b=parquet(tmp_path,"b","SELECT * FROM (VALUES (1::BIGINT,1::INTEGER,999)) t(id,region,g0)")
    from join_recipe import JoinRecipe
    spec=recipe().to_dict()
    spec["left_columns"]+=["k0"]
    spec["right_columns"]+=["g0"]
    out=run_partitioned(JoinRecipe.from_dict(spec),[RangePartition(0,2,[a],[b],1,1)],start=0,stop=2)
    assert out["result"]["rows"]==[(1,1,10)]
