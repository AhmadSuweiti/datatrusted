"""Offline tests against the pinned real DuckDB implementation."""
from pathlib import Path
import os
import sys

import duckdb
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from duckdb_engine import EngineError, ParquetEngine


def parquet(tmp_path, name, sql, params=()):
    path = tmp_path / (name + ".parquet")
    with duckdb.connect() as writer:
        writer.execute(f"COPY ({sql}) TO ? (FORMAT PARQUET)", [*params, str(path)])
    return path


def test_exact_wide_integer_join_filter_aggregation_and_lineage(tmp_path):
    facts=parquet(tmp_path,"facts","SELECT * FROM (VALUES (9007199254740992::BIGINT,10::BIGINT), (9007199254740993::BIGINT,20::BIGINT)) t(invoice,amount)")
    dim=parquet(tmp_path,"dim","SELECT 9007199254740992::BIGINT invoice,'first' region,9007199254740993::BIGINT reference")
    with ParquetEngine() as e:
        f,r=e.register(facts),e.register(dim)
        plan=e.inspect_join(f.id,r.id,["invoice"],"left","many_to_one")
        assert plan["allowed"] and plan["rows"]==2 and plan["unmatched_left"]==1
        j=e.join(f.id,r.id,["invoice"],"left","many_to_one")
        assert j.parents==(f.id,r.id)
        assert set(e.preview(j.id,["invoice","region","reference"])["rows"])=={
            (9007199254740992,"first",9007199254740993),(9007199254740993,None,None)}
        filtered=e.filter(j.id,"invoice","eq","9007199254740993")
        assert e.preview(filtered.id,["invoice","amount"])["rows"]==[(9007199254740993,20)]
        assert e.aggregate(filtered.id,sum_column="amount")["rows"]==[(1,20)]
        assert set(e.aggregate(j.id,group_by=["region"],sum_column="amount")["rows"])=={("first",1,10),(None,1,20)}
        assert e.aggregate(j.id,sum_column="amount")["rows"]==[(2,30)]
        for invalid in (9007199254740992.0,"9007199254740990.9","1e3","0x10",True,str(2**63)):
            with pytest.raises(EngineError):
                e.filter(f.id,"invoice","eq",invalid)


def test_mixed_numeric_keys_refused_before_count(tmp_path,monkeypatch):
    a=parquet(tmp_path,"a","SELECT 9007199254740993::BIGINT id")
    b=parquet(tmp_path,"b","SELECT 9007199254740992::DOUBLE id")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        def unexpected(*args,**kwargs):
            raise AssertionError("Incompatible keys must not be scanned")
        monkeypatch.setattr(e,"_run",unexpected)
        for fn in (e.inspect_join,e.join):
            with pytest.raises(EngineError,match="identical exact"):
                fn(l.id,r.id,["id"],"left","many_to_one")


def test_text_leading_zeros_and_literal_na(tmp_path):
    a=parquet(tmp_path,"codes","SELECT * FROM (VALUES ('001','NA'),('1',NULL),('2','x')) t(code,label)")
    b=parquet(tmp_path,"dim","SELECT '1' code, 'matched' tag")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        j=e.join(l.id,r.id,["code"],"left","many_to_one")
        assert set(e.preview(j.id,["code","tag"])["rows"])=={("001",None),("1","matched"),("2",None)}
        f=e.filter(l.id,"label","eq","NA")
        assert e.preview(f.id,["code"])["rows"]==[("001",)]
        n=e.filter(l.id,"label","is_null")
        assert e.preview(n.id,["code"])["rows"]==[("1",)]
        assert e.filter(l.id,"label","eq","missing").rows==0


def test_composite_relationship_parity_and_duplicates(tmp_path):
    a=parquet(tmp_path,"a","SELECT * FROM (VALUES (1,1,10),(1,2,20),(2,1,30)) t(invoice,line,amount)")
    b=parquet(tmp_path,"b","SELECT * FROM (VALUES (1,1,'x'),(1,1,'y'),(1,2,'z')) t(invoice,line,region)")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        rejected=e.inspect_join(l.id,r.id,["invoice"],"left","one_to_many")
        assert not rejected["allowed"] and rejected["many_to_many_keys"]==1
        p=e.inspect_join(l.id,r.id,["invoice","line"],"left","one_to_many")
        assert p["allowed"] and p["rows"]==4 and p["unmatched_left"]==1
        j=e.join(l.id,r.id,["invoice","line"],"left","one_to_many")
        actual=e.preview(j.id,["invoice","line","amount","region"])["rows"]
        expected=pd.DataFrame([(1,1,10),(1,2,20),(2,1,30)],columns=["invoice","line","amount"]).merge(
            pd.DataFrame([(1,1,"x"),(1,1,"y"),(1,2,"z")],columns=["invoice","line","region"]),
            on=["invoice","line"],how="left",validate="one_to_many")
        assert sorted(actual,key=repr)==sorted([tuple(None if pd.isna(v) else v for v in row)
                     for row in expected.itertuples(index=False,name=None)],key=repr)
        inner=e.join(l.id,r.id,["invoice","line"],"inner","one_to_many")
        assert inner.rows==3 and e.aggregate(inner.id,sum_column="amount")["rows"]==[(3,40)]


def test_null_keys_and_size_blocked(tmp_path):
    a=parquet(tmp_path,"a","SELECT * FROM (VALUES (1), (2), (3)) t(k)")
    b=parquet(tmp_path,"b","SELECT * FROM (VALUES (1),(1),(2)) t(k)")
    c=parquet(tmp_path,"null","SELECT NULL::INTEGER k")
    with ParquetEngine(max_rows=3) as e:
        l,r,n=e.register(a),e.register(b),e.register(c)
        p=e.inspect_join(l.id,r.id,["k"],"left","one_to_many")
        assert not p["allowed"] and p["rows"]==4
        with pytest.raises(EngineError,match="rows|row limit"):
            e.join(l.id,r.id,["k"],"left","one_to_many")
        p=e.inspect_join(l.id,n.id,["k"],"left","many_to_one")
        assert not p["allowed"] and p["null_right"]==1


def test_safe_input_identifiers_and_parameter_binding(tmp_path):
    a=parquet(tmp_path,"safe","SELECT 1 AS \"a\"\",quote\", 'x'' OR 1=1' AS label")
    with ParquetEngine() as e:
        d=e.register(a)
        assert e.preview(d.id,['a",quote'])["rows"]==[(1,)]
        f=e.filter(d.id,"label","eq","x' OR 1=1")
        assert f.rows==1
        assert e.filter(d.id,"label","eq","' OR 1=1 --").rows==0
        with pytest.raises(EngineError):
            e.preview(d.id,["(SELECT 1)"])
        with pytest.raises(EngineError):
            e.register(str(tmp_path/"*.parquet"))


def test_empty_and_source_mutation(tmp_path):
    a=parquet(tmp_path,"a","SELECT 1::BIGINT k WHERE false")
    b=parquet(tmp_path,"b","SELECT 1::BIGINT k")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        j=e.join(l.id,r.id,["k"],"left","many_to_one")
        assert j.rows==0 and e.aggregate(j.id,sum_column="k")["rows"]==[(0,None)]
        assert e.aggregate(j.id,group_by=["k"],sum_column="k")["rows"]==[]
        os.utime(b,ns=(b.stat().st_atime_ns,b.stat().st_mtime_ns+1_000_000))
        with pytest.raises(EngineError,match="changed"):
            e.preview(j.id,["k"])


def test_aggregate_limit_and_bounds(tmp_path):
    a=parquet(tmp_path,"a","SELECT i::BIGINT id, i::BIGINT n, repeat('x',5000) s FROM range(4) t(i)")
    with ParquetEngine() as e:
        d=e.register(a)
        with pytest.raises(EngineError,match="group"):
            e.aggregate(d.id,group_by=["id"],max_groups=3)
        with pytest.raises(EngineError,match="group"):
            e.aggregate(d.id,group_by=["s"])
        assert e.preview(d.id,["s"],limit=1)["rows"]==[("x"*200,)]
        with pytest.raises(EngineError):
            e.preview(d.id,["s"],limit=41)
        with pytest.raises(EngineError):
            e.aggregate(d.id,sum_column="s")


def test_case_collision_nested_schema_and_wide_projection(tmp_path):
    # DuckDB automatically renames a duplicate when writing. Use joined
    # independently registered case-only identifiers for the output collision.
    a=parquet(tmp_path,"left","SELECT 1 k, 10 AS Amount")
    b=parquet(tmp_path,"right","SELECT 1 k, 20 AS amount")
    c=parquet(tmp_path,"nested","SELECT [1,2] a")
    wide=parquet(tmp_path,"wide","SELECT "+", ".join(f"{i}::INTEGER c{i}" for i in range(1000)))
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        with pytest.raises(EngineError,match="collision"):
            e.join(l.id,r.id,["k"],"inner","one_to_one")
        with pytest.raises(EngineError,match="flat"):
            e.register(c)
        w=e.register(wide)
        assert len(w.columns)==1000
        assert e.preview(w.id,["c1","c999"])["rows"]==[(1,999)]
        assert e.aggregate(w.id,sum_column="c999")["rows"]==[(1,999)]
        with pytest.raises(EngineError):
            e.preview(w.id,[f"c{i}" for i in range(33)])


def test_unsigned_range_and_hugeint_sum(tmp_path):
    maximum=2**64-1
    a=parquet(tmp_path,"unsigned",f"SELECT * FROM (VALUES ({maximum}::UBIGINT),({maximum-1}::UBIGINT)) t(id)")
    with ParquetEngine() as e:
        d=e.register(a)
        filtered=e.filter(d.id,"id","eq",str(maximum))
        assert e.preview(filtered.id,["id"])["rows"]==[(maximum,)]
        assert e.aggregate(d.id,sum_column="id")["rows"]==[(2,2*maximum-1)]
        for invalid in ("-1",str(maximum+1)):
            with pytest.raises(EngineError):
                e.filter(d.id,"id","eq",invalid)


def test_no_partial_result_after_blocked_join(tmp_path):
    a=parquet(tmp_path,"a","SELECT * FROM (VALUES (1),(2)) t(k)")
    b=parquet(tmp_path,"b","SELECT * FROM (VALUES (3),(3)) t(k)")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        p=e.inspect_join(l.id,r.id,["k"],"left","many_to_one")
        assert p["right_duplicates"]==1 and p["unmatched_left"]==2 and not p["allowed"]
        before=len(e._datasets)
        with pytest.raises(EngineError):
            e.join(l.id,r.id,["k"],"left","many_to_one")
        assert len(e._datasets)==before


def test_explicit_partition_roster_schema_and_change(tmp_path):
    a=parquet(tmp_path,"a","SELECT 1::BIGINT id, 11::INTEGER amount")
    b=parquet(tmp_path,"b","SELECT 2::BIGINT id, 22::INTEGER amount")
    drift=parquet(tmp_path,"drift","SELECT 3::DOUBLE id, 33::INTEGER amount")
    with ParquetEngine() as e:
        d=e.register_files([a,b])
        assert d.rows==2
        assert set(e.preview(d.id,["id","amount"])["rows"])=={(1,11),(2,22)}
        assert e.aggregate(d.id,sum_column="amount")["rows"]==[(2,33)]
        with pytest.raises(EngineError,match="Duplicate"):
            e.register_files([a,a])
        with pytest.raises(EngineError,match="schemas"):
            e.register_files([a,drift])
        os.utime(a,ns=(a.stat().st_atime_ns,a.stat().st_mtime_ns+1_000_000))
        with pytest.raises(EngineError,match="changed"):
            e.aggregate(d.id,sum_column="amount")


def test_group_alias_collisions_single_and_composite(tmp_path):
    a=parquet(tmp_path,"alias_a","SELECT * FROM (VALUES (1::BIGINT,1::INTEGER,'A',7,10,20,30,40),"
              "(2::BIGINT,1::INTEGER,'A',7,11,21,31,50)) t(id,line,region,zone,k0,k1,g0,g1)")
    b=parquet(tmp_path,"alias_b","SELECT * FROM (VALUES (1::BIGINT,1::INTEGER,'one',99),"
              "(2::BIGINT,1::INTEGER,'two',99)) t(id,line,label,k0)")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        assert e.inspect_join(l.id,r.id,["id"],"inner","one_to_one")["rows"]==2
        j=e.join(l.id,r.id,["id","line"],"inner","one_to_one")
        assert set(e.preview(j.id,["id","line","label"])["rows"])=={(1,1,"one"),(2,1,"two")}
        assert e.aggregate(l.id,group_by=["region"],sum_column="g1")["rows"]==[("A",2,90)]
        assert e.aggregate(l.id,group_by=["region","zone"],sum_column="g1")["rows"]==[("A",7,2,90)]


def test_explicit_source_projection_accepts_unused_schema_drift(tmp_path):
    a=parquet(tmp_path,"a","SELECT 1::BIGINT zone, TIMESTAMP '2024-01-01' pickup")
    b=parquet(tmp_path,"b","SELECT fee,zone FROM (VALUES (NULL::INTEGER,2::BIGINT),(0,3),(300,4)) t(fee,zone)")
    d=parquet(tmp_path,"dim","SELECT zone, 'A' region FROM range(1,5) t(zone)")
    missing=parquet(tmp_path,"missing","SELECT 5::BIGINT other")
    wrong=parquet(tmp_path,"wrong","SELECT '5' zone")
    renamed=parquet(tmp_path,"renamed",'SELECT 5::BIGINT "ZONE"')
    with ParquetEngine() as e:
        # Strict mode is unchanged. No silent union or implicit NULL.
        with pytest.raises(EngineError): e.register_files([a,b])
        approved=[("zone","BIGINT")]
        source=e.register_files([a,b],projection=approved)
        assert source.columns==tuple(approved) and source.rows==4
        assert set(e.preview(source.id,["zone"])["rows"])=={(1,),(2,),(3,),(4,)}
        ref=e.register(d)
        joined=e.join(source.id,ref.id,["zone"],"left","many_to_one")
        assert e.aggregate(joined.id,group_by=["region"],sum_column="zone")["rows"]==[("A",4,10)]
        # An absent fee is not an observed NULL or zero.
        with pytest.raises(EngineError,match="missing or has a different type"):
            e.register_files([a,b],projection=[("zone","BIGINT"),("fee","INTEGER")])
        b_only=e.register(b,projection=[("zone","BIGINT"),("fee","INTEGER")])
        assert set(e.preview(b_only.id,["zone","fee"])["rows"])=={(2,None),(3,0),(4,300)}
        for bad in (missing,wrong,renamed):
            with pytest.raises(EngineError,match="missing or has a different type"):
                e.register_files([a,bad],projection=approved)
        for invalid in ([],[("zone","BIGINT"),("ZONE","BIGINT")],[("zone","TIMESTAMP")],[("zone",None)]):
            with pytest.raises(EngineError):
                e.register_files([a,b],projection=invalid)
        with pytest.raises(EngineError,match="Duplicate"):
            e.register_files([a,a],projection=approved)
        # Every source remains guarded after admission.
        b.unlink()
        with pytest.raises(EngineError, match="unavailable"):
            e.preview(source.id,["zone"])
