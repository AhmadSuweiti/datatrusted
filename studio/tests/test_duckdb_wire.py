import json
import shutil
import subprocess

import pytest
from test_duckdb_engine import parquet
from duckdb_engine import ParquetEngine
from duckdb_wire import aggregate_wire, preview_wire


def test_exact_wide_ids_sums_and_nonfinite_preview(tmp_path):
    source=parquet(tmp_path,"boundary","SELECT * FROM (VALUES "
                   "(9007199254740992::BIGINT,9223372036854775807::BIGINT,1::DOUBLE),"
                   "(9007199254740992::BIGINT,2::BIGINT,'NaN'::DOUBLE),"
                   "(9007199254740993::BIGINT,3::BIGINT,'Infinity'::DOUBLE),"
                   "(9007199254740993::BIGINT,NULL::BIGINT,'-Infinity'::DOUBLE),"
                   "(1::BIGINT,NULL::BIGINT,NULL::DOUBLE)) t(id,amount,f)")
    with ParquetEngine() as engine:
        d=engine.register(source)
        preview=preview_wire(d.columns,engine.preview(d.id,["id","amount","f"]))
        aggregate=aggregate_wire(d.columns,engine.aggregate(d.id,group_by=["id"],sum_column="amount"))
        assert d.columns[0]==("id","BIGINT")
    # Strict JSON, no NaN/Infinity numeric tokens, all 64-bit IDs strings.
    payload=json.loads(json.dumps({"preview":preview,"aggregate":aggregate},allow_nan=False))
    rows={tuple(r[:2]):r[2] for r in payload["preview"]["rows"]}
    assert rows[("9007199254740992","9223372036854775807")]==1.0
    assert rows[("9007199254740992","2")]=={"non_finite":"NaN"}
    assert rows[("9007199254740993","3")]=={"non_finite":"Infinity"}
    assert rows[("9007199254740993",None)]=={"non_finite":"-Infinity"}
    assert rows[("1",None)] is None
    assert {tuple(r) for r in payload["aggregate"]["rows"]}=={
        ("9007199254740992",2,"9223372036854775809"),
        ("9007199254740993",2,"3"),("1",1,None)}
    assert [f["encoding"] for f in payload["aggregate"]["fields"]]==[
        "decimal_string","bounded_count","decimal_string"]
    # Real JS parse verifying the exact string rather than Number conversion.
    if shutil.which("node"):
        proc=subprocess.run(["node","-e", """
          const p = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
          const rows=p.aggregate.rows;
          if (rows.find(r=>r[0]==='9007199254740992')[2]!=='9223372036854775809'
              || !rows.find(r=>r[0]==='9007199254740993')
              || rows.find(r=>r[0]==='1')[2]!==null) process.exit(1);
        """],input=json.dumps(payload,allow_nan=False),text=True,capture_output=True)
        assert proc.returncode==0,proc.stderr


def test_small_exact_counts_and_uint_sum_are_distinct_encodings(tmp_path):
    src=parquet(tmp_path,"small","SELECT * FROM (VALUES (1::UTINYINT,18446744073709551615::UBIGINT),"
                "(1::UTINYINT,18446744073709551615::UBIGINT)) t(region,n)")
    with ParquetEngine() as e:
        d=e.register(src)
        agg=aggregate_wire(d.columns,e.aggregate(d.id,group_by=["region"],sum_column="n"))
        assert agg["rows"]==[[1,2,"36893488147419103230"]]
        assert [f["role"] for f in agg["fields"]]==["group","count","sum"]


def test_partitioned_result_schema_and_large_sum_wire(tmp_path):
    from partitioned_join import RangePartition, run_partitioned
    from test_join_recipe import recipe
    a=parquet(tmp_path,"l0","SELECT 0::BIGINT id,9223372036854775807::BIGINT amount")
    b=parquet(tmp_path,"r0","SELECT 0::BIGINT id,9007199254740992::BIGINT region")
    c=parquet(tmp_path,"l1","SELECT * FROM (VALUES (1::BIGINT,2::BIGINT),(2::BIGINT,3::BIGINT)) t(id,amount)")
    d=parquet(tmp_path,"r1","SELECT * FROM (VALUES (1::BIGINT,9007199254740992::BIGINT),"
                            "(2::BIGINT,9007199254740993::BIGINT)) t(id,region)")
    result=run_partitioned(recipe(),[RangePartition(0,1,[a],[b],1,1),
               RangePartition(1,3,[c],[d],2,2)],start=0,stop=3)
    wire=aggregate_wire(result["output_schema"],result["result"])
    assert {tuple(row) for row in wire["rows"]}=={
        ("9007199254740992",2,"9223372036854775809"),("9007199254740993",1,"3")}
