import json
from pathlib import Path
import pytest
from test_duckdb_engine import parquet
from duckdb_engine import EngineError, ParquetEngine
from join_recipe import JoinRecipe


def recipe():
    return JoinRecipe.from_dict(json.loads((Path(__file__).resolve().parents[1]/"recipes/wide_join.json").read_text()))


def test_two_wide_inputs_exact_projection_join(tmp_path):
    a=parquet(tmp_path,"a","SELECT i::BIGINT id,(i%1000)::INTEGER amount,"
              +", ".join(f"{n}::INTEGER l{n}" for n in range(998))+" FROM range(100) t(i)")
    b=parquet(tmp_path,"b","SELECT (99-i)::BIGINT id,((99-i)%2)::INTEGER region,"
              +", ".join(f"{n}::INTEGER r{n}" for n in range(998))+" FROM range(100) t(i)")
    with ParquetEngine() as e:
        left,right=e.register(a),e.register(b)
        assert len(left.columns)==len(right.columns)==1000
        with pytest.raises(EngineError,match="column limits"):
            e.join(left.id,right.id,["id"],"inner","one_to_one")
        definition=recipe()
        assert JoinRecipe.from_dict(json.loads(json.dumps(definition.to_dict())))==definition
        result=definition.run(e,left.id,right.id)
        assert result["input_rows"]==[100,100]
        assert result["projected_columns"]==[2,2]
        assert result["joined_rows"]==100
        assert result["join_check"]["allowed"] and result["join_check"]["unmatched_left"]==0
        assert result["join_check"]["output_columns"]==3
        assert set(result["result"]["rows"])=={(0,50,2450),(1,50,2500)}
        assert result["output_columns"]==["id","amount","region"]
        j=e._get(result["joined_dataset"])
        assert [e._get(p).parents for p in j.parents]==[(left.id,),(right.id,)]
        assert len(left.columns)==len(right.columns)==1000


def test_recipe_immutable_version_and_validation():
    data=recipe().to_dict()
    r=JoinRecipe.from_dict(data);data["left_columns"].append("unexpected")
    assert r.left_columns==("id","amount")
    for patch in ({"version":True},{"version":2},{"raw_sql":"select *"},{"left_columns":["amount"]},
                  {"right_columns":["id","amount","region"]},{"group_by":["unknown"]},
                  {"sum_column":"unknown"},{"max_groups":False},{"keys":["id","id"]}):
        with pytest.raises(EngineError):
            JoinRecipe.from_dict(recipe().to_dict()|patch)


def test_recipe_failure_rolls_back_only_new_handles(tmp_path):
    a=parquet(tmp_path,"a","SELECT 1::BIGINT id,1::INTEGER amount")
    b=parquet(tmp_path,"b","SELECT * FROM (VALUES (1::BIGINT,1::INTEGER),(1::BIGINT,2::INTEGER)) t(id,region)")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        saved=set(e._datasets)
        with pytest.raises(EngineError,match="Join blocked"):
            recipe().run(e,l.id,r.id)
        assert set(e._datasets)==saved
        assert e.preview(l.id,["id"])["rows"]==[(1,)]


def test_recipe_group_cap_is_atomic(tmp_path):
    a=parquet(tmp_path,"a","SELECT i::BIGINT id,1::INTEGER amount FROM range(2) t(i)")
    b=parquet(tmp_path,"b","SELECT i::BIGINT id,i::INTEGER region FROM range(2) t(i)")
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        saved=set(e._datasets)
        with pytest.raises(EngineError,match="group"):
            JoinRecipe.from_dict(recipe().to_dict()|{"max_groups":1}).run(e,l.id,r.id)
        assert set(e._datasets)==saved
        assert e.aggregate(l.id,sum_column="amount")["rows"]==[(2,2)]


def difference_recipe():
    from join_recipe import DifferenceRecipe
    return DifferenceRecipe.from_dict({
        "version":2,"kind":"join_difference","left_columns":["id","campaign","revenue_cents"],
        "right_columns":["id","cost_cents"],"keys":["id"],"how":"left","cardinality":"one_to_one",
        "group_by":["campaign"],"difference":{"left_column":"revenue_cents","right_column":"cost_cents","name":"profit_cents"},
        "max_groups":100,
    })


def test_difference_recipe_exact_and_contribution(tmp_path):
    from join_recipe import DifferenceRecipe, parse_recipe
    from duckdb_wire import aggregate_wire
    data=difference_recipe().to_dict()
    spec=parse_recipe(json.loads(json.dumps(data)))
    assert spec==difference_recipe() and isinstance(spec,DifferenceRecipe)
    left=parquet(tmp_path,"revenue","""SELECT * FROM (VALUES
      (1::BIGINT,'A',18446744073709551615::UBIGINT),(2,'A',15::UBIGINT),(3,'A',NULL::UBIGINT),
      (4,'B',7::UBIGINT),(5,'C',3::UBIGINT),(6,'D',10::UBIGINT)) t(id,campaign,revenue_cents)""")
    right=parquet(tmp_path,"cost","""SELECT * FROM (VALUES
      (1::BIGINT,0::BIGINT),(2,20::BIGINT),(3,20::BIGINT),(4,NULL::BIGINT),(5,3::BIGINT)) t(id,cost_cents)""")
    with ParquetEngine() as e:
        l,r=e.register(left),e.register(right)
        result=spec.run(e,l.id,r.id)
        assert result["joined_rows"]==6 and result["join_check"]["unmatched_left"]==1
        expected={("A",3,2,18446744073709551610),("B",1,0,None),("C",1,1,0),("D",1,0,None)}
        assert set(result["result"]["rows"])==expected
        wire=aggregate_wire(result["output_schema"],result["result"])
        assert [f["role"] for f in wire["fields"]]==["group","count","contribution","sum"]
        assert {tuple(row) for row in wire["rows"]}=={(g,rows,valid,None if total is None else str(total)) for g,rows,valid,total in expected}
        rows=DifferenceRecipe.from_dict(data|{"group_by":["id"]}).run(e,l.id,r.id)["result"]["rows"]
        assert (2,1,1,-5) in rows and (6,1,0,None) in rows
        total=DifferenceRecipe.from_dict(data|{"group_by":[]}).run(e,l.id,r.id)["result"]["rows"]
        assert total==[(6,3,18446744073709551610)]


def test_difference_recipe_rejects_invalid_and_preserves_handles(tmp_path):
    from join_recipe import DifferenceRecipe, parse_recipe
    data=difference_recipe().to_dict()
    for patch in ({"sum_column":"cost_cents"},{"version":True},{"kind":"join_aggregate"},
                  {"difference":{"left_column":"cost_cents","right_column":"cost_cents","name":"profit"}},
                  {"difference":{"left_column":"revenue_cents","right_column":"id","name":"profit"}},
                  {"difference":{"left_column":"revenue_cents","right_column":"cost_cents","name":"CAMPAIGN"}},
                  {"difference":{"left_column":"revenue_cents","right_column":"cost_cents","name":"contributing_rows"}},
                  {"difference":{"left_column":"revenue_cents","right_column":"cost_cents","name":"profit","operator":"*"}},
                  {"raw_sql":"select 1"}):
        with pytest.raises(EngineError):parse_recipe(data|patch)
    left=parquet(tmp_path,"revenue","SELECT 1::BIGINT id,'A' campaign,1.2::DOUBLE revenue_cents")
    right=parquet(tmp_path,"cost","SELECT 1::BIGINT id,1::BIGINT cost_cents")
    with ParquetEngine() as e:
        l,r=e.register(left),e.register(right)
        before=set(e._datasets)
        with pytest.raises(EngineError,match="exact integer"):
            difference_recipe().run(e,l.id,r.id)
        assert set(e._datasets)==before


def test_difference_widen_before_subtract_and_empty_result(tmp_path):
    from join_recipe import DifferenceRecipe
    from duckdb_wire import aggregate_wire
    data=difference_recipe().to_dict()|{"group_by":[]}
    left=parquet(tmp_path,"revenue","SELECT 1::BIGINT id,'A' campaign,18446744073709551615::UBIGINT revenue_cents")
    right=parquet(tmp_path,"cost","SELECT 1::BIGINT id,(-9223372036854775808)::BIGINT cost_cents")
    empty=parquet(tmp_path,"empty_cost","SELECT 2::BIGINT id,0::BIGINT cost_cents")
    with ParquetEngine() as e:
        l,r,n=e.register(left),e.register(right),e.register(empty)
        result=DifferenceRecipe.from_dict(data).run(e,l.id,r.id)
        expected=(2**64-1)-(-2**63)
        assert result["result"]["rows"]==[(1,1,expected)]
        assert aggregate_wire(result["output_schema"],result["result"])["rows"]==[[1,1,str(expected)]]
        result=DifferenceRecipe.from_dict(data|{"how":"inner"}).run(e,l.id,n.id)
        assert result["result"]["rows"]==[(0,0,None)]


def test_filtered_recipe_preserves_parent_grain_and_exact_types(tmp_path):
    from join_recipe import parse_recipe
    a=parquet(tmp_path,"proposals","SELECT i::BIGINT id FROM range(1,5) t(i)")
    b=parquet(tmp_path,"tasks","SELECT * FROM (VALUES (1::BIGINT,1::BIGINT,'open'),(1,2,'closed'),(2,3,'closed'),(4,4,NULL)) t(id,task,status)")
    base={"version":1,"kind":"join_aggregate","left_columns":["id"],"right_columns":["id","task"],
          "keys":["id"],"how":"left","cardinality":"one_to_many","group_by":["id","task"],"sum_column":None,"max_groups":100}
    pred={"side":"right","column":"status","dtype":"VARCHAR","operator":"eq","value":"open"}
    data={"version":3,"kind":"filter_inputs_then_join","recipe":base,"filters":[pred]}
    r=parse_recipe(json.loads(json.dumps(data)))
    assert r.to_dict()==data
    with ParquetEngine() as e:
        l,rr=e.register(a),e.register(b)
        result=r.run(e,l.id,rr.id)
        assert result["input_rows"]==[4,4] and result["eligible_rows"]==[4,1]
        assert result["joined_rows"]==4 and result["join_check"]["unmatched_left"]==3
        assert set(result["result"]["rows"])=={(1,1,1),(2,None,1),(3,None,1),(4,None,1)}
        inner=parse_recipe(data|{"recipe":base|{"how":"inner"}}).run(e,l.id,rr.id)
        assert inner["joined_rows"]==1 and inner["result"]["rows"]==[(1,1,1)]
        before=set(e._datasets)
        with pytest.raises(EngineError,match="exact type changed"):
            parse_recipe(data|{"filters":[pred|{"dtype":"BIGINT","value":"1"}]}).run(e,l.id,rr.id)
        assert set(e._datasets)==before
    for invalid in (pred|{"operator":"raw_sql"},pred|{"dtype":"BIGINT","value":1},
                    pred|{"dtype":"BIGINT","value":"9223372036854775808"},pred|{"operator":"not_null"},
                    pred|{"side":"output"},pred|{"dtype":"DOUBLE","value":"1"}):
        with pytest.raises(EngineError):parse_recipe(data|{"filters":[invalid]})
    with pytest.raises(EngineError):parse_recipe(data|{"filters":[pred,pred]})
    with pytest.raises(EngineError):parse_recipe(data|{"recipe":data})


def test_filtered_difference_wide_integer_and_null(tmp_path):
    from join_recipe import parse_recipe
    a=parquet(tmp_path,"a","SELECT * FROM (VALUES (9007199254740992::BIGINT,'A',10::BIGINT),(9007199254740993,'B',20)) t(id,campaign,revenue_cents)")
    b=parquet(tmp_path,"b","SELECT * FROM (VALUES (9007199254740992::BIGINT,3::BIGINT,TRUE),(9007199254740993,5,NULL)) t(id,cost_cents,flag)")
    data={"version":3,"kind":"filter_inputs_then_join","recipe":difference_recipe().to_dict(),
          "filters":[{"side":"left","column":"id","dtype":"BIGINT","operator":"eq","value":"9007199254740993"},
                     {"side":"right","column":"flag","dtype":"BOOLEAN","operator":"is_null","value":None}]}
    with ParquetEngine() as e:
        l,r=e.register(a),e.register(b)
        result=parse_recipe(data).run(e,l.id,r.id)
        assert result["input_rows"]==[2,2] and result["eligible_rows"]==[1,1]
        assert result["result"]["rows"]==[("B",1,1,15)]
