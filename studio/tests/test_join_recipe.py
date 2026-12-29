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
