"""Local-only fixture tests for the public-data acceptance benchmark."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
pa=pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

STUDIO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDIO))
from benchmark_taxi_http import reference


def inputs(tmp_path, keys):
    trips=tmp_path/"trips.parquet"
    zones=tmp_path/"zones.csv"
    pq.write_table(pa.table({
        "PULocationID":pa.array(keys,type=pa.int32()),
        "tpep_pickup_datetime":pa.array([0]*len(keys),type=pa.timestamp("us"))
    }),trips)
    with zones.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerows([["LocationID","Borough"],[1,"Unknown"],[2,"N/A"],[3,"Queens"],[5,"Bronx"]])
    return trips,zones


def test_real_http_taxi_fixture_preserves_unknown_na_and_miss(tmp_path):
    trips,zones=inputs(tmp_path,[1,2,3,3,4])
    run=subprocess.run([sys.executable,str(STUDIO/"benchmark_taxi_http.py"),
        "--trips",str(trips),"--zones",str(zones),"--data-dir",str(tmp_path/"prepared")],
        check=True,capture_output=True,text=True,timeout=45)
    got=json.loads(run.stdout)
    assert got["reference_verified"] and got["raw_registration_refusal"]
    assert got["join"]=={"rows":5,"unmatched_pickups":1,"unused_zone_rows":1,"right_duplicates":0}
    assert {(label,n) for label,n in got["borough_counts"]}=={("Unknown",1),("N/A",1),("Queens",2),(None,1)}
    assert got["duplicate_control"]["status"]=="blocked"
    assert got["duplicate_control"]["previous_result_preserved"]
    assert (tmp_path/"prepared"/"recipe.json").is_file()


def test_reference_rejects_null_join_key_and_duplicate_lookup(tmp_path):
    trips,zones=inputs(tmp_path,[1,None])
    with pytest.raises(ValueError,match="null keys"):reference(trips,zones)
    with zones.open("a",encoding="utf-8") as f:f.write("1,Duplicate\n")
    with pytest.raises(ValueError,match="unique int32"):reference(trips,zones)
