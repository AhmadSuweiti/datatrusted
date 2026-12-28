"""A bounded synthetic benchmark; not an arbitrary 100M-row scalability claim."""
import json
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from engine import Workspace


def main():
    w = Workspace()
    rows = 100_000
    start = perf_counter()
    fact = w.add("synthetic facts", pd.DataFrame({
        "record_id": np.arange(rows), "customer_id": np.arange(rows) % 10_000,
        "amount": np.arange(rows) % 200, "segment": np.arange(rows) % 7,
    }), [], "Synthetic fixture")
    dim = w.add("synthetic dimension", pd.DataFrame({
        "customer_id": np.arange(10_000), "region_id": np.arange(10_000) % 10
    }), [], "Synthetic fixture")
    initial = (perf_counter() - start) * 1000
    t0 = perf_counter()
    plan = w.inspect_join(fact["id"], dim["id"], ["customer_id"], "left", "many_to_one")
    inspect = (perf_counter() - t0) * 1000
    assert plan["allowed"]
    t0 = perf_counter()
    joined = w.join(fact["id"], dim["id"], ["customer_id"], "left", "many_to_one")
    join_total = (perf_counter() - t0) * 1000
    assert joined["rows"] == rows
    t0 = perf_counter()
    filtered = w.filter(joined["id"], "amount", "gte", 100)
    filter_total = (perf_counter() - t0) * 1000
    assert filtered["rows"] == 50_000
    t0 = perf_counter()
    assert len(w.preview(filtered["id"])["rows"]) == 40
    preview_total = (perf_counter() - t0) * 1000
    print(json.dumps({
        "python": platform.python_version(), "pandas": pd.__version__, "machine": platform.machine(),
        "fact_rows": rows, "dimension_rows": 10_000, "joined_rows": joined["rows"],
        "filtered_rows": filtered["rows"], "initial_build_and_audit_ms": round(initial, 2),
        "join_inspect_ms": round(inspect, 2), "join_and_audit_ms": round(join_total, 2),
        "join_transform_ms": joined["elapsed_ms"], "join_audit_ms": joined["audit_ms"],
        "filter_and_audit_ms": round(filter_total, 2), "filter_transform_ms": filtered["elapsed_ms"],
        "filter_audit_ms": filtered["audit_ms"], "preview_40_ms": round(preview_total, 2),
    }))


if __name__ == "__main__":
    main()
