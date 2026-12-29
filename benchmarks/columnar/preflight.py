"""Synthetic exact join-cardinality preflight on a freshly generated dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from benchmark import (DIM, configure_workers, connection, fresh_directory,
                       generate_dimension, generate_fact, row_count)

SQL = """
WITH l AS (
  SELECT customer_id, COUNT(*) n FROM read_parquet(?) GROUP BY customer_id
), r AS (
  SELECT customer_id, COUNT(*) n FROM read_parquet(?) GROUP BY customer_id
)
SELECT
  SUM(COALESCE(l.n, 0)) AS left_rows,
  SUM(COALESCE(r.n, 0)) AS right_rows,
  SUM(CASE WHEN l.customer_id IS NULL THEN COALESCE(l.n,0) ELSE 0 END) AS left_null_keys,
  SUM(CASE WHEN r.customer_id IS NULL THEN COALESCE(r.n,0) ELSE 0 END) AS right_null_keys,
  COUNT(*) FILTER (WHERE l.n>1) AS left_duplicate_key_groups,
  COUNT(*) FILTER (WHERE r.n>1) AS right_duplicate_key_groups,
  SUM(CASE WHEN r.n IS NULL THEN COALESCE(l.n,0) ELSE 0 END) AS unmatched_left_rows,
  SUM(CASE WHEN l.n IS NULL THEN COALESCE(r.n,0) ELSE 0 END) AS unmatched_right_rows,
  SUM(CASE WHEN l.n IS NOT NULL AND r.n IS NOT NULL THEN CAST(l.n AS HUGEINT)*r.n ELSE 0 END) AS predicted_inner_rows
FROM l FULL OUTER JOIN r USING(customer_id)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Fresh directory with existing disk-backed parent.")
    parser.add_argument("--size", type=row_count, default=100_000, help="Synthetic fact rows, 1..100000000 (default 100k).")
    args = parser.parse_args()
    configure_workers()
    directory = fresh_directory(args.data_dir)
    dim, dimension_seconds = generate_dimension(directory)
    fact, generation_seconds = generate_fact(directory, args.size)
    print(json.dumps({
        "size": args.size,
        "fact_mib": round(fact.stat().st_size/1024**2, 2),
        "dimension_mib": round(dim.stat().st_size/1024**2, 2),
        "fact_generation_s": round(generation_seconds, 3),
        "dimension_generation_s": round(dimension_seconds, 3),
    }), flush=True)
    with connection(directory) as con:
        expected = None
        for i in range(3):
            t = perf_counter()
            result = con.execute(SQL, [str(fact), str(dim)])
            labels = [field[0] for field in result.description]
            out = dict(zip(labels, result.fetchone()))
            sec = perf_counter() - t
            if expected is None:
                expected = out
            elif expected != out:
                raise RuntimeError("preflight not repeatable")
            if out["left_rows"] != args.size or out["right_rows"] != DIM:
                raise RuntimeError("unexpected input counts")
            if any(out[key] for key in ("left_null_keys", "right_null_keys", "right_duplicate_key_groups", "unmatched_left_rows")):
                raise RuntimeError("join key/cardinality gate failed")
            if out["predicted_inner_rows"] != args.size:
                raise RuntimeError("join size prediction failed")
            # Unmatched right keys are legitimate for a small synthetic fact table.
            print(json.dumps({"elapsed_s": round(sec, 5), "summary": out}), flush=True)
        # Validate the predicted count independently (result is scalar and does
        # not fetch a materialized 100M row output).
        actual = con.execute("""SELECT COUNT(*) FROM read_parquet(?) l
                              INNER JOIN read_parquet(?) r USING(customer_id)""",
                             [str(fact), str(dim)]).fetchone()[0]
        if actual != expected["predicted_inner_rows"]:
            raise RuntimeError("predicted and actual joined counts differ")
        print(json.dumps({"actual_join_rows": actual, "prediction_matches": True}), flush=True)


if __name__ == "__main__":
    main()
