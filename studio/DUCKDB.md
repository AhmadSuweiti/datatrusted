# Datatrusted Studio: optional DuckDB execution preview

A local Python API for large, **already prepared Parquet** datasets. The core
`pip install datatrusted` and bounded pandas Studio UI stay independent.
The Python API is not part of the published PyPI package. This combined Studio preview also connects the checked join recipe to a separate local Parquet browser view; see [Studio setup](README.md#optional-larger-data-parquet-recipes).

## Try it

From a repository checkout, use an isolated Python 3.12 environment:

```sh
python -m pip install duckdb==2.0.1 pytest pandas==3.1.2
python -m pytest studio/tests/test_duckdb_engine.py
```

In Python, with the repository's `studio/` directory on the import path:

```python
from duckdb_engine import ParquetEngine

with ParquetEngine(threads=2, memory_mb=512, temp_mb=1024) as engine:
    facts = engine.register_files(["orders-000.parquet", "orders-001.parquet"])
    customers = engine.register("customers.parquet")
    # Both customer_id columns must have identical exact types.
    plan = engine.inspect_join(facts.id, customers.id, ["customer_id"],
                              "left", "many_to_one")
    if not plan["allowed"]:
        raise ValueError(plan["reasons"])
    joined = engine.join(facts.id, customers.id, ["customer_id"],
                         "left", "many_to_one")
    paid = engine.filter(joined.id, "amount_cents", "gte", 5000)
    print(engine.aggregate(paid.id, group_by=["region"], sum_column="amount_cents"))
    print(engine.preview(paid.id, ["customer_id", "region"], limit=10))
```

This is a sequence of real typed operations, not an arbitrary SQL interpreter
or a saved visual recipe yet. `join()` performs the check itself even when
there is no earlier inspection. Each successful handle records parent IDs,
schema, row count, and operation. Handles remain lazy; only requested columns
are needed for downstream queries. No joined dataset is copied into Python.

## Correctness and resource boundaries

- Explicit one-file or partition roster (up to 128 local Parquet files) with
  identical flat column names, order and exact types; duplicate files or
  case-insensitive header collisions are rejected; no path globs, implicit
  partition discovery, remote storage or union-by-name. Files must remain
  unchanged; ordinary edits/replacements invalidate descendants, but file
  metadata checks are not cryptographic integrity or a concurrent writer
  snapshot. Row count is not proof that the caller supplied every partition.
- Signed/unsigned 8/16/32/64-bit integer, boolean, text, float and double
  payload columns; exact typed joins and ordinary filters use integer/text/
  boolean, and join storage types must match exactly. Float comparison and
  float-key joins are deliberately refused; only SQL null predicates work
  on float columns. Decimal money, dates, complex types and arbitrary
  formulas are not implemented. Use integer minor currency units if suitable.
- Exact single/composite-key preflight computes null rows, unmatched row
  counts, extra rows with duplicate keys, matching many-to-many key count,
  and predicted output rows using wide integer multiplication. Null keys,
  duplicate-key violations, unsafe fan-out and over-budget output are blocked.
  Results are virtual, not fully materialized or atomically published.
- Aggregate count and integer sum are exact with 128-bit sums. Group
  count is checked against the handle's verified row count. Group by up
  to 8 exact scalar columns; return at most 1,000 groups or fail. Null
  keys grouped together; SQL null sum inputs ignored, all-null sum is None.
  Previews project at most 32 columns and 40 rows, truncate displayed
  text, **have no guaranteed order** and are not an audit sample.
- Up to 1,024 columns, 200M rows per handle by default (configurable
  up to 1B), 32 dataset handles and depth 8. A private temporary spill
  directory, limited DuckDB buffer memory and spill size, synchronous
  single-user connection. These engine settings do not cap total process
  RSS or promise an arbitrary query will fit. No public HTTP endpoint,
  multi-user auth, external SQL, writes to the input files or result export.
- This implements exact operational integrity checks, not all
  `datatrusted.audit()` metrics. No sample-derived trust score, source
  completeness certification, training or full table materialization.

DuckDB's [Parquet projection and filter pushdown](https://duckdb.org/docs/stable/data/parquet/overview),
[prepared statements](https://duckdb.org/docs/current/sql/query_syntax/prepared_statements)
and [memory management](https://duckdb.org/2024/07/09/memory-management) inform
this design.

## Benchmark actual adapter

Run on Linux with adequate disk-backed storage, in named new directories.
`benchmark_duckdb.py` generates only synthetic data; scripts keep inputs
for inspection, then you may remove your own generated directories.

```sh
cd studio
python benchmark_duckdb.py --data-dir ./new-run --rows 1000000
# Optional, 100M rows × four integer columns (at least 4 GiB free disk):
python benchmark_duckdb.py --data-dir ./new-100m-run --rows 100000000
# Actual wide adapter on a previously generated benchmarks/wide dataset:
python benchmark_wide_adapter.py --data-dir ../wide-run --dimension-dir ../new-dim --rows 1000000
```

The separate raw engine comparisons are under
[`benchmarks/columnar`](../benchmarks/columnar/README.md) and
[`benchmarks/wide`](../benchmarks/wide/README.md). They are candidate engine
benchmarks, not proof of browser UI performance or of 100M × 1,000
physically stored rows. The latter was not generated: the low-cardinality
synthetic wide file alone would be about 54 GB compressed at 100M rows.

## Next

Connect the typed engine to versioned recipes, explicit projections, safely
configured schema casts and formulas, plus a bounded worker UI with genuine
run status, audit evidence, cancellation, and staged output publication.

### Verified adapter measurements, 2026-12-28

Python 3.12.16, DuckDB 2.0.1, Intel Xeon Platinum 8573C cloud host
(9 reported logical CPUs, 9.7 GiB RAM), engine two threads and 512 MB
buffer memory limit, 1 GB maximum spill. The measurements are constrained
engine settings on this host, not a low-spec device hardware test. OS
caches were not cleared.

| Physical fact dataset | Dimension | Exact preflight | Join + group-by, median of 3 | Preflight + first grouped run |
|---|---:|---:|---:|---:|
| 100M × 4 columns (312.7 MB) | 100k unique keys | 1.069 s | 0.914 s | 1.983 s |
| 1M × 1,000 columns (537.5 MB, ten files) | 1M unique keys | 0.629 s | 0.265 s | 0.888 s |

Both use true Parquet files and the implemented checked lazy join API,
return 100 groups with exact counts and integer sums, and independently
verify each group. Registration took 0.054 s and 1.516 s, respectively;
generation, registration, rendering, full audit, training and full joined
output materialization are excluded from the last column. Combined peak
process RSS (including generation/reference checks) was 100.2 MiB narrow
and 453.3 MiB wide. The narrow case checked a many-to-one join; the wide
case checked a one-to-one join. Reproducible results:
[`adapter-100m.jsonl`](../benchmarks/columnar/adapter-100m.jsonl),
[`adapter-1m.jsonl`](../benchmarks/wide/adapter-1m.jsonl).

Timing is workload-specific. Projected keys and measures, low cardinality,
local compressed Parquet and small grouped outputs are favorable.

### Reusable projected join recipe (version 1)

A wide table need not send every column into a join. The local
`ParquetEngine.project(id, columns)` keeps an explicit ordered list of
columns; it is lazy and leaves the input unchanged. The reusable
`JoinRecipe` binds separately to existing local dataset handles and runs
projection → checked join → exact integer aggregate. It keeps every join
key, rejects payload column collisions, validates the requested sum/group
fields and returns the actual key preflight report. If the recipe fails,
only handles created during that run are discarded; inputs remain.
For example, the [saved JSON recipe](recipes/wide_join.json) includes just
`id, amount` from one 1,000-column table and `id, region` from another.

```python
import json
from pathlib import Path
from duckdb_engine import ParquetEngine
from join_recipe import JoinRecipe

recipe = JoinRecipe.from_dict(json.loads(Path("recipes/wide_join.json").read_text()))
with ParquetEngine(threads=2, memory_mb=512, temp_mb=1024) as engine:
    left = engine.register_files(["left-000.parquet", "left-001.parquet"])
    right = engine.register_files(["right-000.parquet", "right-001.parquet"])
    result = recipe.run(engine, left.id, right.id)
    print(result["join_check"])
    print(result["result"]["rows"])
```

Run from `studio/`. Recipe JSON contains only versioned structured choices,
not SQL, file paths, credentials, data bindings, or a source readiness proof.
The version is a schema version, not an immutable dataset version. A result
is a checked lazy handle and a bounded group result, not a durable materialized
output. This first recipe only handles a projected inner/left join and
bounded count/sum; general DAGs, automatic repartitioning, formula recipes,
general visual DAGs, scheduling and cancellation are future work; the separate Studio browser preview runs the version-1 projected recipe.
The independently partitioned generated-range scale benchmark is described in
[`benchmarks/partitioned`](../benchmarks/partitioned/README.md).

### Bounded execution across pre-partitioned input pairs

For very large data, an optional `run_partitioned` helper accepts the same
saved join recipe and **caller-supplied contiguous, non-overlapping integer
key intervals** with explicit left/right file rosters and expected row counts.
For example, with two already partitioned physical inputs:

```python
from partitioned_join import RangePartition, run_partitioned

parts = [
    RangePartition(0, 100_000, ["left-0.parquet"], ["right-0.parquet"], 100_000, 100_000),
    RangePartition(100_000, 200_000, ["left-1.parquet"], ["right-1.parquet"], 100_000, 100_000),
]
result = run_partitioned(recipe, parts, start=0, stop=200_000, threads=2, memory_mb=512)
print(result["join_check"])
print(result["result"]["rows"])
```

Single exact integer join key; every row's key must be non-null and within
its interval (verified from min/max plus complete counts), with identical
schemas across partitions. A roster gap, overlap, repeated file, wrong
declared row count, changed source, incompatible schema, or bad join blocks
the run. Independent key preflight applies per partition; disjoint
integer ranges prevent cross-partition matches. The runner combines the
exact group counts and sums, respects the global output/group cap, and
does not publish partial results or retain large intermediate handles.
Null aggregate inputs follow the same SQL SUM semantics. It returns an
aggregate result rather than a materialized joined dataset. Up to 1,000
explicit pairs, 4,096 files and configured total input/output row limit
at most 1B rows. The range manifest and expected counts are caller
assertions, not proof that no source partition was omitted externally;
file metadata checks are not authentication or a concurrent-writer snapshot.
Automatic range discovery, repartitioning, durable results, and a UI
are not implemented. This is the actual adapter, separate from the
generated-range 900M logical benchmark.

### Exact browser-compatible wire format

Python engine methods continue returning native integers. The optional
`duckdb_wire.preview_wire(schema, preview)` and
`duckdb_wire.aggregate_wire(schema, aggregate)` serialize only bounded
results, with explicit field types and encoding labels. Every BIGINT,
UBIGINT and HUGEINT is represented as a decimal string, even small values
of those types; integer sums always use strings. Bounded counts stay JSON
numbers. Non-finite FLOAT/DOUBLE preview values are tagged objects such as
`{"non_finite":"NaN"}`, distinct from genuine SQL null. Finite floats
remain approximate. Strict JSON can use `allow_nan=False`; clients must
not convert exact decimal strings back to JavaScript Number for display,
sorting or comparisons. Aggregate fields identify group/count/sum roles.
The recipe and range-partition result include `output_schema` for this
boundary. In the combined Studio preview, the local worker captures this representation for the bounded aggregate and input preview. The partitioned runner is still a Python API, not a browser route.
