# Two wide inputs: bounded partitioned join test

This is a **synthetic logical** large-scale stress test and a separate
physical saved-recipe replay. An uncompressed fully populated pair of
900M × 1,000 tables contains 1.8 trillion cells: even at a byte per cell
that's 1.8 TB; eight-byte values would be 14.4 TB. We do not generate or
read 1.8 trillion stored cells on this computer.

## Logical join

Each side has a genuine 1,000-column generated SQL schema with exact
sequential 64-bit keys covering 0..N-1. All keys on both sides take part in
the join. The right range is traversed in reverse within each disjoint
5-million-row key interval, intentionally differing from left source
order. The query projects the two keys and three required measure/group
fields; the other 997–998 expressions per side are not computed. The
physical optimizer plan contains a real hash join with two range sources.
Each interval returns 100 or fewer groups: count, left amount sum, right
score sum, and sum of their product. Python independently computes exact
expected counts and all sums using periodic integer arithmetic; every
group of every partition and the final combined output are checked.
Partition keys are unique and non-null by construction; the benchmark
does not run full arbitrary-file cardinality preflight or repartition
unsorted real inputs.

```sh
python -m pip install duckdb==2.0.1
python benchmarks/partitioned/two_wide_join.py --rows 1000000 --batch 500000 --spill-parent .
python benchmarks/partitioned/two_wide_join.py --rows 900000000 --batch 5000000 --spill-parent .
```

The latter executes 180 separate bounded joins, not an instantaneous
schema-only count and not one 900M-key global hash table. No external data,
no full joined output materialized, no physical wide input I/O, no
shuffle or partition-generation cost. Favorably pre-partitioned uniform
key ranges; no skew, duplicate rows, strings, wide payload copy, or
unrelated aggregation. Each part is independently checked before merging
results. Two DuckDB threads, 512 MB buffer memory setting, up to 1 GB
private temporary spill. This setting is not a hard total memory cap.
Actual host was a cloud Xeon Platinum 8573C, nine reported logical CPUs
and ~9.7 GiB host RAM. The benchmark does not establish laptop performance.

## Physical recipe replay

The saved `studio/recipes/wide_join.json` is a reusable versioned example
that projects an integer key and one measure or group field from each
wide source, executes the actual checked `ParquetEngine` join, then
aggregates row count and integer sum by group. The physical replay builds
both 1,000-column tables with compressed Parquet and actually registers
the files, projects required columns, runs exact key preflight and the
join, tests final counts/sums and retains the source files for inspection.
The extra 997–998 fields are independently hashed low-cardinality
integer features; compression is favorable, not representative of all data.
No missing files are inferred; caller provides the explicit roster.

```sh
python studio/benchmark_join_recipe.py --data-dir ./new-physical-run --rows 1000
python studio/benchmark_join_recipe.py --data-dir ./new-physical-full --rows 1000000
```

Fresh directory required. Linux, pinned Python/DuckDB version recommended.
Maximum one million physical rows per input; use a disk-backed directory,
at least 5 GiB free. Generation uses 768 MB engine memory, queries 512 MB;
both use two threads. Generation, registration, and query timing are
reported separately. No arbitrary paths inside a recipe; this benchmark
reads only generated synthetic inputs. No automatic partition discovery or repartitioning of arbitrary existing data.
The separate checked range-partition runner accepts explicit physical file pairs.
Neither test does full-table auditing, output persistence, network I/O,
browser rendering, or ML training.

### Measured 900M-per-side generated join, 2026-12-29 (Amman)

Full verified run (see `logical-900m.jsonl`): 900,000,000 rows and 1,000
logical columns **on each side**, 180 intervals of 5M rows, real hash join
of all generated keys returning 900M one-to-one matches, bounded 100-group
result. Wall 208.7691s (3m 29s), summed query time 208.6215s, max
partition 2.3143s, peak process RSS 595.7 MiB. Both measures sum to
449,550,000,000 and product sum 247,718,250,000,000; each partition group
and final group verified by independent arithmetic. Python 3.12.16,
DuckDB 2.0.1, 2 threads, 512 MB engine memory budget, 1 GB spill limit.
Generated keys and selected fields, no physical full-width table or full
joined data materialized. No arbitrary 900M full-width performance claim.

### Actual two physical wide tables, 2026-12-29 (Amman)

Both tables were materialized at 1M rows × 1,000 columns each, ten Parquet
files per side: 537,621,203 bytes left and 537,193,238 bytes right.
Synthetic generation 110.4995s; registration 3.2064s. Actual saved-recipe
projection, key integrity preflight, join and grouped aggregate measured
1.547 / 1.6207 / 1.493s, median 1.547s. All 1M matches, 100 exact groups.
Generation-inclusive process RSS 702.7 MiB; generation buffer 768 MB,
query buffer 512 MB. If compressed size scaled linearly for this low
cardinality fixture, both 900M-wide tables would total roughly 967 GB
compressed: not generated on this 20GB workspace. Logs:
`physical-1m.jsonl`.

The actual range-partition runner can be rehearsed on the **same** generated
physical files without generating them again:

```sh
python studio/benchmark_partitioned_recipe.py --data-dir ./new-physical-full --rows 1000000
```

Actual range-partition recipe replay on the 20 physical files: ten
100,000-row pairs, 1,074,814,441 bytes total, 1M checked matches and 100
exact groups. **9.8193 seconds end-to-end**, including file registration,
range/count validation, key integrity checks, joins, and combining the
bounded group results. Peak process RSS 124.6 MiB; two threads, 512MB
buffer limit. This includes more checks and more metadata work than the
unpartitioned recipe's measured query-only time. Both are on the same
host, no intentional cache clearing. Log `partitioned-physical-1m.jsonl`.
The runner was not tested on physically stored 900M-wide inputs.
