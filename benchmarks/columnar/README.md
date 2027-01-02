# Datatrusted Studio: local columnar-engine benchmark

This benchmark evaluates a **candidate execution backend**, not a released
Datatrusted feature. It uses only deterministic generated data and does no
remote reads, network queries, or ML training.

## Measurements (2026-12-28)

Host: Linux cloud computer, Intel Xeon Platinum 8573C, reported 9 logical
CPUs and 9.7 GiB physical RAM; shared host load was uncontrolled. DuckDB and
Polars were limited to 2 engine threads; PyArrow CPU and I/O thread pools
were limited to 2 for the pandas run. DuckDB buffer memory limit 512 MB and
spill limit 2 GB. Python 3.12.16, DuckDB 2.0.1, Polars 2.2.0, pandas 3.1.2,
PyArrow 27.0.0, NumPy 2.5.5. Local disk-backed workspace, not remote storage.

Each fact record contains only four integer fields: a sequential row ID,
customer ID in [0,100000), amount in cents, and status in [0,5). A generated
dimension has 100,000 unique customer IDs and 100 region groups. Files use
ZSTD Parquet (row groups of approximately 122,880 rows). The 100M-row fact
file was 581.67 MiB; its dimension was 0.24 MiB.

Median of three queries in seconds, first and repeated queries included:

| Fact rows | DuckDB filter | DuckDB join | Polars filter | Polars join | pandas filter | pandas join |
|---:|---:|---:|---:|---:|---:|---:|
| 1M | 0.012 | 0.023 | 0.021 | 0.054 | 0.031 | 0.172 |
| 5M | 0.043 | 0.065 | 0.032 | 0.125 | 0.123 | 0.581 |
| 10M | 0.072 | 0.151 | 0.072 | 0.371 | 0.414 | 1.159 |
| 100M | 0.725 | 1.216 | 0.460 | 1.974 | not run | not run |

- Filter: status = 1 and amount >= 5000; count and sum qualifying rows,
  returning one group. About 10% of fact rows qualify.
- Join: inner join on customer ID with a unique dimension, then count and
  sum by region (100 output groups); counts total exactly the fact row
  count. Full grouped counts and sums agreed across tested engines.
- 100M query ranges: DuckDB 0.723–0.799 s filter, 1.187–1.321 s join;
  Polars 0.385–0.496 s filter, 1.956–2.326 s join. DuckDB isolated worker
  peak RSS: 144.6 MiB. Polars: 120.7 MiB. Linux ru_maxrss is KiB, converted
  to MiB by dividing by 1024; RSS includes libraries, query memory and
  allocations, not the OS page cache, and is not a memory budget.
- Separate exact 100M join preflight grouped each input by key, counted
  nulls/unmatched/duplicate key groups and calculated the predicted inner
  join row count with a wide integer. Times: 1.656, 1.580, 1.525 s.
  Zero left unmatched and right duplicate groups, predicted 100M rows.
  This is a single-key integrity check, not a general-purpose join validator.

The original observations are preserved unmodified in
`measured-results.jsonl` and `measured-preflight.jsonl`. Their scripts had the
same schemas, query shapes and timing boundaries; the runnable scripts here
have been hardened to require fresh output directories, enforce limits, retain
generated files, isolate workers without public file-path arguments and (for
preflight) independently verify predicted row count with a scalar join. The
hardened scripts were rerun at 100k rows, not 100M; results are separately
recorded in `smoke-benchmark.jsonl` and `smoke-preflight.jsonl`.

## Run safely

Linux and Python 3.12 are recommended for the pinned comparison. Use an
environment isolated from Datatrusted's core dependencies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

# Existing disk-backed parent; the final directory names must NOT exist.
mkdir -p benchmark-runs
python benchmark.py --data-dir benchmark-runs/query-smoke --sizes 100000
python preflight.py --data-dir benchmark-runs/preflight-smoke --size 100000

# Optional full size run. Use new directory names each time.
python benchmark.py --data-dir benchmark-runs/query-full --sizes 1000000 5000000 10000000 100000000
python preflight.py --data-dir benchmark-runs/preflight-full --size 100000000
```

Both commands require an explicit new output directory, create only that
directory (not missing parents), reject existing directories/files/symlinks,
and retain generated files for inspection rather than delete them. The
scripts read only the generated Parquet files as data inputs. Use a
disk-backed directory (not tmpfs); the preflight and benchmark guard for
at least 4 GiB free storage and 2 GiB currently available RAM, limit fact
size to 100M and benchmark total to 116M rows, and run backends sequentially.
The worker timeout is 180 seconds. Pandas is deliberately omitted above
10M. Shared resource availability can change; Polars streaming does not
impose a strict peak-memory cap, and DuckDB's memory limit is not a total
process RSS limit. Do not assume these safeguards guarantee completion.
Review and remove the generated folders yourself if desired.

## Limitations and decision

These are local-file, narrow, synthetic workloads with small aggregated
outputs, not cold-cache measurements. Files were generated immediately
before scanning and engines ran in a fixed order, so the operating system
cache was not cleared. Query timings include needed-column reads, filters,
aggregation and fetching the bounded grouped result, but exclude generation,
process startup/import, schema inference on CSV, full data audit, persisting
or transferring a giant joined output, UI/HTTP latency, model training, and
network storage. Original 100M generation took ~15.3 seconds. The pandas
join additionally validates cardinality; the separately timed DuckDB
preflight is closer to an equivalent guarded operation. Do not add these
times to claim a general end-to-end service level or extrapolate to arbitrary
wide tables, many-to-many joins, high-cardinality aggregation, or concurrent
workloads. Confirm real use cases and compare on representative hardware.

Recommended next step: optional DuckDB backend for Studio's relational data
preparation, direct Parquet projection/filter pushdown and bounded previews.
Keep pandas as the existing Python-library path. Compile typed UI operation
descriptors to parameterized queries, quote only schema-validated identifiers,
never run arbitrary user SQL/Python, and validate join cardinality/null policy
before materialization. Engine-native exact checks, sampled previews and
approximate exploratory statistics must be visibly distinguished. Measure
operator latency, ingestion/materialization, complete audit latency, memory,
and failure behavior separately. Polars is a viable alternative for streaming
frame analysis; this small benchmark does not establish broad dominance.

Official engine references:
- [DuckDB Parquet reading and writing](https://duckdb.org/docs/data/parquet/overview)
- [DuckDB file format performance](https://duckdb.org/docs/stable/guides/performance/file_formats)
- [DuckDB memory and workload tuning](https://duckdb.org/docs/guides/performance/how-to-tune-workloads)
- [Polars lazy streaming](https://docs.pola.rs/user-guide/concepts/streaming/)

See [the implemented optional DuckDB adapter](../../studio/DUCKDB.md)
for a distinct 100M-row checked join plus group-by benchmark using
four narrow integer columns. It includes exact key preflight and verifies
every output group against integer arithmetic; see `adapter-100m.jsonl`.
