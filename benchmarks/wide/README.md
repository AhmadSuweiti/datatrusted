# Wide-table synthetic benchmark (December 28, 2026)

DuckDB 2.0.1, Python 3.12.16, Linux cloud host Intel Xeon Platinum 8573C,
9 logical CPUs, 9.7 GiB host RAM, ext disk; 2 engine threads. Wide query
and generation limit 768 MB, spill 512 MB; companion join limit 512 MB,
spill 512 MB. Engine limit is not a hard total process memory limit.
Process peak RSS converted from Linux KiB to MiB. This host was not
a low-spec machine; results use constrained engine settings, not proof
of running comfortably on a particular low-cost PC.

## Scope and observations

Every row has one 64-bit ID and 999 deterministic hashed UTINYINT features
in 0..15. This is narrow TYPE and low-cardinality but wide COLUMN COUNT.
Physical writes use 100k-row ZSTD Parquet chunks, 8192 row groups. For 1M
rows × 1000 columns the physical size was 537,464,115 bytes (~512.6 MiB);
import/generation took 38.0 seconds. Verified schema size, exact row count,
distinct ID count, bounds. For this synthetic distribution extrapolation
to 100M physical rows would be roughly 53.7 GB compressed, far above the
4 GiB disk budget; 100 billion cells at 1 byte alone are 100 GB uncompressed.
The actual 100M × 1000 physical materialization was NOT performed.

- Physical two-feature filter/count/sum: 0.151 / 0.130 / 0.118 s.
- Physical all-column aggregate: sum all 1000 cols, 1M rows, 2.618 s,
  every sum independently verified against direct generated calculation; 
  verification 15.408 s (extra). Peak total process RSS 746.8 MiB includes
  generation and verification.
- Logical 100M × 1000: actual SQL view with 1000 expressions over generated
  range, optimizer computes only requested columns. Filter/aggregate of
  c001,c002: 1.603 / 1.625 / 1.527 s. Exact count and sum verified via direct
  calculation. This is not physical storage I/O or scanning all 1000 cols.
- Actual physical 1M × 1000, join two projected fact columns against
  100k unique-key dimension, count and sum by 100 groups:
  0.219 / 0.235 / 0.212 s. Logical 100M × 1000 same operation:
  2.611 / 2.510 / 2.534 s. Exact grouped count/sum parity vs independent
  direct generation. Combined peak join-process RSS 390.1 MiB.
  No large joined output materialized.
  
OS caches not cleared. Timings include SQL execution and returning bounded
results, exclude CSV ingestion, network transfer, UI/HTTP, full audit and
training. This is low-cardinality generated data and guaranteed many-to-one
join, not arbitrary high-dimensional production workloads. No full 100M
wide scan claim. No benchmark implies arbitrary joins on low specs in seconds.

## Reproduction

Use a fresh disk-backed directory with at least 6 GiB free storage and 2 GiB
available RAM; actual output budget 4 GiB. Install duckdb==2.0.1 in an isolated
Python 3.12 environment. Run:
  
    python wide_bench.py --data-dir ./new-data --physical-rows 1000000
    python wide_join.py --data-dir ./new-data --physical-rows 1000000

Only use wide_join on the freshly generated synthetic benchmark directory
created by wide_bench, not user data. Both scripts retain generated inputs.
Maximum physical row count in script is 2M; no physical 100M attempt. No file
cleanup is done by the scripts; only delete your own generated artifacts.
Original results are in results.jsonl and joins.jsonl; logical-plan.txt is the
optimizer plan (shows projection/filter before aggregation, range scan).


Both runnable scripts now accept `--logical-rows` (default 100M) to
allow a quick CI smoke on 1,000 rows. The original full-size JSONL logs
remain unchanged. The separate [implemented DuckDB adapter](../../studio/DUCKDB.md)
was independently exercised on the regenerated physical 1M × 1,000 files
with a 1M-row unique-key lookup, checked one-to-one join and 100 groups:
see `adapter-1m.jsonl`. This uses a different join shape from the raw
candidate-engine timings above.
