# Datatrusted Studio — local preview

An optional TypeScript workspace for preparing data with **real Datatrusted
checks**. It runs against the Python engine, separately from the Python
library package: installing `datatrusted` does not install Node.js, this UI,
or a web framework.

## Run from a repository checkout

Python 3.12 and Node.js 24 were used for development. From the repository root:

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
python -m pip install -e .
cd studio
npm ci
npm run build
python server.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` from the
repository root. In either case open **http://127.0.0.1:8765/** in your browser.
Use `python server.py --port 8766` to choose a different local port. Stop the
server with Ctrl+C. The app is not deployed publicly.

## Visual workflow canvas

The default local page is now **Flow**, with a recipe palette, draggable
dataset/recipe/output nodes, dependency edges, zoom, compact inspector,
and an execution log. Load the fictional sample graph or import CSVs and
drag them from Assets. Drop a Join or Filter recipe onto the canvas (a
linked output is created), then connect dataset output ports to recipe
input ports by dragging or clicking, or choose the ordered inputs in the
inspector. Move nodes independently of the graph. Configure the key,
relationship or typed filter and click **Run flow**; the existing Python
workspace runs dependencies in order, checks joins before materialization,
and audits every built output. A blocked operation stops downstream work.
Unchanged successful nodes are reused; edits invalidate affected downstream
results, without deleting any original dataset. This preview is an
in-page graph, not a persisted workflow, scheduler, or arbitrary code
runner. It uses the existing bounded CSV engine (not the large-data
Parquet engine); the **Large-data recipes** page remains separate.
**Data explorer** opens the earlier tabular workbench at /workbench.

## First workflow (Data explorer)

1. Click **Load demo** to create fictional orders, customers, and a customer
   table with a deliberately duplicated key. Or choose the file's CSV separator
   (comma by default or semicolon) and click **Import CSV** for a UTF-8 file
   from your computer.
2. Select Orders. Inspect the bounded preview, actual Datatrusted audit,
   missing cells and basic input-check result.
3. Select **Join datasets**, choose Customers as the right side, use
   `customer_id`, *Left*, and *Many → one*. Click **Check join**. The inspection
   shows unmatched and duplicate-key warnings, and a conservative output bound.
   The risky duplicate-key table cannot be joined with this relationship.
4. Run the checked join: the original inputs remain unchanged, the result has
   its own preview, full audit and parent lineage. Choose **Filter rows** and
   select amount > 100. The resulting three rows retain separate lineage and
   before/after audit information.

## Design and scope

- Dataset handles, metadata and maximum 40 preview rows are sent to the UI;
  transformations execute as vectorized pandas operations in Python. Each
  dataset is audited once at creation; re-rendering or fetching a preview does
  not trigger another full audit. Transform and audit timings are measured
  separately. This is a bounded pandas prototype, **not** a hundreds-of-millions
  row engine.
- Joins require explicitly selected one-to-one, one-to-many or many-to-one
  cardinality. The existing `check_join()` reports key risks, ambiguous
  relationships and unmatched rows; null keys and many-to-many matches are
  blocked. A conservative output size bound is checked before materialization,
  and pandas `merge(validate=...)` enforces the declared relationship. Only
  inner and left joins are supported. This intentionally blocks unsafe/large
  joins rather than pretending to support arbitrary SQL.
- Filters distinguish exact signed-integer and approximate floating-point comparisons, boolean/text equality and
  inequality, and explicit null/not-null operators. No eval, shell, raw SQL,
  arbitrary file path or user-defined formula interpreter is exposed. Missing
  values are excluded from ordinary comparisons. Integer filters accept whole decimal
  literals, transport them as strings and compare exact integers within the column
  range. Mixed integer/float join keys and different numeric storage types are
  blocked before match counts; users must normalize the key types first.
- Choose comma or semicolon before CSV import; both parser passes use the same
  explicit selection. No auto-detection or silent reinterpretation. The import
  notice shows the observed column count and advises checking the separator if
  a one-column file was unexpected. Genuine single-column files are valid.
  Semicolon imports are labeled in lineage. Standard CSV parser inference
  applies; inspect dtypes and key semantics before joining. Zero-prefixed digit identifiers are preserved as text;
  empty fields are missing but literal "NA" stays text. Signed 64-bit integer
  literals remain exact even with empty fields. Out-of-range integers and
  mixed numeric columns containing wide integers remain text rather than
  silently rounding. Floating-point columns are approximate. Duplicate raw headers,
  irregular row widths and malformed quoting are rejected. CSV is the only
  import format in this preview.
- `audit()` yields a heuristic score, and the basic `check_input()` validates
  header shape and nonempty input. Neither is a data contract approval or a
  guarantee that a dataset is fit for training, inference, or publication.
- Local single-user process, in-memory only: no hosting, external API, data
  upload to a third party, telemetry or model training. The browser sends
  selected file contents only to its localhost server. Requests are limited,
  same-origin, and the service binds only to loopback; it refuses foreign Host
  and Origin headers. This is not an authenticated multi-user server; do not
  expose externally or use with sensitive production data. Clear the
  workspace or stop the process to discard the app's in-memory state.
- Current hard limits: 4 MB UTF-8 CSV; 100,000 rows; 64 columns; 1 million cells
  per dataset; 16 datasets and 3 million cells in the workspace; up to 4,096
  characters per cell and 200 displayed preview characters. Conservative join
  or filter size checks can block an operation even if its actual output would
  fit. Data is not written to persistent storage.

## Tests and measurements

From `studio/` with the built UI and the installed checkout:

```bash
python -m pip install pytest
python -m pytest tests/test_studio.py
npm run typecheck
npm run test:ui
python benchmark.py
```

The separate Studio preview CI workflow runs the Python tests, TypeScript build and
DOM smoke on relevant changes; it does not require a visual browser. The DOM
smoke test runs the compiled app against the real localhost Python
server through jsdom. Set `STUDIO_PYTHON` to select its Python executable or
`STUDIO_TEST_PORT` to use a different test port. Real-browser smoke uses installed Chrome in the Studio CI workflow at both
desktop and narrow viewport sizes, without a separate browser download. For
a local check with Chrome installed, install `playwright==1.66.1` separately
and run `python tests/browser_smoke.py python chrome` (or pass an explicit
Chromium executable instead of `chrome`). CI captures fictional empty-state
and checked-join screenshots as artifacts. This is a Linux headless test,
not a verified Windows/macOS installation.

A local synthetic run (Linux x86-64, Python 3.12.16, pandas 3.1.2) used 100,000
four-column facts and a 10,000-row two-column dimension. All input/output
audits covered the entire bounded datasets:

| Operation | Measured time (single local run) |
| --- | ---: |
| Generate and audit both inputs | 141.88 ms |
| Join key inspection | 145.85 ms |
| Checked join + output audit (100,000 output rows) | 61.78 ms |
| Filter + output audit (50,000 output rows) | 24.23 ms |
| Retrieve 40-row preview | 0.70 ms |

Timings are not guarantees. They exclude browser rendering and file transfer,
and differ for wider data, longer strings, different hardware and join
relationships. A separate larger-data engine investigation is not part of this
working prototype.

## Staged direction (proposed, not implemented)

- Replace bounded in-memory execution for bigger datasets with an out-of-core
  analytical engine, using measured query/preview latency, cardinality checks,
  storage caps and explicit exact-versus-sampled audit semantics.
- versioned reproducible preparation recipes, safe typed expressions,
  aggregation and pipeline graph editing; durable local history.
- run logs and validation events, optional ML experiments and evaluation,
  live runs, drift monitoring, and agent guardrails. Keep the deterministic
  data gate distinct from advisory advice and any future model leaderboard.

## Optional larger-data Parquet recipes

The CSV workbench remains independent of DuckDB. To try the separate
**Parquet recipes** view connected to the optional engine:

```sh
# From studio/ after building the UI and installing the core checkout
python -m pip install duckdb==2.0.1
python server.py --parquet-demo
```

Open `http://127.0.0.1:8765/parquet`. This generates small fictional
Parquet files in a private temporary directory. Choose the orders and
unique campaign mapping, run the checked recipe and inspect exact
grouped revenue cents. The deliberately duplicated mapping is refused
rather than inflating totals. The precision fixtures contain deliberately
extreme synthetic integer values to prove exact browser display.

To work with your own **trusted local Parquet** files, create a catalog
JSON on the computer running Studio. Paths are relative to the catalog
directory (or explicit absolute local paths); provide each partition
filename rather than a wildcard. Only use non-sensitive data for this
single-user local preview.

```json
{
  "sources": [
    {"id": "orders", "name": "Orders", "files": ["orders-0.parquet", "orders-1.parquet"]},
    {"id": "customers", "name": "Customers", "files": ["customers.parquet"]}
  ]
}
```

```sh
python server.py --parquet-catalog ./catalog.json --parquet-max-rows 200000000
```

By default, every listed file must have the same supported flat schema.
For a raw flat source with unused fields (for example timestamps or a
column added in a later partition), explicitly approve the **exact**
source names and DuckDB types in the local catalog:

```json
{"id":"orders","name":"Orders","files":["orders-0.parquet","orders-1.parquet"],
 "projection":[{"name":"campaign_id","dtype":"BIGINT"},
               {"name":"amount_cents","dtype":"BIGINT"}]}
```

Every selected field must exist with that exact logical type in every file.
The engine reads only approved columns in the listed order, and never
fills absent fields, coerces types or enables blanket union-by-name.
Unselected flat fields may vary; nested schemas, invalid/duplicate names,
and existing file/row/column bounds remain refused. The browser labels the
source “approved columns” and only lists that schema. Input-column counts
for this mode describe the approved source, not all physical file columns.
This is catalog-local policy, not a portable binding in the saved recipe;
keep the catalog alongside your local recipe templates.

The browser chooses catalog **IDs** only. It cannot pass a filesystem
path, discover files, run arbitrary SQL, or access external sources.
Choose exact shared join keys, projected columns, expected cardinality,
and optional group and integer sum fields.
Choose source columns by searching their exact names or types. Projection
choices preserve their selected order; groups and sums come from projected
columns, and shared join keys must be selected on both sides with the same
exact eligible type. Source changes retain selected names and block the run
if a field becomes unavailable or incompatible. Refresh source schemas to
recheck the local configured roster. Schema inspection uses Parquet
registration metadata and does not replace execution-time validation.
Commas, surrounding spaces and Unicode names round-trip unchanged.

**Filter inputs before matching** adds an explicit version-3 recipe.
Choose at most one typed predicate per input, then run the existing
version-1 group/count/sum or version-2 difference recipe. This is a
pre-match filter, not a post-join WHERE: filtering the right input of a
left join keeps eligible left records whose matching right records were
excluded, with NULL right payloads. Ordinary comparisons exclude SQL
NULL; explicit `is_null` and `not_null` are separate. Integer comparison
values are saved as exact decimal strings, text is exact, single-line and case
sensitive (blank means empty string), booleans use JSON true/false, and floats only support NULL
checks. Each saved predicate binds a side, exact source name and dtype.
The engine refuses a missing/retyped filter field and validates again
when executing. A filter-only field need not be projected into output.

The version-3 wrapper contains the untouched v1 or v2 definition and
1–2 explicit input filters, stored in left-then-right order. For example, filtering the demo campaign
mapping before a left match:

```json
{"version":3,"kind":"filter_inputs_then_join",
 "recipe":{"version":1,"kind":"join_aggregate",
   "left_columns":["campaign_id","amount_cents"],"right_columns":["campaign_id","region"],
   "keys":["campaign_id"],"how":"left","cardinality":"many_to_one",
   "group_by":["region"],"sum_column":"amount_cents","max_groups":100},
 "filters":[{"side":"right","column":"region","dtype":"VARCHAR","operator":"eq","value":"North"}]}
```

Run evidence reports raw and eligible rows separately; join checks refer
to eligible inputs and row counts are joined rows, not distinct business
entities. The raw registration cap still applies (default 200M rows and
128 explicit files per source), even when a filter selects very few rows.
Use non-overlapping input partitions for additive totals: physical-file
identity checks refuse repeated references to the same file, not copies
or overlapping snapshots. Results are exact over the supplied roster,
not proof of source completeness or unique business records.
The preview is captured from original left input before filtering; only
the aggregate reflects eligible joined records. Saved/executed recipes
can contain sensitive filter values; run summaries include counts only,
never filter field names or comparison values. The explicit range
partition runner still accepts only v1. No post-join filter or arbitrary
expression is supported.

**Try fictional profit formula** loads a version-2 join/difference recipe.
Choose same-unit integer fields (e.g. revenue and cost in cents) from the
left and right projections, excluding right join keys. The single operation
is left minus right per joined row, then exact grouped sum. Both operands
are converted to HUGEINT before subtraction. Unknown operands (including
unmatched right rows) remain NULL; each group displays joined row count
and contributing row count, so a partial total cannot be mistaken for a
complete one. Zero contributors produces NULL, distinct from true zero.
This is a bounded grouped result, not a materialized derived dataset.
No arbitrary expressions, automatic unit inference, division or formula
chains. Existing version-1 recipes keep their count/sum behavior (which
ignores NULL inputs and does not report contribution coverage).

Save or load a version-1, version-2 or version-3 recipe JSON using
**Save recipe template** and **Load recipe JSON**. A recipe contains
structured choices, not file paths or bindings. On a local catalog's
first use, or after loading any template, review the ordered left/right
sources (display names and catalog IDs) next to Run and click
**Confirm these sources**. Changing either source or loading another
template clears that confirmation, even when the schemas are compatible.
The built-in prepared demo can run immediately. Confirmation is local to
the page, not proof of source identity or permission to access a file;
the engine still verifies the configured files at execution.

Run history distinguishes the selected attempt from the displayed
successful result. A blocked recipe never replaces an earlier verified
table. **Download selected run summary** and **Download displayed result
summary** export count-only JSON for their respective completed run IDs.
The summary has an independent schema version, opaque ID, UTC creation/
start/completion timestamps, outcome, engine version/budget, measured
timings, and (on success) bounded input/projected/joined counts, join check
counts and group count/formula coverage. A blocked or failed run contains
no published result evidence. There are no source labels, catalog IDs,
file paths, column names, group values, aggregate values, preview cells,
or free-text errors in the summary. Counts/times may still be sensitive;
review before sharing. **Save selected/displayed executed recipe
(local)** separately exports the exact recipe held for that attempt.
Unlike a summary, that recipe includes potentially sensitive field names;
it excludes catalog bindings and file paths. The template action always
saves the current editable form, not the earlier run. Each export refuses
a missing/evicted or unfinished run rather than silently choosing another.
Downloads are user-owned local artifacts; the history remains in memory
only. This is neither a signed audit nor proof of source identity or
replay reproducibility, and does not scan or hash source contents.

One background worker owns a fresh DuckDB engine per run. Submit returns
a run ID promptly; polling shows actual registration, checked-recipe and
capture phases. A second run is refused while active (CSV workspace
mutations also wait). No estimated progress percentages or cancellation
are implemented. The default resource budget is two threads, 512 MB
DuckDB buffer limit and 1 GB private spill cap; these are engine settings,
not a hard process memory cap. A configured row ceiling of up to 1B can
be chosen explicitly, but arbitrary large queries may still fail resource
checks. Normal checked join/aggregation only; the explicit range-partition
runner remains a Python API, not an automatic partition planner or a
browser feature.

Successful runs capture the bounded typed aggregate and unordered left
input preview during execution and close the engine. Wide integer keys
and sums stay decimal strings across JSON and Chrome; genuine nulls and
non-finite floats display differently. A failed or blocked attempt does
not overwrite a retained earlier successful result. Old history is evicted at the cap. Registration, actual checked
recipe and capture timings are separate. Local history retains at most
12 runs and a 1 MB result cap per run, only until process exit. No full
joined data, persisted output, scheduler, full data audit or ML training
is implemented in this view. Graceful shutdown waits for any in-flight
worker. The generated and physical benchmark results in
[DUCKDB.md](DUCKDB.md) describe particular projected workloads, not an
arbitrary high-dimensional browser SLA.

### Actual Studio HTTP benchmark (29 Dec 2026)

On the Linux cloud Xeon Platinum 8573C host (9 reported logical CPUs,
9.7 GiB RAM), a synthetic physical 100M-row, four-integer-column fact
Parquet (312.66 MB) and a 100k-row unique dimension were registered from
a locally configured catalog and executed through the actual HTTP
worker. Both used exact checked many-to-one joins and integer group sums;
all 100 groups matched independent arithmetic.

- HTTP submit returned in **0.0038 s**.
- HTTP submit-to-verified-result including polling: **1.9089 s** (37 polls).
- Worker registration 35.63 ms; checked recipe 1,797.67 ms; capture 9.99 ms.
- Peak combined Python process RSS 152.1 MiB (includes generation and server).
  Two engine threads, 512 MB DuckDB buffer limit and 1 GB spill limit.
- Separate source generation 7.2028 s, excluded from HTTP timing.

No full joined output or 1,000-column scan/materialization, no browser
rendering timing and no cold-cache or low-spec hardware claim. This is a
single measured synthetic local-file run, not a performance guarantee.
See [exact JSON log](../benchmarks/columnar/studio-http-100m.jsonl).

Reproduce with the optional DuckDB dependency and core package
installed. The directory must not already exist; at least 4 GiB disk
free. The script uses only generated data and retains its files:

```sh
cd studio
python benchmark_parquet_http.py --data-dir ./new-http-run --rows 100000
python benchmark_parquet_http.py --data-dir ./new-http-100m --rows 100000000
```

The 100K HTTP benchmark is a small synthetic first-use check (requires
512 MiB free on the generated-fixture volume; larger trials require 4 GiB).
The benchmark retains its generated inputs. Reported RSS refers to the
combined benchmark process including generation, not the engine buffer
or the total machine. Linux `ru_maxrss` is KiB; Darwin reports bytes.
Unverified collectors (including Windows) report null RSS, not an
estimate. The small Windows benchmark runs from the extracted reviewer
archive in CI; prior measured timings remain Linux observations.
The version-2 formula path is also benchmarked through the actual HTTP
worker: 100M physical rows × four integer columns, 100k-row dimension,
2 threads / 512 MB buffer, exact per-row difference and contributing count
in the same grouped aggregate. All 100 group totals and contributor counts
match independent arithmetic, including deliberately missing amount values.
On the same reported cloud CPU/RAM configuration, submit-to-result was
**2.45 s**, registration 43.64 ms, checked recipe 2,330.77 ms, capture
12.9 ms; peak process RSS 152.6 MiB including generation. Physical input
generation 9.4967 s excluded. The benchmark is narrow synthetic Parquet,
not a full-width scan or output materialization, and not a browser or
low-spec laptop timing. [Measured log](../benchmarks/columnar/studio-formula-http-100m.jsonl).

```sh
cd studio
python benchmark_parquet_http.py --data-dir ./new-formula-100m --rows 100000000 --difference
```

### Public-data acceptance example: NYC TLC pickup zones

The [NYC TLC public trip data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
includes monthly trip Parquet and an official zone lookup. This example
counts records in the fixed January 2024 Yellow Taxi **file**, not trips
validated to have occurred during January. TLC does not guarantee source
accuracy; a successful join checks data shape and key relationships, not
the accuracy of the original trip records.

Download [the January 2024 Parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet)
and [the zone lookup CSV](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
to a directory of your choice. The benchmark requires optional PyArrow
only for the independent reference and preparation; it is not a Datatrusted
core dependency. No external data download takes place inside Studio or CI.

```sh
cd studio
python -m pip install 'duckdb==2.0.1' 'pyarrow==27.0.0'
python benchmark_taxi_http.py \
  --trips ./yellow_tripdata_2024-01.parquet \
  --zones ./taxi_zone_lookup.csv \
  --data-dir ./new-taxi-trial
```

This records the original strict-registration trial: the raw
19-column source includes timestamp fields, so default whole-schema
registration rejects it. Also,
`PULocationID` and `LocationID` are differently named keys. The example
explicitly prepares a single integer pickup-key Parquet with the name
`zone_id` and a separate two-column zone lookup with the same int32 key
and literal borough text. No float arithmetic or zero-filling. The
directory retains the two prepared inputs, a duplicate lookup control,
a catalog and a version-1 recipe; users can inspect and reuse those.
To open it in the visual workspace after the benchmark:

```sh
python server.py --parquet-catalog ./new-taxi-trial/catalog.json
```

Visit the local Parquet workspace, choose **TLC pickup keys** and
**Official zone lookup**, and load `new-taxi-trial/recipe.json`.
Running the **Duplicate zone control** instead must be blocked.

Measured on December 29, 2026 using the same reported cloud Xeon 8573C
host, 2 DuckDB threads and 512 MB buffer (not a process cap):

- Source file: 2,964,624 records, 19 columns, 49,961,641 bytes. Lookup:
  265 rows, 12,331 bytes. Both SHA-256 digests and source types are in
  the [measured log](../benchmarks/columnar/nyc-tlc-2024-01-http.jsonl).
- Independent Arrow batches + Python dictionary/Counter reference:
  1.04616 s. Preparation: 0.2273 s; prepared pickup key file
  2,134,536 bytes, lookup 1,661 bytes. Download and SHA hashing timings
  not measured and not included in the HTTP benchmark.
- Real checked left many-to-one recipe, **0.4652 s** HTTP submit-to-result
  (0.275 s checked recipe time); all 2,964,624 input rows matched exactly,
  with zero unmatched pickup rows and five unused lookup rows.
- The eight output groups match the independent reference. Counts include
  2,646,948 Manhattan, 273,128 Queens, 25,258 Brooklyn, 6,905 Bronx,
  295 EWR, 72 Staten Island, **10,360 Unknown** and **1,658 N/A**.
  Literal `Unknown` and `N/A` are actual lookup labels, not join failures.
- Duplicate-zone control was blocked in 0.13988 s; prior result
  unchanged. Peak process RSS 199.4 MiB includes reference, preparation
  and server. This is a projected prepared public-data trial, not a
  direct unmodified raw-file join, browser rendering test, full-table
  audit, cold-cache result, or low-spec laptop performance guarantee.

The test suite additionally uses tiny local Parquet/CSV fixtures to
prove that a genuine unmatched key is grouped separately from literal
`Unknown` and `N/A` labels. No upstream datasets are committed.


### Draft reviewer ZIP (no Node at runtime)

The core PyPI wheel does not include Studio. A developer can build a
separate local review bundle from the exact checked-out Git revision:

```sh
python studio/build_review_bundle.py --output ./datatrusted-studio-review.zip
```

The builder requires Node/npm (build only). It uses the tracked source
from `git archive HEAD`, builds TypeScript in a fresh temporary extraction,
and packages those sources plus the five matching static assets, license,
pinned review requirements, quickstart and SHA-256 manifest. No local
changes, user files, data binaries, virtual environments, node_modules or
Git metadata are included. The source manifest is informational, not a
signature. CI rehearses an extracted ZIP in a fresh Python 3.12 virtual
environment with node/npm absent from PATH, including the actual local
server CLI, checked and blocked joins, formula coverage, and run exports.
The Linux workflow also runs installed Chrome tests from the unpacked
bundle. Windows uses the same HTTP rehearsal; macOS has not been
verified. See CI results for the particular revision.

This is a private **draft reviewer build**, not a release or an installer
published to PyPI. It requires Python and package downloads. The
repository's normal development setup remains unchanged.

### Direct raw-file projection across a schema addition

With the explicit catalog projection above, raw flat files no longer
need an intermediate pickup-key file. Tested against the fixed January
[2024](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet)
and [2025](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet)
Yellow Taxi files and the same official lookup. The pinned file footers
have 19 and 20 columns respectively; 2025 adds the unselected
`cbd_congestion_fee` DOUBLE. Both declare `PULocationID` int32.
The strict mode still rejects this raw source. Explicit approval of the
single INTEGER pickup key accepts both files without rewriting them.
The lookup alone is prepared with the matching key name/type.

The actual checked Studio HTTP worker matched **6,439,850 records**
with no unmatched pickup keys, and all eight borough counts matched an
independent Arrow/Python reference. Submit-to-result was **0.322 s**
on the cloud Linux host (2 threads, 512 MB engine buffer, 1 GB configured
spill allowance; registration 27.56 ms, recipe 193.22 ms). This reads only
the selected key, not all stored fields; download, lookup preparation and
reference are excluded, and no cold-cache or laptop result is claimed.
The records are counted by file, not validated trip date; no fee or
revenue totals were inferred.

Reproduce on Linux using the previously described optional dependencies:

```sh
cd studio
python benchmark_taxi_projection_http.py \
  --trips ./yellow_tripdata_2024-01.parquet ./yellow_tripdata_2025-01.parquet \
  --zones ./taxi_zone_lookup.csv --data-dir ./new-taxi-projected-trial
```

[Measured log, source hashes and exact footer schemas](../benchmarks/columnar/nyc-tlc-2024-2025-projected-http.jsonl).

### Pre-match filter on compact and fragmented Parquet

The same synthetic 1.2M four-column input was stored in one ZSTD Parquet
file (10 row groups) and 24 ZSTD Parquet files (24 row groups). An approved
source projection retains the filter-only window field; the v3 recipe
selects window 23 before matching a unique, eight-row lookup. Both
layouts match 50,000 eligible rows and all eight exact integer groups
(6,250 rows per group, total sum 24,975,000).

On the cloud Linux host after generation, one observed HTTP run per
layout: compact **0.117 s** (registration 13.66 ms, recipe 17.78 ms);
fragmented **0.161 s** (registration 77.92 ms, recipe 38.10 ms).
Two threads/512 MB configured engine buffer and 1 GB spill allowance.
Synthetic, narrow, selected-column inputs; generation excluded, not a
cold-cache or laptop benchmark. Different file/row-group layouts can
change timing; this comparison does not establish predicate pushdown.
The script retains generated inputs in a new directory.

```sh
cd studio
python benchmark_filter_http.py --data-dir ./new-filter-layout
```

[Measured log](../benchmarks/columnar/studio-filter-layout-http.jsonl).

### Resource exhaustion and disk spill rehearsal

The ordinary Studio worker retains its 2-thread / 512 MB engine buffer /
1 GB spill settings. The synthetic-only rehearsal substitutes a 128 MB
engine buffer and a 256 MB scratch limit, using two independent physical
Parquet files with 3M shuffled unique keys per side. It verifies all eight
exact grouped sums and counts and checks that the actual worker spills,
then repeats the same join with **zero** permitted scratch and verifies
a typed DuckDB resource failure, no published result, the earlier result
still intact, and a subsequent small join succeeding. Each worker's
private scratch directory is removed on close. An engine resource
exception now gives a safe memory/temporary-storage budget message,
not raw engine exception text or paths; unrelated query errors remain
generic.

Observed on the cloud Linux machine, DuckDB 2.0.1: **3M exact matches**,
peak observed per-query temp footprint 55,476,224 bytes (52.9 MiB),
peak buffer-manager metric 128,250,654 bytes, with a 256 MB configured
test scratch limit. No spill allowed: failed and published no result;
later 100-row run succeeded with zero observed spill. Selective profiling
was enabled, so timings in the log include that instrumentation.
The max observed per-query metric is not the sum of every query or
whole-process RSS. The actual scratch-volume free space is checked in
this rehearsal, not inferred from the generated-data path. Successful
query metrics only; no failure peak measurement, raw profile, source
path, or query is retained. This is a constrained engine test, not a
128 MB process-memory or physical low-end laptop guarantee.

```sh
cd studio
python benchmark_spill_http.py --data-dir ./new-spill-trial
```

[Measured log](../benchmarks/columnar/studio-spill-http.jsonl).

### Large-data Flow canvas

Launch with `--parquet-demo` (fictional sources) or the local Parquet catalog option.
The Flow asset palette then includes configured Parquet sources and **Checked join + group**.
Drag two distinct sources into the canvas, connect the ordered left/right ports,
inspect their schemas, select an exact shared key, join cardinality, and an optional
group field, then Run flow. This executes the guarded DuckDB worker and displays an
exact count per group, unmatched counts, run identity, timing, and a count-only
summary. The terminal Grouped result has no output port: it is a captured aggregate,
not a materialized joined dataset. No CSV/Parquet mixing or downstream row filters
are supported on this path. For more advanced projected recipes, filters and formulas,
use Large-data recipes. The CSV Join → Filter lane remains available; graph state is
only in the current page. An unconfirmed submission is not silently retried.
