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

## First workflow

1. Click **Load demo** to create fictional orders, customers, and a customer
   table with a deliberately duplicated key. Or choose a UTF-8 comma-delimited
   CSV file from your computer.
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
- Standard CSV parser inference applies; inspect dtypes and key semantics
  before joining. Zero-prefixed digit identifiers are preserved as text;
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
