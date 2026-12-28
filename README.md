# datatrusted

**A trust layer for tabular data.**

`datatrusted` helps analysts, data scientists, and ML engineers answer one question before training a model or running an analysis:

> **Can I trust this dataset?**

It audits a pandas DataFrame in one function call and returns a structured report with a trust score, plain-language warnings, and per-check details — then lets you export the whole thing to Markdown or HTML.

---

## Try the released package: one table, two source outcomes

A reporting agent receives two rows from its audio feed and none from its
web feed. Was the web feed successfully empty, or did it time out? Those
two cases can have identical rows but should not trigger the same action.

Try this in a clean Python environment; no repository clone, AI SDK, API
key, or external data source is needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install datatrusted==0.2.0
```

On Windows, activate with `.venv\Scripts\activate` in Command Prompt or
`.venv\Scripts\Activate.ps1` in PowerShell.

Save the following as `demo.py` and run `python demo.py`.

```python
from importlib.metadata import version
import pandas as pd
from datatrusted import SourceReceipt, Validator, check_input, check_sources

assert version("datatrusted") == "0.2.0"

rows = pd.DataFrame({"record_id": [1, 2], "source": ["audio", "audio"]})
last_good = None

for run, web_rows in (("web-empty", 0), ("web-timeout", None)):
    receipts = (
        SourceReceipt("audio", run, 2),
        SourceReceipt("web", run, web_rows),
    )
    sources = check_sources(
        rows, expected_sources=("audio", "web"), receipts=receipts, run_id=run
    )
    schema = check_input(
        rows, required_columns=("record_id",),
        validator=Validator().unique("record_id"),
    )
    accepted = sources.passed and schema.passed
    if accepted:
        last_good = (run, rows.copy())   # In-memory example, not durable storage.
    codes = [issue.code for issue in (*sources.issues, *schema.issues)]
    print(run, accepted, last_good[0] if last_good else None, codes)
```

Expected output:

```text
web-empty True web-empty []
web-timeout False web-empty ['source_fetch_failed']
```

Only a verified refresh replaces the previous good snapshot. The retained
run is **not current** after a failed refresh; label its age and scope if
you display it. Receipts are supplied by the trusted loader, not inferred
from the rows. See [source receipt checks](#check-that-every-source-actually-responded)
for the full contract and limitations.

## Before your AI agent reads a table

**A batch can pass every row check and still be missing a source.** In the example
below, an agent expects five feeds. The table looks valid, but the web feed is
missing. Gate the data before handing it to the agent.

```python
from datatrusted import Validator, check_input

gate = check_input(
    candidate,
    required_columns=["episode_id", "downloads"],
    expected_values={"source": ["audio", "editorial", "marketing", "partnerships", "web"]},
    validator=Validator().unique("episode_id").not_null("downloads").non_negative("downloads"),
)
if not gate.passed:
    print(gate.to_dict())  # Route to your retry or review path. Keep the last good batch.
else:
    # Only now hand candidate to your agent or publish it.
    pass
```

This example assumes one row per episode and that the loader already supplies
integer download counts. `non_negative` checks for negative numbers; it does not
reject placeholder text, infinity, or fractions. Validate raw counts before
passing them to this example. If rows are split by date or country, check the
full row key rather than requiring a globally unique `episode_id`.

The gate runs locally without a model or API key. Its JSON-ready result carries
stable issue codes, not sampled row values. It only checks the requirements you
supply; it cannot infer expected sources or verify the underlying facts. Review
column names and expected IDs before passing even this result to a hosted model.

This example requires every feed to contribute a row. If a feed can validly
return zero rows, use [source receipts](#check-that-every-source-actually-responded)
instead of `expected_values={"source": ...}`. Keep `check_input` for schema
and row rules, and set `min_rows=0` only if a wholly empty batch is allowed.

Try the complete, partial, and true-zero cases with synthetic data. From a
checkout with the library installed, run `python examples/agent_input_gate.py`.
The partial batch is blocked with `missing_expected_values` and the last good
batch remains available; the complete all-zero batch passes. The demo also
writes HTML audit reports locally for inspection. The gate verdict and the
audit report are separate: row-level audits do not infer source coverage.

### Guard an OpenAI Agents SDK function tool

The optional [offline example](https://github.com/AhmadSuweiti/datatrusted/blob/8c9977a37d1b4473e6c4844fc8c13ace2af6ac84/examples/openai_agents_guard.py) runs the actual
SDK tool dispatcher with a scripted model. A completed web fetch with zero
rows allows the reporting tool to run; the identical table with a timed-out
web fetch does not. Stale receipts and invalid schema also block the tool,
including on repeated calls.

For the v0.2.0 PyPI release, create a clean Python 3.12 environment and install:

```bash
python3.12 -m venv .venv-agents
source .venv-agents/bin/activate
python -m pip install "datatrusted==0.2.0" "openai-agents==0.30.0"
```

Save the linked matching example as `openai_agents_guard.py`, then run
`python openai_agents_guard.py`. If developing from a current source checkout
instead, use the checkout's version of the example and install from that checkout:

```bash
python3.12 -m venv .venv-agents
source .venv-agents/bin/activate
python -m pip install . "openai-agents==0.30.0"
python examples/openai_agents_guard.py
```

On Windows, activate with `.venv-agents\Scripts\activate` (Command Prompt)
or `.venv-agents\Scripts\Activate.ps1` (PowerShell). The SDK is optional:
Datatrusted itself does not require it. Earlier PyPI releases lack source receipts. No API key is needed;
the example disables tracing and asserts that it makes no socket connections.
This tests dispatch behavior, not a hosted model's response quality.

In a real application, the trusted loader must own the expected roster, run ID,
terminal receipts, and snapshot. Evaluate the schema and receipts against the
same private snapshot the guarded tool reads, and make sure the agent has no
alternate path to the raw records. A rejected tool returns a fixed message,
not the dataset or receipt details. Guardrails on one function do not protect
other tools, attest to source authenticity, or provide authorization; enforce
those controls separately. If using a last-good snapshot, label its age and
scope rather than silently presenting it as current.

### Optional: suggest what to inspect when a data check fails

The development checkout includes a small optional local `DecisionModel`
(not in PyPI v0.2.0). It compares issue codes with hand-labeled examples
using Jaccard similarity; it is not a generative model, a probability estimate,
or a validated production classifier.

```python
from datatrusted import DecisionModel

# Define contract, batch, receipts and run_id as in the data contract example below.
result = contract.check(batch, receipts=receipts, run_id=run_id)
recommendation = DecisionModel().recommend(result, retries_remaining=1)
print(recommendation.to_dict())  # Local diagnostic only
```

It accepts an `InputCheck`, `SourceCheck`, or `ContractCheck`. Recommendations
are separate from the deterministic gate. A passing check needs no action;
failed or unfamiliar patterns may require schema inspection or data review.
Retry suggestions require a caller-provided retry budget and coverage-only
issues. For `source_fetch_failed`, also pass `transient_fetch_failure=True`
only if the trusted loader has established that the failures are retryable.
Never enable retry just because a table is missing a source. The model cannot
execute a retry or publish a snapshot, and a recommendation never overrides
a rejected gate. The issue codes are intended for local diagnostics; review
the fields before sharing any recommendation.

Supply confirmed team-specific examples instead of the hand-labeled starter
examples when appropriate:

```python
from datatrusted import DecisionExample, DecisionModel

model = DecisionModel([
    DecisionExample(("missing_expected_values",), "review_data"),
    DecisionExample(("missing_column",), "inspect_schema"),
])
```

## Why datatrusted?

Most data quality bugs surface late — after a model is in production, or after an analysis has been shared. The root causes are almost always things that could have been caught early:

- A column that looks numeric but is stored as strings
- A join key with silent duplicates that inflated row counts
- A target column with 40 % missing labels, unnoticed
- A "feature" that's actually the outcome encoded post-event
- A test set drawn from a different distribution than train

`datatrusted` makes these checks fast, consistent, and automated. It is not a dashboard, a data catalog, or a monitoring system. It is a library you call before you do anything else with a dataset.

---

## Features

| Feature | What it provides |
|---|---|
| **Schema / types** | Numeric data stored as strings, unparsed datetime columns, constant columns, high-cardinality object columns |
| **Missing values** | Per-column counts and percentages, configurable threshold flagging |
| **Duplicates** | Full-row duplicates, duplicate values in ID / key columns |
| **Outliers** | IQR-based outlier counts per numeric column (no auto-removal) |
| **Target analysis** | Missing labels, class imbalance, cardinality warnings |
| **Leakage hints** | Suspicious column names, near-perfect target correlation, near-unique key columns |
| **Train/test drift** | Numeric mean shift, categorical TVD, missing / unseen categories |
| **Join integrity** | Duplicate join keys, unmatched keys, many-to-many detection |
| **Rule validation** | Not-null, unique, numeric range, non-negative, date not in future, allowed values |
| **Audit trust score** | A heuristic 0–100 score for `audit()` findings, with transparent penalties; not a refresh verdict |
| **HTML & Markdown reports** | Export an `AuditReport` with per-check findings |
| **Agent input gate** (`check_input`) | Pass/fail against configured required columns, row count, expected values, and validation rules; also rejects ambiguous headers |
| **Source receipt checks** (`check_sources`) | Distinguishes successful empty responses from failed fetches; detects missing, duplicate or stale receipts and row-count mismatches |
| **AI agent integration** | Tested optional OpenAI Agents SDK example refuses reporting-tool calls when the refresh fails validation |
| **Reusable data contracts** (development checkout) | Immutable source roster and table policy for repeated refreshes |
| **Advisory decision model** (development checkout) | Local example-based triage of validation failures; never overrides a gate |
| **Freshness check** (development checkout) | Rejects missing, invalid, future or too-old trustworthy timestamp metadata |
| **Minimal validation event** (development checkout) | Combined verdict and allowlisted issue codes, without dataset identifiers or row counts |

---

## Installation

```bash
pip install datatrusted
```

Or install from source:

```bash
git clone https://github.com/AhmadSuweiti/datatrusted
cd datatrusted
pip install -e ".[dev]"
```

**Requirements:** Python ≥ 3.9, pandas ≥ 1.5, numpy ≥ 1.23. No other hard dependencies.

---

If your environment pins pandas 1.5.x, also pin `numpy<2`. That pandas series
cannot import with NumPy 2 even when `pip check` reports no conflicts.

## Quickstart

### Full dataset audit

```python
import pandas as pd
from datatrusted import audit

df = pd.read_csv("customers.csv")

report = audit(
    df,
    target="churn",
    id_columns=["customer_id"],
    missing_threshold=0.05,
)

print(report.score)    # e.g. 71
print(report.summary)  # plain-text paragraph

# Export
report.to_html("audit_report.html")
report.to_markdown("audit_report.md")
```

### Custom validation rules

```python
from datatrusted import Validator, audit

validator = (
    Validator()
    .not_null("email")
    .unique("customer_id")
    .in_range("age", 0, 120)
    .non_negative("revenue")
    .date_not_in_future("signup_date")
    .allowed_values("status", ["active", "inactive", "pending"])
)

report = audit(df, validator=validator)

if not report.validation_result.is_valid:
    for v in report.validation_result.violations:
        print(f"[{v.rule}] {v.column}: {v.description}")
```

The future-date rule compares against the clock at validation time. It ignores
actual nulls (pair it with `not_null` when required), but rejects non-null values
that cannot be parsed together as dates, including mixed timezone offsets.
An unparseable column returns a validation failure without a known bad-row count.
Normalize date formats and explicitly resolve timezones upstream; naive dates
are compared with local wall time. For reproducible historical replays, use a
custom `Rule` with a fixed, caller-supplied cutoff. The input gate is deterministic
only when the supplied validation rules are deterministic.

### Train / test drift

```python
from datatrusted import compare_splits

drift = compare_splits(train_df, test_df, target="label")

print(f"Drifted columns: {drift.drifted_columns}")

for d in drift.numeric_drifts:
    if d.drift_detected:
        print(f"  {d.column}: {d.description}")

for d in drift.categorical_drifts:
    if d.missing_in_test:
        print(f"  {d.column}: categories absent in test — {d.missing_in_test}")
```

### Join integrity

```python
from datatrusted import check_join

report = check_join(orders_df, customers_df, on="customer_id")

for warning in report.warnings:
    print(warning)

# e.g.:
# Left DataFrame has 142 row(s) with duplicate join key values on ['customer_id'].
# 38 row(s) in the left DataFrame have no matching key in the right DataFrame.
```

---

## Example output

```
Trust Score: 74/100

Dataset: 12,430 rows × 18 columns. Trust score: 74/100.
Missing values: 3 column(s) exceed the 5.0% threshold.
Duplicates: 47 full-row duplicate(s) (0.4%).
Schema: 2 issue(s) found (e.g. numeric-as-string, unparsed datetimes).
Target 'churn': 3.1% missing labels. Class imbalance ratio 8.2x.
[Leakage hint] Column 'outcome' has a name that may indicate it encodes the outcome.
```

**Warnings (excerpt):**
- Column `'contract_end_date'` is `12.3%` missing.
- Column `'revenue_str'` has dtype object but its values look numeric.
- Column `'outcome'` has a name that may indicate it encodes the outcome.
- Column `'churn'` has `385` null value(s) (`3.1%` missing labels).
- Column `'age'` has `214` outlier(s) (`1.7%`) outside `[-22.3, 103.7]`.

---

## API reference

### `audit(df, *, target, id_columns, datetime_columns, missing_threshold, validator, check_leakage) → AuditReport`

Runs all checks and returns an `AuditReport`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `df` | `DataFrame` | — | Dataset to audit |
| `target` | `str` | `None` | Target/label column name |
| `id_columns` | `list[str]` | `None` | Columns that should be unique identifiers |
| `datetime_columns` | `list[str]` | `None` | Columns the caller knows are datetimes |
| `missing_threshold` | `float` | `0.05` | Flag columns above this missing fraction |
| `validator` | `Validator` | `None` | Pre-configured validation rules to run |
| `check_leakage` | `bool` | `True` | Whether to run heuristic leakage checks |

### `AuditReport`

| Attribute / Method | Description |
|---|---|
| `.score` | Trust score 0–100 |
| `.summary` | Plain-text one-paragraph summary |
| `.warnings` | `list[str]` of human-readable issues |
| `.to_dict()` | JSON-serialisable dict |
| `.to_markdown(path=None)` | Markdown string, optionally written to file |
| `.to_html(path=None)` | Self-contained HTML string, optionally written to file |
| `.shape` | `(rows, cols)` of the audited DataFrame |
| `.schema_report` | `SchemaReport` with dtype map and issues |
| `.missing_info` | `MissingInfo` with per-column missing stats |
| `.duplicate_info` | `DuplicateInfo` |
| `.outlier_infos` | `list[OutlierInfo]` |
| `.target_info` | `TargetInfo` or `None` |
| `.leakage_hints` | `list[LeakageHint]` |
| `.validation_result` | `ValidationResult` or `None` |

### `check_input(df, *, required_columns, expected_values, min_rows, validator) → InputCheck`

Checks required columns, minimum row count, expected source values, and optional
validation rules. Use `.passed` to gate input and `.to_dict()` for the structured result.
The gate requires flat column headers. A pandas column MultiIndex is blocked
with `hierarchical_column_names`; normalize it to unique labels first.

For CSV exports, [pandas can rename duplicate inferred headers](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)
(for example, two `downloads` columns become `downloads` and `downloads.1`).
The resulting DataFrame no longer reveals the raw duplicate, and a literal
`downloads.1` header may be valid. Check the original header before parsing,
using the loader's actual encoding, CSV dialect, and header-row convention.
Check for collisions again if you normalize names, and parse the same captured
CSV rather than fetching it again.

Use a list or tuple for each `expected_values` entry when checking repeated
refreshes. Empty entries (including consumed iterators) raise an error; omit an
entry if you do not want coverage checked for that column.

### Check that every source actually responded

A source can succeed with zero rows. To distinguish that from a timeout, call
`check_sources` on the raw, source-labeled batch before checking its schema or
letting an agent use it. Record one `SourceReceipt(source, run_id, rows)` per
source at the loader: `rows=0` for a successful empty response, `rows=None` for
a failure. Use a fresh run ID for each batch and pass only the terminal outcome
after retries. Do not derive receipts from the batch you are checking.
Record success only after validating the response shape, requested interval,
and all required pages. A missing response field or failed later page is not
an empty success. The run ID identifies this fetch; it does not validate the
data's reporting interval.

Set `expected_sources` from a configured roster or a separately verified,
complete catalog. A list built from the fetched rows or a partial discovery
response cannot reveal sources that were skipped.

```python
from datatrusted import SourceReceipt, check_input, check_sources

coverage = check_sources(
    batch,  # pandas DataFrame with a loader-assigned "source" column
    expected_sources=("audio", "web"),
    receipts=receipts,  # e.g. [SourceReceipt("audio", run_id, 2), SourceReceipt("web", run_id, 0)]
    run_id=run_id,
)
table = check_input(batch, required_columns=("record_id",))
if coverage.passed and table.passed:
    latest_accepted = batch
```

[Try the pinned preview in Colab](https://colab.research.google.com/github/AhmadSuweiti/datatrusted/blob/7e2568a762b838ec20f06931302e3ec3b1a205b5/examples/source_receipts.ipynb) if you want to run the demo without cloning the repository. Choose **Runtime → Run all**. A Google sign-in may be required to start the runtime; the notebook uses only synthetic data.

| Web fetch | Batch accepted? | Last accepted run |
| --- | --- | --- |
| Succeeded with zero rows | Yes | `web-empty` |
| Timed out | No | `web-empty` |

Run `python examples/source_receipts.py` from a source checkout with datatrusted
installed from that checkout. The same rows pass when the web fetch succeeds
with zero rows and fail when it times out. No network or API key is required
to run the example. The check compares metadata against the payload; it does
not authenticate sources or store snapshots.

For a whole-table Airtable refresh, even an ordinary final page can be the
result of a `maxRecords` cap or a view/filter rather than full coverage.
See the [offline Airtable-shaped recipe](https://github.com/AhmadSuweiti/datatrusted/blob/9633bb437f6a12add15e24bb9818e8d8d241046e/examples/airtable_scope.py):
`python examples/airtable_scope.py` checks the request's intended table and
field projection before trusting a receipt, preserves a verified optional
blank as null (not zero), and retains the previous snapshot on failure.
Verify actual field access as well as schema, and use a distinct snapshot for
intentionally filtered data. Reading all pages does not guarantee snapshot
isolation during concurrent edits. This is an example, not an Airtable client.

### Reuse a data contract across refreshes

This API is available in the development checkout; it is not in PyPI v0.2.0.

For repeated agent or reporting refreshes, `DataContract` combines the
source receipt and input gates into one reusable, immutable policy. Define
the source roster independently, and explicitly update the policy revision
when requirements change.

```python
from datatrusted import DataContract

contract = DataContract(
    name="monthly-report",
    revision="1",
    expected_sources=("audio", "web"),
    required_columns=("record_id", "downloads"),
    not_null=("record_id", "downloads"),
    unique=("record_id",),
)

result = contract.check(batch, receipts=receipts, run_id=run_id)
if result.passed:
    latest_accepted = batch
```

A contract owns copies of the supplied source and column lists, so changing
those lists later cannot silently alter its requirements. The `name` and
`revision` are caller-defined labels, not a registry or content hash. The
contract uses the same raw source-labeled DataFrame for both checks; it
supports required columns, minimum row count, and built-in not-null and
single-column uniqueness rules. Multiple names in `unique` mean separate
checks, not a combined key. It does not accept mutable Validator objects.
Use separate checks for other rules. Set `min_rows=0` explicitly to permit a
wholly empty verified batch.

The combined verdict is not a freshness policy or a guarantee of publication
eligibility. Validate the provider's actual request scope, terminal pagination,
and period readiness independently. See `python examples/reusable_contract.py`
from a checkout with the library installed: a fictional catalog has 52 expected
sources, but one adapter skips its advertised continuation and discovers only
50. Consistent receipts from those 50 sources pass a self-derived roster and
fail the independent contract. A nonterminal catalog must still be rejected
even when every expected receipt matches. Keep previous accepted snapshots
separately and only promote after all application checks pass.

`result.to_dict()` contains local diagnostics, including configured identifiers
and counts; don't send it to an untrusted sink or hosted model by default.
Return fixed refusal text to an agent and explicitly select appropriate event
fields for shared logs.

### Check freshness and export a minimal validation event

These APIs are available in the development checkout; they are not in
PyPI v0.2.0. The caller supplies an explicit aware reference time and a
trusted observation timestamp. Both ends of the permitted age interval
are inclusive; no system clock, assumed timezone or external service is used.

```python
from datetime import datetime, timedelta, timezone
from datatrusted import check_freshness, validation_event

reference = datetime(2026, 12, 28, 9, 0, tzinfo=timezone.utc)
result = check_freshness(
    observed_at,  # trusted loader metadata, timezone-aware datetime or None
    as_of=reference,
    max_age=timedelta(minutes=15),
)
event = validation_event(result)  # {"passed": ..., "issue_codes": [...]}
```

Use the metadata that answers your question. A recent successful fetch
does not prove the underlying data has caught up, and a timestamp without
the correct business period does not prove a report covers that period.
Check requested scope and a provider-defined readiness signal separately.
Missing or unsupported readiness must not be treated as a verified zero.
Supply independent checks for every relevant source or observation.

`validation_event(contract_result, freshness_result)` combines only the
supplied gate verdicts, with deduplicated, allowlisted issue codes. Unlike
detailed local `to_dict()` diagnostics, it omits source and contract IDs,
column labels, counts, timestamps, values and advisory text. Unknown codes
collapse to `other_blocking_issue`. It does not write logs, send telemetry,
or authorize publication. Even minimal events can reveal operational status;
decide which destinations are appropriate.

Run `python examples/reporting_readiness.py` from an installed source
checkout for a fictional monthly/quarterly reporting recipe. It checks
terminal receipts, age, dataset identity, half-open timezone-aware period,
explicit scoped readiness, and the declared composite bucket grain before
running a consumer. An upstream period that is pending or wrong can still
receive `no_action` from the optional decision model because that model
only advised on the contract; the final application gate still refuses
publication. Failed refreshes retain only the appropriate prior approved
scope, if any. The example emits a minimal final publication outcome and
fixed reason separately from validation details, and asserts the consumer
never runs for rejected candidates. The synthetic fixture is not a provider
integration, production storage or an automatic retry policy.

### `compare_splits(train_df, test_df, target=None) → DriftReport`

### `check_join(left, right, on) → JoinReport`

### `Validator`

```python
Validator()
    .not_null(column)
    .unique(column)
    .in_range(column, min_val=None, max_val=None)
    .non_negative(column)
    .date_not_in_future(column)
    .allowed_values(column, allowed)
    .add_rule(rule)   # for custom Rule subclasses
    .validate(df) → ValidationResult
```

---

## Trust score

The audit score starts at 100 and deducts points for detected issues. It summarizes `audit()` findings only: separate input, source receipt, join and drift checks do not affect it. A high score is not a reason to override a failed refresh gate. The table below shows the penalty logic, which lives in `datatrusted/report.py` and is easy to adjust:

| Issue | Penalty |
|---|---|
| Column 5–20 % missing | −2 per column |
| Column 20–50 % missing | −5 per column |
| Column > 50 % missing | −10 per column |
| Duplicates 0–1 % | −2 |
| Duplicates 1–5 % | −5 |
| Duplicates > 5 % | −10 |
| Each rule violation | −3 (capped at −20) |
| Each schema issue | −2 (capped at −10) |
| Target missing 2–10 % | −5 |
| Target missing > 10 % | −10 |
| Target imbalance ratio > 5x | −5 |
| Each outlier column | −1 (capped at −5) |
| Each high-severity leakage hint | −5 (capped at −15) |

The minimum score is 0.

---

## Project structure

```
datatrusted/
├── datatrusted/
│   ├── __init__.py       # Public API
│   ├── audit.py          # Main audit() entrypoint
│   ├── schema.py         # Schema / type checks
│   ├── missing.py        # Missing value analysis
│   ├── duplicates.py     # Duplicate detection
│   ├── rules.py          # Validator + Rule classes
│   ├── outliers.py       # IQR outlier detection
│   ├── target.py         # Target column analysis
│   ├── leakage.py        # Heuristic leakage hints
│   ├── drift.py          # Train/test drift comparison
│   ├── joins.py          # Join integrity checks
│   ├── report.py         # AuditReport + scoring + HTML/MD export
│   ├── models.py         # All dataclasses
│   └── utils.py          # Internal helpers
├── tests/
│   ├── conftest.py
│   ├── test_missing.py
│   ├── test_duplicates.py
│   ├── test_rules.py
│   ├── test_target.py
│   ├── test_drift.py
│   ├── test_joins.py
│   ├── test_report.py
│   └── test_audit.py
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## Running tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=datatrusted --cov-report=term-missing

# Run a specific test file
pytest tests/test_rules.py -v
```

---

## Contributing

Contributions are welcome. A few guidelines:

1. Keep new checks modular — one file per concern.
2. Return structured dataclasses, not raw dicts or strings.
3. Write tests for every new check.
4. Keep the public API small and stable.

To add a custom rule, subclass `datatrusted.rules.Rule`:

```python
from datatrusted.rules import Rule, Validator
from datatrusted.models import RuleViolation
from typing import Optional
import pandas as pd

class NoWhitespaceRule(Rule):
    def __init__(self, column: str):
        self.column = column

    @property
    def name(self) -> str:
        return "no_whitespace"

    def validate(self, df: pd.DataFrame) -> Optional[RuleViolation]:
        series = df[self.column].dropna().astype(str)
        mask = series.str.contains(r"\s")
        count = int(mask.sum())
        if count == 0:
            return None
        return RuleViolation(
            rule=self.name,
            column=self.column,
            description=f"Column '{self.column}' has {count} value(s) containing whitespace.",
            affected_rows=count,
        )

result = Validator().add_rule(NoWhitespaceRule("username")).validate(df)
```

---

---

## License

MIT. See [LICENSE](https://github.com/AhmadSuweiti/datatrusted/blob/9633bb437f6a12add15e24bb9818e8d8d241046e/LICENSE).
