"""Bounded, in-memory data-preparation operations over Datatrusted."""
from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype

from datatrusted import audit, check_input, check_join

MAX_CSV_BYTES = 4_000_000
MAX_ROWS = 100_000
MAX_COLUMNS = 64
MAX_CELLS = 1_000_000
MAX_TOTAL_CELLS = 3_000_000
MAX_DATASETS = 16
MAX_CELL_CHARS = 4_096
PREVIEW_ROWS = 40


class StudioError(ValueError):
    """A safe, user-facing error; never a raw traceback."""

    def __init__(self, message, *, report=None):
        super().__init__(message)
        self.report = report


@dataclass
class Dataset:
    id: str
    name: str
    frame: pd.DataFrame
    profile: dict
    parents: list[str]
    operation: str
    elapsed_ms: float
    audit_ms: float

    def describe(self):
        return {
            "id": self.id, "name": self.name, "rows": len(self.frame),
            "columns": [{"name": col, "dtype": str(self.frame[col].dtype),
                         "kind": column_kind(self.frame[col])} for col in self.frame.columns],
            "profile": self.profile, "parents": self.parents, "operation": self.operation,
            "elapsed_ms": self.elapsed_ms, "audit_ms": self.audit_ms,
        }


def column_kind(series):
    if is_bool_dtype(series.dtype):
        return "boolean"
    if is_integer_dtype(series.dtype):
        return "integer"
    if is_numeric_dtype(series.dtype):
        return "number"
    return "text"


def check_size(rows, columns):
    if rows > MAX_ROWS or columns > MAX_COLUMNS or rows * columns > MAX_CELLS:
        raise StudioError("Dataset exceeds the local workspace size limit.")


def read_csv(content, delimiter=","):
    # An explicitly selected delimiter must govern both parser passes.
    # Never infer another separator from data that may be a valid single column.
    if not isinstance(delimiter, str) or delimiter not in (",", ";"):
        raise StudioError("Choose comma or semicolon as the CSV separator.")
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_CSV_BYTES:
        raise StudioError("CSV exceeds the 4 MB upload limit or is not text.")
    content = content.removeprefix("\ufeff")
    if "\x00" in content:
        raise StudioError("CSV contains a null character.")
    try:
        reader = csv.reader(io.StringIO(content, newline=""), delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header or any(not name.strip() or len(name) > 160 for name in header):
            raise StudioError("CSV needs non-empty headers of at most 160 characters.")
        if len(header) != len(set(header)):
            raise StudioError("Duplicate raw CSV headers are not allowed.")
        check_size(0, len(header))
        rows = 0
        text_columns = set()
        integer_columns = set(header)
        wide_columns = set()
        outside_signed = set()
        for record in reader:
            if len(record) != len(header):
                raise StudioError("CSV contains a row with a different number of fields.")
            if any(len(cell) > MAX_CELL_CHARS for cell in record):
                raise StudioError("CSV field exceeds the 4,096-character limit.")
            # Preserve zero-prefixed identifiers rather than silently interpreting
            # "001" as integer 1 during CSV inference.
            text_columns.update(header[i] for i, value in enumerate(record)
                                if re.fullmatch(r"[+-]?0[0-9]+", value.strip()))
            for i, value in enumerate(record):
                if not value:
                    continue
                column = header[i]
                if re.fullmatch(r"[+-]?[0-9]+", value.strip()):
                    number = int(value)
                    if abs(number) > 2**53 - 1:
                        wide_columns.add(column)
                    if not -(2**63) <= number < 2**63:
                        outside_signed.add(column)
                else:
                    integer_columns.discard(column)
            rows += 1
            check_size(rows, len(header))
        # Preserve large integer literals even when a blank or mixed value
        # would otherwise cause pandas to infer a lossy floating-point column.
        text_columns.update(outside_signed | (wide_columns - integer_columns))
        exact_columns = integer_columns - text_columns
        frame = pd.read_csv(
            io.StringIO(content), sep=delimiter, header=0, skip_blank_lines=False,
            keep_default_na=False, na_values=[""],
            dtype={column: "string" for column in text_columns | exact_columns},
        )
        for column in exact_columns:
            if frame[column].notna().any():
                frame[column] = pd.array(
                    [int(value) if pd.notna(value) else pd.NA for value in frame[column]],
                    dtype="Int64",
                )
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, OverflowError):
        raise StudioError("CSV could not be parsed with the selected separator. Check the UTF-8 file and quoting.") from None
    if list(frame.columns) != header or len(frame) != rows:
        raise StudioError("CSV parser produced a different shape; normalize the file first.")
    return frame


def public_profile(frame):
    start = perf_counter()
    report = audit(frame)
    gate = check_input(frame)
    result = {
        "score": report.score, "summary": report.summary,
        "warnings": report.warnings[:100],
        "missing_cells": int(report.missing_info.total_missing),
        "duplicate_rows": int(report.duplicate_info.full_row_duplicates),
        "input_gate": gate.to_dict(),
    }
    return result, round((perf_counter() - start) * 1000, 2)


def preview_cell(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 2**53 - 1:
        return str(value)  # preserve display precision beyond JS safe integer
    if isinstance(value, (bool, int, float)):
        return value
    return str(value)[:200]


class Workspace:
    """Single-user state. Input and result frames are immutable by convention."""

    def __init__(self):
        self.datasets: dict[str, Dataset] = {}
        self._plans: dict[tuple, dict] = {}

    def reset(self):
        self.datasets.clear()
        self._plans.clear()

    def get(self, ident):
        if not isinstance(ident, str) or ident not in self.datasets:
            raise StudioError("Choose a dataset from the workspace.")
        return self.datasets[ident]

    def capacity(self, rows, columns):
        check_size(rows, columns)
        total = sum(d.frame.size for d in self.datasets.values())
        if len(self.datasets) >= MAX_DATASETS or total + rows * columns > MAX_TOTAL_CELLS:
            raise StudioError("Workspace capacity reached. Reset to start a new workspace.")

    def add(self, name, frame, parents, operation, elapsed_ms=0):
        self.capacity(*frame.shape)
        profile, audit_ms = public_profile(frame)
        dataset = Dataset(uuid4().hex[:12], name, frame, profile, parents, operation,
                          round(elapsed_ms, 2), audit_ms)
        self.datasets[dataset.id] = dataset
        self._plans.clear()  # capacity changed; stale plans must be recalculated
        return dataset.describe()

    def state(self):
        return {"datasets": [d.describe() for d in self.datasets.values()],
                "limits": {"rows": MAX_ROWS, "columns": MAX_COLUMNS,
                           "cells": MAX_CELLS, "preview_rows": PREVIEW_ROWS}}

    def preview(self, ident):
        dataset = self.get(ident)
        return {"id": ident, "rows": [[preview_cell(c) for c in row]
                 for row in dataset.frame.head(PREVIEW_ROWS).itertuples(index=False, name=None)]}

    def upload(self, name, content, delimiter=","):
        if not isinstance(name, str) or not name.strip() or len(name) > 160:
            raise StudioError("Name must be between 1 and 160 characters.")
        start = perf_counter()
        frame = read_csv(content, delimiter)
        operation = "CSV import · semicolon" if delimiter == ";" else "CSV import"
        return self.add(name, frame, [], operation, (perf_counter() - start) * 1000)

    def demo(self):
        self.reset()
        self.upload("Orders", """order_id,customer_id,amount,status
O-101,C-01,120,paid
O-102,C-02,75,paid
O-103,C-01,45,pending
O-104,C-03,,paid
O-105,C-04,200,paid
O-106,C-99,60,paid
O-107,C-03,20,refunded
O-108,C-02,150,paid
""")
        self.upload("Customers", """customer_id,segment,country
C-01,consumer,Jordan
C-02,business,Jordan
C-03,consumer,UAE
C-04,business,Saudi Arabia
C-05,consumer,UAE
""")
        self.upload("Customers (duplicate key)", """customer_id,segment,country
C-01,consumer,Jordan
C-01,business,Jordan
C-02,business,Jordan
C-03,consumer,UAE
C-04,business,Saudi Arabia
""")
        return self.state()

    def filter(self, ident, column, operator, value):
        source = self.get(ident)
        if not isinstance(column, str) or column not in source.frame.columns:
            raise StudioError("Choose a valid filter column.")
        series = source.frame[column]
        if not isinstance(operator, str):
            raise StudioError("Unsupported filter operator.")
        start = perf_counter()
        self.capacity(*source.frame.shape)  # safe upper bound before materialization
        if operator in ("is_null", "not_null"):
            mask = series.isna() if operator == "is_null" else series.notna()
        else:
            kind = column_kind(series)
            operators = ("eq", "ne", "gt", "gte", "lt", "lte") if kind in ("integer", "number") else ("eq", "ne")
            if operator not in operators:
                raise StudioError("Choose an operator appropriate to the column type.")
            if kind == "integer":
                if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]{1,20}", value):
                    value = int(value)
                if type(value) is not int:
                    raise StudioError("Enter a whole integer without a decimal point or exponent.")
                # Reject outside the column's exact range instead of invoking
                # a float or unsigned coercion during comparison.
                bounds = np.iinfo(getattr(series.dtype, "numpy_dtype", series.dtype))
                if not bounds.min <= value <= bounds.max:
                    raise StudioError("Integer is outside the column's supported range.")
            elif kind == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise StudioError("Enter a finite numeric value.")
            elif kind == "boolean":
                if not isinstance(value, bool):
                    raise StudioError("Enter true or false.")
            elif not isinstance(value, str) or len(value) > MAX_CELL_CHARS:
                raise StudioError("Enter a text value.")
            compare = {"eq": series.eq, "ne": series.ne, "gt": series.gt,
                       "gte": series.ge, "lt": series.lt, "lte": series.le}
            mask = series.notna() & compare[operator](value).fillna(False)
        output = source.frame.loc[mask].reset_index(drop=True)
        return self.add(f"{source.name[:140]} · filter", output, [ident],
                        f"Filter {column} ({operator})", (perf_counter() - start) * 1000)

    def inspect_join(self, left_id, right_id, keys, how, cardinality):
        left, right = self.get(left_id), self.get(right_id)
        if left_id == right_id:
            raise StudioError("Choose two different datasets.")
        if not isinstance(keys, list) or not keys or any(not isinstance(k, str) for k in keys):
            raise StudioError("Select at least one shared join key.")
        if len(keys) != len(set(keys)) or any(k not in left.frame or k not in right.frame for k in keys):
            raise StudioError("Choose shared keys exactly once.")
        if how not in ("inner", "left") or cardinality not in ("one_to_one", "many_to_one", "one_to_many"):
            raise StudioError("Unsupported join mode or relationship.")
        plan_key = (left_id, right_id, tuple(keys), how, cardinality)
        if plan_key in self._plans:
            return self._plans[plan_key]
        t0 = perf_counter()
        reasons = []
        for key in keys:
            a, b = left.frame[key], right.frame[key]
            if (column_kind(a) != column_kind(b)
                    or (column_kind(a) in ("integer", "number")
                        and getattr(a.dtype, "numpy_dtype", a.dtype) != getattr(b.dtype, "numpy_dtype", b.dtype))):
                reasons.append(f"Join key {key} has incompatible column types. Use matching exact types.")
        # A mixed numeric join may coerce distinct wide integers to the same
        # float. Do not compute or present match counts for a blocked key.
        if reasons:
            return {"allowed": False, "reasons": reasons, "report": None,
                    "max_output_rows": None, "output_columns": None,
                    "inspection_ms": round((perf_counter() - t0) * 1000, 2)}
        report = check_join(left.frame, right.frame, on=keys).to_dict()
        if left.frame[keys].isna().any().any() or right.frame[keys].isna().any().any():
            reasons.append("Null join keys are blocked; remove or resolve them first.")
        if report["is_many_to_many"]:
            reasons.append("Many-to-many joins are blocked to prevent accidental row multiplication.")
        if cardinality in ("one_to_one", "one_to_many") and report["left_duplicates"]:
            reasons.append("Left join keys violate the selected relationship.")
        if cardinality in ("one_to_one", "many_to_one") and report["right_duplicates"]:
            reasons.append("Right join keys violate the selected relationship.")
        # Conservative bound using enforced relationship; no join materialization.
        upper = len(left.frame) if cardinality in ("one_to_one", "many_to_one") else (
            len(right.frame) if how == "inner" else len(left.frame) + len(right.frame))
        columns = len(left.frame.columns) + len(right.frame.columns) - len(keys)
        if upper > MAX_ROWS or columns > MAX_COLUMNS or upper * columns > MAX_CELLS:
            reasons.append("Conservative output size bound exceeds the workspace limit.")
        try:
            self.capacity(upper, columns)
        except StudioError as exc:
            if str(exc) not in reasons:
                reasons.append(str(exc))
        overlap = (set(left.frame.columns) & set(right.frame.columns)) - set(keys)
        renamed = [f"{c}_left" if c in overlap else c for c in left.frame.columns]
        renamed.extend(f"{c}_right" if c in overlap else c for c in right.frame.columns if c not in keys)
        if len(renamed) != len(set(renamed)):
            reasons.append("Output column name collision. Rename source columns before joining.")
        plan = {"allowed": not reasons, "reasons": reasons, "report": report,
                "max_output_rows": upper, "output_columns": columns,
                "inspection_ms": round((perf_counter() - t0) * 1000, 2)}
        if len(self._plans) >= 32:
            self._plans.clear()
        self._plans[plan_key] = plan
        return plan

    def join(self, left_id, right_id, keys, how, cardinality):
        plan = self.inspect_join(left_id, right_id, keys, how, cardinality)
        if not plan["allowed"]:
            raise StudioError("Join blocked. Review the relationship and join keys.", report=plan)
        self.capacity(plan["max_output_rows"], plan["output_columns"])
        left, right = self.get(left_id), self.get(right_id)
        start = perf_counter()
        try:
            # A left join introducing missing right payloads must not coerce
            # their integer values to floating point.
            right_frame = right.frame
            if how == "left":
                nullable_types = {
                    c: f"{'U' if right_frame[c].dtype.kind == 'u' else ''}Int{right_frame[c].dtype.itemsize * 8}"
                    for c in right_frame.columns if c not in keys and is_integer_dtype(right_frame[c].dtype)
                }
                if nullable_types:
                    right_frame = right_frame.astype(nullable_types)
            output = left.frame.merge(right_frame, on=keys, how=how, validate=cardinality,
                                      suffixes=("_left", "_right"), sort=False)
        except (ValueError, TypeError, pd.errors.MergeError):
            raise StudioError("Join could not run: check key types and relationship.", report=plan) from None
        return self.add(f"{left.name[:65]} + {right.name[:65]}", output, [left_id, right_id],
                        f"{how.title()} join · {cardinality.replace('_', ' ')} · {', '.join(keys)}",
                        (perf_counter() - start) * 1000)
