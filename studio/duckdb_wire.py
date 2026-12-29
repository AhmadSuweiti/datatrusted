"""Explicit, lossless JSON-ready representation for bounded DuckDB results.

Keeps the local Python engine's native scalar API intact. This module is a
serialization boundary, not an HTTP route, permission check or data audit.
"""
from __future__ import annotations

import math

from duckdb_engine import EngineError, INTEGER_BOUNDS

WIDE_INTEGER_TYPES = {"BIGINT", "UBIGINT", "HUGEINT"}


def _field(name, dtype):
    if dtype in WIDE_INTEGER_TYPES:
        encoding="decimal_string"
    elif dtype in INTEGER_BOUNDS:
        encoding="number"
    elif dtype in ("FLOAT","DOUBLE"):
        encoding="number_or_non_finite"
    elif dtype=="VARCHAR":
        encoding="string"
    elif dtype=="BOOLEAN":
        encoding="boolean"
    else:
        raise EngineError("Unsupported DuckDB wire field type.")
    return {"name":name,"dtype":dtype,"encoding":encoding}


def _cell(value, dtype):
    if value is None:
        return None
    if dtype in WIDE_INTEGER_TYPES:
        low,high=INTEGER_BOUNDS.get(dtype,(-(2**127),2**127-1))
        if type(value) is not int or not low<=value<=high:
            raise EngineError("Expected an exact integer for decimal-string encoding.")
        return str(value)
    if dtype in INTEGER_BOUNDS:
        if type(value) is not int or not INTEGER_BOUNDS[dtype][0]<=value<=INTEGER_BOUNDS[dtype][1]:
            raise EngineError("Unexpected integer value for the declared type.")
        return value
    if dtype in ("FLOAT","DOUBLE"):
        if not isinstance(value,float):
            raise EngineError("Expected a floating-point value.")
        if math.isnan(value):
            return {"non_finite":"NaN"}
        if math.isinf(value):
            return {"non_finite":"Infinity" if value>0 else "-Infinity"}
        return value
    if dtype=="VARCHAR" and isinstance(value,str):
        return value
    if dtype=="BOOLEAN" and type(value) is bool:
        return value
    raise EngineError("Unexpected DuckDB wire value for the declared type.")


def _rows(rows, types):
    out=[]
    for row in rows:
        if len(row)!=len(types):
            raise EngineError("DuckDB result shape does not match wire schema.")
        out.append([_cell(value,dtype) for value,dtype in zip(row,types)])
    return out


def preview_wire(columns, preview):
    """Encode a bounded engine.preview() using trusted Dataset.columns.

    All 64-bit integer values, even small ones, use decimal strings.
    Non-finite floats are tagged objects, distinct from genuine SQL null.
    """
    schema=dict(columns)
    names=preview["columns"]
    types=[schema[n] for n in names]
    return {"fields":[_field(n,t) for n,t in zip(names,types)],
            "rows":_rows(preview["rows"],types),"ordered":False}


def aggregate_wire(columns, aggregate):
    """Encode engine.aggregate() or partitioned aggregate using known schema.

    Count is a bounded integer number (at most 1B in the current engine).
    Integer sum is always a decimal string, including a sum of small inputs.
    Field roles distinguish group names from count/sum labels, even if a
    source group column itself is named row_count or sum.
    """
    schema=dict(columns)
    names=aggregate["group_by"]
    types=[schema[n] for n in names]
    fields=[_field(n,t)|{"role":"group"} for n,t in zip(names,types)]
    fields.append({"name":"row_count","dtype":"BIGINT","encoding":"bounded_count","role":"count"})
    summed=aggregate["sum_column"]
    contribution = aggregate.get("contributing_count") is True
    if contribution:
        if summed is None:
            raise EngineError("Formula coverage requires a sum.")
        fields.append({"name":"contributing_rows","dtype":"BIGINT","encoding":"bounded_count","role":"contribution"})
    if summed is not None:
        fields.append(_field(summed,"HUGEINT")|{"role":"sum"})
    rows=[]
    for row in aggregate["rows"]:
        n=len(types)
        if len(row)!=n+1+contribution+(summed is not None):
            raise EngineError("Aggregate shape does not match wire schema.")
        count=row[n]
        if type(count) is not int or not 0<=count<=1_000_000_000:
            raise EngineError("Aggregate count is outside the supported bound.")
        serialized=_rows([row[:n]],types)[0]+[count]
        if contribution:
            contributed=row[n+1]
            if type(contributed) is not int or not 0<=contributed<=count or (contributed==0)!=(row[-1] is None):
                raise EngineError("Invalid formula contribution count.")
            serialized.append(contributed)
        if summed is not None:
            serialized.append(_cell(row[-1],"HUGEINT"))
        rows.append(serialized)
    if sum(row[len(types)] for row in rows)>1_000_000_000:
        raise EngineError("Aggregate total count exceeds the supported bound.")
    return {"fields":fields,"rows":rows,"exact":bool(aggregate["exact"])}
