"""Optional, synchronous, lazy Parquet preparation engine.

Trusted local Python API only. No HTTP route, arbitrary SQL, publication,
full DataFrame conversion, or durable result materialization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

import duckdb

MAX_COLUMNS = 1024
MAX_PREVIEW_COLUMNS = 32
MAX_PREVIEW_ROWS = 40
MAX_GROUPS = 1000
MAX_DATASETS = 32
MAX_SOURCE_FILES = 128
MAX_DEPTH = 8
INTEGER_BOUNDS = {
    **{name: (-(2**(bits-1)), 2**(bits-1)-1)
       for name, bits in (("TINYINT", 8), ("SMALLINT", 16), ("INTEGER", 32), ("BIGINT", 64))},
    **{name: (0, 2**bits-1)
       for name, bits in (("UTINYINT", 8), ("USMALLINT", 16), ("UINTEGER", 32), ("UBIGINT", 64))},
}
EXACT = {*INTEGER_BOUNDS, "VARCHAR", "BOOLEAN"}
SUPPORTED = EXACT | {"FLOAT", "DOUBLE"}
OPS = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


class EngineError(ValueError):
    """Operation refused; no result was registered."""


def _ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _projection(spec):
    """Validate an explicit ordered, exact name/type contract."""
    if not isinstance(spec, (tuple, list)) or not 1 <= len(spec) <= MAX_COLUMNS:
        raise EngineError("Choose 1..1024 explicitly typed source columns.")
    result = []
    for pair in spec:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not isinstance(pair[0], str) or not pair[0].strip()
                or len(pair[0]) > 160 or not isinstance(pair[1], str)
                or pair[1] not in SUPPORTED):
            raise EngineError("Choose exact supported source column names and types.")
        result.append(tuple(pair))
    if len({name.casefold() for name, _ in result}) != len(result):
        raise EngineError("Source projection names must be unique ignoring case.")
    return tuple(result)


def _int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise EngineError(f"{name} must be an integer in [{low}, {high}].")
    return value


def _fingerprint(path: Path):
    try:
        s = path.stat()
    except OSError:
        raise EngineError("Source Parquet file is unavailable; re-register it.") from None
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@dataclass(frozen=True)
class _Source:
    path: Path
    fingerprint: tuple


@dataclass(frozen=True)
class Dataset:
    id: str
    name: str
    columns: tuple[tuple[str, str], ...]
    rows: int
    parents: tuple[str, ...]
    operation: str
    _query: str = field(repr=False)
    _parameters: tuple = field(repr=False)
    _sources: tuple[_Source, ...] = field(repr=False)
    _depth: int = field(repr=False)


class ParquetEngine:
    """Read-only input files and lazy, bounded result handles.

    Do not modify registered files. Ordinary replacements/edits invalidate
    results at operation boundaries; stat checks are not cryptographic
    authentication or a concurrent writer snapshot. This class is single
    thread/session only; close it to release the private spill directory.
    """

    def __init__(self, *, threads=2, memory_mb=512, temp_mb=1024, max_rows=200_000_000):
        _int(threads, "threads", 1, 8)
        _int(memory_mb, "memory_mb", 128, 8192)
        _int(temp_mb, "temp_mb", 0, 8192)
        self.max_rows = _int(max_rows, "max_rows", 1, 1_000_000_000)
        self._temp = TemporaryDirectory(prefix="datatrusted-duckdb-")
        try:
            self._con = duckdb.connect(config={
                "threads": threads, "memory_limit": f"{memory_mb}MB",
                "temp_directory": self._temp.name, "max_temp_directory_size": f"{temp_mb}MB",
                "preserve_insertion_order": False, "autoload_known_extensions": False,
                "autoinstall_known_extensions": False,
            })
        except Exception:
            self._temp.cleanup()
            raise
        self._datasets: dict[str, Dataset] = {}
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._con.close()
            finally:
                self._datasets.clear()
                self._temp.cleanup()

    def _check(self, sources):
        if self._closed:
            raise EngineError("Engine is closed.")
        for source in sources:
            if _fingerprint(source.path) != source.fingerprint:
                raise EngineError("Source Parquet changed; register a fresh immutable source.")

    def _run(self, sql, params, sources):
        self._check(sources)
        try:
            result = self._con.execute(sql, list(params)).fetchall()
        except duckdb.OutOfMemoryException as exc:
            raise EngineError("Memory or temporary storage budget exhausted; narrow or partition the inputs and retry.") from exc
        except duckdb.Error as exc:
            raise EngineError("DuckDB query failed; check data types, file integrity and resource budget.") from exc
        self._check(sources)
        return result

    def _get(self, ident):
        if self._closed or not isinstance(ident, str) or ident not in self._datasets:
            raise EngineError("Choose a dataset registered in this engine.")
        d = self._datasets[ident]
        self._check(d._sources)
        return d

    def _room(self, depth):
        if self._closed:
            raise EngineError("Engine is closed.")
        if len(self._datasets) >= MAX_DATASETS or depth > MAX_DEPTH:
            raise EngineError("Recipe exceeds the engine's dataset or depth limit.")

    def _add(self, name, columns, rows, parents, operation, query, params, sources, depth):
        self._room(depth)
        self._check(sources)
        if rows > self.max_rows or not 1 <= len(columns) <= MAX_COLUMNS:
            raise EngineError("Result exceeds configured row or column limit.")
        d = Dataset(uuid4().hex, name, tuple(columns), rows, tuple(parents), operation,
                    query, tuple(params), tuple(sources), depth)
        self._datasets[d.id] = d
        return d

    def register(self, path, *, projection=None):
        """Register one local file; see register_files for explicit partitions."""
        return self.register_files([path], projection=projection)

    def register_files(self, paths, *, projection=None):
        """Register a flat scalar Parquet partition set with an explicit roster.

        By default every file needs identical exact names, order and types.
        Explicit projection=[(name, dtype), ...] instead validates every
        selected field against that contract in every file. Unselected
        flat fields may differ; selected fields are never coerced or filled.
        Globs, duplicate files and automatic partition discovery are refused.
        """
        self._room(0)
        if not isinstance(paths, (tuple, list)) or not 1 <= len(paths) <= MAX_SOURCE_FILES:
            raise EngineError("Choose 1..128 explicit local Parquet filenames.")
        projection = None if projection is None else _projection(projection)
        sources = []
        columns = None
        rows = 0
        seen = set()
        for path in paths:
            try:
                resolved = Path(path).resolve(strict=True)
            except (OSError, TypeError, ValueError):
                raise EngineError("Choose an existing local Parquet file.") from None
            if (not resolved.is_file() or resolved.suffix.lower() != ".parquet"
                    or any(c in str(resolved) for c in "*?[]")):
                raise EngineError("Only literal local Parquet filenames are supported.")
            source = _Source(resolved, _fingerprint(resolved))
            identity = source.fingerprint[:2]
            if identity in seen:
                raise EngineError("Duplicate file in partition roster.")
            seen.add(identity)
            params = (str(resolved),)
            raw = self._run("SELECT name, num_children FROM parquet_schema(?)", params, (source,))
            if (not raw or raw[0][1] != len(raw)-1
                    or any(n is not None for _, n in raw[1:])):
                raise EngineError("Only flat Parquet schemas are supported.")
            names = [name for name, _ in raw[1:]]
            if (not 1 <= len(names) <= MAX_COLUMNS
                    or any(not n.strip() or len(n) > 160 for n in names)
                    or len(set(n.casefold() for n in names)) != len(names)):
                raise EngineError("Parquet headers must be nonempty and unique ignoring case.")
            query = "SELECT * FROM read_parquet(?, hive_partitioning=false)"
            schema = tuple((row[0], row[1]) for row in self._run("DESCRIBE " + query, params, (source,)))
            if tuple(names) != tuple(n for n, _ in schema):
                raise EngineError("Changed Parquet column names.")
            if projection is not None:
                exact = dict(schema)
                if any(exact.get(n) != k for n, k in projection):
                    raise EngineError("A required projected source column is missing or has a different type.")
                schema = projection
            elif any(k not in SUPPORTED for _, k in schema):
                raise EngineError("Unsupported Parquet types or changed column names.")
            if columns is not None and columns != schema:
                raise EngineError("Parquet partition schemas do not match exactly.")
            columns = schema
            rows += self._run("SELECT count(*) FROM (" + query + ") q", params, (source,))[0][0]
            if rows > self.max_rows:
                raise EngineError("Dataset exceeds configured row limit.")
            sources.append(source)
        # Count verified per file from metadata. Explicit immutable roster;
        # no directory discovery or implicit Hive partition columns.
        files = tuple(str(source.path) for source in sources)
        name = sources[0].path.name if len(sources) == 1 else f"Parquet set ({len(sources)} files)"
        if projection is not None:
            # Bind each file independently. Never use union_by_name (it
            # silently fills missing columns with SQL NULL).
            select = ", ".join(_ident(n) for n, _ in projection)
            query = " UNION ALL ".join(
                f"SELECT {select} FROM read_parquet(?, hive_partitioning=false)"
                for _ in files
            )
            params = files
        else:
            query = "SELECT * FROM read_parquet(?, hive_partitioning=false)"
            params = (files,)
        # Some path names are interpreted as Hive metadata by default. Check
        # the exact combined binding against the per-file validated schema.
        combined = tuple((row[0],row[1]) for row in self._run("DESCRIBE "+query,params,sources))
        if combined != columns:
            raise EngineError("Combined partition schema changed; normalize files first.")
        return self._add(name, columns, rows, (), "Parquet source projection" if projection is not None else "Parquet source", query, params, sources, 0)

    @staticmethod
    def _columns(d, names, *, maximum=MAX_COLUMNS):
        if (not isinstance(names, (list, tuple)) or not 1 <= len(names) <= maximum
                or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names)):
            raise EngineError("Choose distinct supported columns.")
        schema = dict(d.columns)
        if any(n not in schema for n in names):
            raise EngineError("Unknown column.")
        return tuple((n, schema[n]) for n in names)

    def project(self, ident, columns):
        """Keep an explicit ordered column subset without scanning all columns."""
        d = self._get(ident)
        self._room(d._depth+1)
        selected = self._columns(d, columns)
        query = f"SELECT {', '.join(_ident(n) for n,_ in selected)} FROM ({d._query}) q"
        return self._add(d.name[:140] + " · projection", selected, d.rows, (d.id,),
                         "Column projection", query, d._parameters, d._sources, d._depth+1)

    def filter(self, ident, column, operator, value=None):
        """Exact integer/text/bool predicates and null filters; no numeric coercion."""
        d = self._get(ident)
        self._room(d._depth+1)
        [(name, kind)] = self._columns(d, [column])
        quoted = _ident(name)
        if not isinstance(operator, str):
            raise EngineError("Choose a supported operator.")
        if operator in ("is_null", "not_null"):
            if value is not None:
                raise EngineError("Null predicates do not accept a comparison value.")
            predicate, params = (quoted + (" IS NULL" if operator == "is_null" else " IS NOT NULL"), ())
        else:
            if operator not in OPS or (kind not in INTEGER_BOUNDS and operator not in ("eq", "ne")):
                raise EngineError("Unsupported typed comparison.")
            if kind in INTEGER_BOUNDS:
                if isinstance(value, str):
                    if re.fullmatch(r"[+-]?[0-9]{1,20}", value):
                        value = int(value)
                _int(value, "integer filter", *INTEGER_BOUNDS[kind])
            elif kind == "VARCHAR":
                if not isinstance(value, str) or len(value) > 4096:
                    raise EngineError("Choose a text literal of at most 4096 characters.")
            elif kind == "BOOLEAN":
                if type(value) is not bool:
                    raise EngineError("Choose true or false.")
            else:
                raise EngineError("Approximate floating-point comparisons are not supported yet.")
            predicate, params = (f"{quoted} {OPS[operator]} CAST(? AS {kind})", (value,))
        query = f"SELECT * FROM ({d._query}) q WHERE {predicate}"
        params = d._parameters + params
        rows = self._run(f"SELECT count(*) FROM ({query}) q", params, d._sources)[0][0]
        return self._add(d.name[:140] + " · filter", d.columns, rows, (d.id,),
                         "Typed filter", query, params, d._sources, d._depth+1)

    def _join_spec(self, left_id, right_id, keys, how, cardinality):
        left, right = self._get(left_id), self._get(right_id)
        self._room(max(left._depth, right._depth)+1)
        if how not in ("left", "inner") or cardinality not in ("one_to_one", "many_to_one", "one_to_many"):
            raise EngineError("Choose inner/left and an explicit supported relationship.")
        lhs, rhs = self._columns(left, keys, maximum=8), self._columns(right, keys, maximum=8)
        if lhs != rhs or any(t not in EXACT for _, t in lhs):
            raise EngineError("Join keys require identical exact types; normalize first.")
        left_names, right_names = dict(left.columns), dict(right.columns)
        overlap = (left_names.keys() & right_names.keys()) - set(keys)
        columns = tuple((n+"_left" if n in overlap else n, t) for n,t in left.columns)
        columns += tuple((n+"_right" if n in overlap else n, t) for n,t in right.columns if n not in keys)
        if len(columns) > MAX_COLUMNS or len(set(n.casefold() for n,_ in columns)) != len(columns):
            raise EngineError("Output schema exceeds column limits or has a case-insensitive name collision.")
        sources = tuple(dict.fromkeys(left._sources + right._sources))
        return left, right, columns, sources

    def inspect_join(self, left_id, right_id, keys, how, cardinality):
        """Exact key-only counts without materializing the joined output."""
        left, right, columns, sources = self._join_spec(left_id,right_id,keys,how,cardinality)
        # Generated aliases keep key names independent from count aliases.
        aliases = [f"k{i}" for i in range(len(keys))]
        select = ", ".join(f"{_ident(k)} AS {a}" for k,a in zip(keys,aliases))
        group = ", ".join(str(i+1) for i in range(len(aliases)))  # SELECT positions, not input names
        on = " AND ".join(f"l.{a} = r.{a}" for a in aliases)
        lnull = " OR ".join(f"l.{a} IS NULL" for a in aliases)
        rnull = " OR ".join(f"r.{a} IS NULL" for a in aliases)
        sql = f"""
        WITH l AS (SELECT {select}, count(*) n FROM ({left._query}) q GROUP BY {group}),
             r AS (SELECT {select}, count(*) n FROM ({right._query}) q GROUP BY {group})
        SELECT coalesce(sum(l.n),0), coalesce(sum(r.n),0),
            coalesce(sum(CASE WHEN {lnull} THEN l.n ELSE 0 END),0),
            coalesce(sum(CASE WHEN {rnull} THEN r.n ELSE 0 END),0),
            coalesce(sum(greatest(l.n-1,0)),0), coalesce(sum(greatest(r.n-1,0)),0),
            coalesce(sum(CASE WHEN r.n IS NULL THEN l.n ELSE 0 END),0),
            coalesce(sum(CASE WHEN l.n IS NULL THEN r.n ELSE 0 END),0),
            coalesce(sum(CAST(l.n AS HUGEINT)*CAST(r.n AS HUGEINT)),0),
            count(*) FILTER (WHERE l.n > 1 AND r.n > 1)
        FROM l FULL OUTER JOIN r ON {on}
        """
        lr, rr, ln, rn, ld, rd, ul, ur, inner, many = self._run(
            sql, left._parameters + right._parameters, sources)[0]
        if (lr, rr) != (left.rows, right.rows):
            raise EngineError("Input counts changed; re-register immutable data.")
        predicted = inner + ul if how == "left" else inner
        reasons = []
        if ln or rn: reasons.append("Null join keys are blocked.")
        if many: reasons.append("Matching many-to-many keys are blocked.")
        if cardinality in ("one_to_one","one_to_many") and ld: reasons.append("Left keys are not unique.")
        if cardinality in ("one_to_one","many_to_one") and rd: reasons.append("Right keys are not unique.")
        if predicted > self.max_rows: reasons.append("Predicted result exceeds configured row limit.")
        return {"allowed": not reasons, "reasons": reasons, "rows": predicted,
                "unmatched_left": ul, "unmatched_right": ur, "left_duplicates": ld,
                "right_duplicates": rd, "null_left": ln, "null_right": rn,
                "many_to_many_keys": many, "output_columns": len(columns)}

    def join(self, left_id, right_id, keys, how, cardinality):
        result, _ = self.join_with_report(left_id,right_id,keys,how,cardinality)
        return result

    def join_with_report(self, left_id, right_id, keys, how, cardinality):
        """Return the checked lazy handle and the exact preflight evidence."""
        left,right,columns,sources = self._join_spec(left_id,right_id,keys,how,cardinality)
        report = self.inspect_join(left_id,right_id,keys,how,cardinality)
        if not report["allowed"]:
            raise EngineError("Join blocked: " + " ".join(report["reasons"]))
        overlap = (dict(left.columns).keys() & dict(right.columns).keys()) - set(keys)
        expressions = [f"l.{_ident(n)} AS {_ident(n+'_left' if n in overlap else n)}" for n,_ in left.columns]
        expressions += [f"r.{_ident(n)} AS {_ident(n+'_right' if n in overlap else n)}"
                        for n,_ in right.columns if n not in keys]
        on = " AND ".join(f"l.{_ident(n)} = r.{_ident(n)}" for n in keys)
        query = f"SELECT {', '.join(expressions)} FROM ({left._query}) l {how.upper()} JOIN ({right._query}) r ON {on}"
        result = self._add(left.name[:65]+" + "+right.name[:65], columns, report["rows"],
                           (left.id,right.id), "Checked lazy join", query,
                           left._parameters+right._parameters, sources, max(left._depth,right._depth)+1)
        return result, report

    def preview(self, ident, columns, *, limit=40):
        """An unordered preview, projection required, text truncated to 200 characters."""
        d = self._get(ident)
        limit = _int(limit,"limit",1,MAX_PREVIEW_ROWS)
        selected = self._columns(d, columns, maximum=MAX_PREVIEW_COLUMNS)
        expressions = [f"left({_ident(n)},200)" if t=="VARCHAR" else _ident(n) for n,t in selected]
        rows = self._run(f"SELECT {', '.join(expressions)} FROM ({d._query}) q LIMIT {limit}",
                         d._parameters,d._sources)
        return {"columns": tuple(n for n,_ in selected), "rows": rows, "ordered": False}

    def aggregate(self, ident, *, group_by=(), sum_column=None, max_groups=1000):
        """Exact count(*) and optional integer sum, never return partial groups.

        Null keys are grouped together. Null sum inputs are ignored; an all-null
        sum is None. No group ordering guarantee. Wide sums use HUGEINT.
        This version-1 API retains its existing shape.
        """
        d = self._get(ident)
        expression = None
        if sum_column is not None:
            [(n,t)] = self._columns(d,[sum_column])
            if t not in INTEGER_BOUNDS:
                raise EngineError("Sum requires an exact integer column.")
            expression = f"CAST({_ident(n)} AS HUGEINT)"
        return self._aggregate(d,group_by,max_groups,sum_column,expression)

    def aggregate_difference(self, ident, *, minuend, subtrahend, name,
                             group_by=(), max_groups=1000):
        """Sum one per-row exact difference, with a separate contribution count.

        Operands must be original supported integer fields, not arbitrary
        expressions or derived 128-bit data. NULL propagates. Casting both
        operands before subtraction avoids signed/unsigned promotion and
        narrow overflow. At <= 1 billion rows the sum fits signed HUGEINT.
        """
        d = self._get(ident)
        if (not isinstance(name,str) or not name.strip() or len(name)>160
                or name.casefold() in {"row_count","contributing_rows"}
                or any(name.casefold()==n.casefold() for n,_ in d.columns)):
            raise EngineError("Formula name must be distinct from projected fields.")
        if any(self._columns(d,[n])[0][1] not in INTEGER_BOUNDS
               for n in (minuend,subtrahend)):
            raise EngineError("Difference operands require exact integer columns.")
        expression = f"(CAST({_ident(minuend)} AS HUGEINT) - CAST({_ident(subtrahend)} AS HUGEINT))"
        return self._aggregate(d,group_by,max_groups,name,expression,coverage=True)

    def _aggregate(self,d,group_by,max_groups,sum_column,expression,*,coverage=False):
        limit = _int(max_groups,"max_groups",1,MAX_GROUPS)
        if not isinstance(group_by,(tuple,list)):
            raise EngineError("Choose a list of group fields.")
        groups = self._columns(d,group_by,maximum=8) if group_by else ()
        if any(t not in EXACT for _,t in groups):
            raise EngineError("Grouping requires exact scalar types.")
        selection = [f"{_ident(n)} AS g{i}" for i,(n,t) in enumerate(groups)]
        selection += ["count(*) AS row_count"]
        if coverage:
            selection += [f"count({expression}) AS contributing_rows"]
        if expression is not None:
            selection += [f"sum({expression}) AS total"]
        grouping = " GROUP BY "+", ".join(str(i+1) for i in range(len(groups))) if groups else ""
        bounded = [f"CASE WHEN length(g{i}) <= 4096 THEN g{i} ELSE NULL END" if t=="VARCHAR" else f"g{i}"
                   for i,(_,t) in enumerate(groups)]
        bounded += ["row_count"] + (["contributing_rows"] if coverage else []) + (["total"] if expression is not None else [])
        oversized = [f"length(g{i}) > 4096" for i,(_,t) in enumerate(groups) if t=="VARCHAR"]
        bounded += ["coalesce("+" OR ".join(oversized)+", false)" if oversized else "false"]
        sql = f"SELECT {', '.join(bounded)} FROM (SELECT {', '.join(selection)} FROM ({d._query}) q{grouping}) groups LIMIT {limit+1}"
        rows = self._run(sql,d._parameters,d._sources)
        if len(rows)>limit or any(row[-1] for row in rows):
            raise EngineError("Aggregate output exceeds group or group-key limit; refine the recipe.")
        if sum(row[len(groups)] for row in rows) != d.rows:
            raise EngineError("Aggregate count disagrees with the verified dataset row count.")
        result = {"group_by": tuple(n for n,_ in groups), "sum_column": sum_column,
                  "rows": [row[:-1] for row in rows], "exact": True}
        if coverage:
            if any(not 0<=row[-3]<=row[-4] or (row[-3]==0)!=(row[-2] is None) for row in rows):
                raise EngineError("Formula contribution count disagrees with its sum.")
            result["contributing_count"] = True
        return result
