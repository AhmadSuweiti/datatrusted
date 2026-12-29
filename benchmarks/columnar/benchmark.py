"""Local synthetic analytics-engine benchmark, Linux only.

Fresh explicit output directory required; no external datasets are read. Default 1M.
Install pinned engines from requirements.txt. See README for benchmark limitations.
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import shutil
import sys
from time import perf_counter
import traceback

DIM = 100_000
MAX_ROWS = 100_000_000
GIB = 1024**3
THREADS = 2
WORKER_TIMEOUT_SECONDS = 180
FILTER = "status=1 and amount_cents>=5000"
FILTER_SQL = f"""SELECT status, COUNT(*) AS n, SUM(amount_cents) AS total
                  FROM read_parquet(?) WHERE {FILTER} GROUP BY status ORDER BY status"""
JOIN_SQL = """SELECT d.region, COUNT(*) AS n, SUM(f.amount_cents) AS total
              FROM read_parquet(?) f INNER JOIN read_parquet(?) d ON f.customer_id=d.customer_id
              GROUP BY d.region ORDER BY d.region"""


def row_count(value: str) -> int:
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("row count must be an integer") from exc
    if not 1 <= n <= MAX_ROWS:
        raise argparse.ArgumentTypeError(f"row count must be within 1..{MAX_ROWS}")
    return n


def resources_ok(parent: Path) -> None:
    """Conservative free-resource guard; shared host availability may change."""
    if sys.platform != "linux":
        raise RuntimeError("Linux is required for this benchmark and its RSS units")
    if shutil.disk_usage(parent).free < 4 * GIB:
        raise RuntimeError("at least 4 GiB free output/spill storage is required")
    # /tmp often uses tmpfs: writing Parquet there consumes RAM, not disk.
    mounts = Path("/proc/mounts").read_text().splitlines()
    resolved = parent.resolve()
    fs = None
    deepest = -1
    for line in mounts:
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = Path(fields[1].replace(r"\040", " "))
        if resolved.is_relative_to(mount) and len(mount.parts) > deepest:
            fs = fields[2]
            deepest = len(mount.parts)
    if fs in {"tmpfs", "ramfs"}:
        raise RuntimeError("choose disk-backed --data-dir, not RAM-backed tmpfs")
    mem_available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if mem_available < 2 * GIB:
        raise RuntimeError("at least 2 GiB currently available RAM is required")


def fresh_directory(path: Path) -> Path:
    # No mkdir(parents=True): only create the final, explicitly named directory.
    # Never reuse a pre-existing directory, file, or symlink.
    if not path.is_absolute():
        path = Path.cwd() / path
    parent = path.parent.resolve(strict=True)
    dest = parent / path.name
    if not path.name or dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Output path already exists or is invalid: {dest}")
    resources_ok(parent)
    dest.mkdir(mode=0o700, exist_ok=False)
    return dest


def configure_workers() -> None:
    for name, value in {
        "POLARS_MAX_THREADS": str(THREADS),
        "OMP_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }.items():
        os.environ[name] = value


def connection(data_dir: Path):
    import duckdb

    con = duckdb.connect()
    spill = data_dir / "spill"
    spill.mkdir(exist_ok=True)
    con.execute(f"SET threads={THREADS}")
    con.execute("SET memory_limit='512MB'")
    con.execute("SET max_temp_directory_size='2GB'")
    con.execute("SET temp_directory=?", [str(spill)])
    return con


def generate_dimension(data_dir: Path) -> tuple[Path, float]:
    dim = data_dir / "dimension.parquet"
    if dim.exists() or dim.is_symlink():
        raise FileExistsError(dim)
    with connection(data_dir) as con:
        t = perf_counter()
        con.execute(
            """COPY (
                 SELECT i::INTEGER customer_id, (i % 100)::SMALLINT region
                 FROM range(?) t(i)
               ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)""",
            [DIM, str(dim)],
        )
        elapsed = perf_counter() - t
    return dim, elapsed


def generate_fact(data_dir: Path, n: int) -> tuple[Path, float]:
    if not 1 <= n <= MAX_ROWS:
        raise ValueError(f"row count must be within 1..{MAX_ROWS}")
    resources_ok(data_dir)
    fact = data_dir / f"fact-{n}.parquet"
    if fact.exists() or fact.is_symlink():
        raise FileExistsError(fact)
    with connection(data_dir) as con:
        t = perf_counter()
        con.execute(
            """COPY (
                 SELECT i::BIGINT row_id,
                        (hash(i) % 100000)::INTEGER customer_id,
                        (hash(i+123456789) % 10000)::INTEGER amount_cents,
                        (hash(i+987654321) % 5)::TINYINT status
                 FROM range(?) t(i)
               ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 122880)""",
            [n, str(fact)],
        )
        elapsed = perf_counter() - t
    return fact, elapsed


def normalized(result):
    return sorted(tuple(int(v) for v in row) for row in result)


def worker(engine: str, fact: Path, dim: Path):
    if engine == "duckdb":
        import duckdb

        con = connection(fact.parent)
        version = duckdb.__version__

        def filter_query():
            return con.execute(FILTER_SQL, [str(fact)]).fetchall()

        def join_query():
            return con.execute(JOIN_SQL, [str(fact), str(dim)]).fetchall()

    elif engine == "polars":
        import polars as pl

        version = pl.__version__

        def filter_query():
            return (
                pl.scan_parquet(fact)
                .filter((pl.col("status") == 1) & (pl.col("amount_cents") >= 5000))
                .group_by("status")
                .agg(pl.len().alias("n"), pl.col("amount_cents").cast(pl.Int64).sum().alias("total"))
                .collect(engine="streaming")
                .rows()
            )

        def join_query():
            return (
                pl.scan_parquet(fact)
                .join(pl.scan_parquet(dim), on="customer_id", how="inner")
                .group_by("region")
                .agg(pl.len().alias("n"), pl.col("amount_cents").cast(pl.Int64).sum().alias("total"))
                .collect(engine="streaming")
                .rows()
            )

    elif engine == "pandas":
        import pandas as pd
        import pyarrow as pa

        version = pd.__version__
        pa.set_cpu_count(THREADS)
        pa.set_io_thread_count(THREADS)

        def filter_query():
            df = pd.read_parquet(fact, columns=["status", "amount_cents"])
            df = df[(df.status == 1) & (df.amount_cents >= 5000)]
            return list(df.groupby("status")["amount_cents"].agg(["count", "sum"]).itertuples())

        def join_query():
            f = pd.read_parquet(fact, columns=["customer_id", "amount_cents"])
            d = pd.read_parquet(dim, columns=["customer_id", "region"])
            df = f.merge(d, on="customer_id", how="inner", validate="many_to_one")
            return list(df.groupby("region")["amount_cents"].agg(["count", "sum"]).itertuples())

    else:
        raise ValueError(engine)

    report = {"engine": engine, "version": version}
    for name, query in [("filter", filter_query), ("join", join_query)]:
        seconds = []
        expected = None
        for _ in range(3):
            start = perf_counter()
            result = normalized(query())
            seconds.append(round(perf_counter() - start, 5))
            if expected is None:
                expected = result
            elif expected != result:
                raise RuntimeError(f"non-repeatable result: {engine}/{name}")
            gc.collect()
        report[name] = {"seconds": seconds, "result": expected}
    # On Linux ru_maxrss is KiB; divide by 1024 to report MiB, not MB.
    report["max_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    if engine == "duckdb":
        con.close()
    return report


def worker_entry(engine: str, fact: Path, dim: Path, channel) -> None:
    try:
        channel.send((True, worker(engine, fact, dim)))
    except Exception:
        channel.send((False, traceback.format_exc()))
    finally:
        channel.close()


def run_worker(engine: str, fact: Path, dim: Path):
    # Spawn isolated processes for RSS and timeout. No public worker path flags:
    # workers only receive files generated by this run.
    ctx = mp.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=worker_entry, args=(engine, fact, dim, send))
    proc.start()
    send.close()
    try:
        if not receive.poll(WORKER_TIMEOUT_SECONDS):
            raise TimeoutError(f"{engine} worker exceeded {WORKER_TIMEOUT_SECONDS}s")
        success, result = receive.recv()
        proc.join(timeout=5)
        if not success:
            raise RuntimeError(result)
        if proc.exitcode != 0:
            raise RuntimeError(f"{engine} worker exit={proc.exitcode}")
        return result
    finally:
        receive.close()
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Must not exist; use existing disk-backed parent.")
    parser.add_argument("--sizes", type=row_count, nargs="+", default=[1_000_000],
                        help="Each fact-row size must be 1..100000000 and unique (default: 1M).")
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("--sizes may not contain repeated sizes")
    # Keep a bounded total so an enormous list of sizes cannot fill the disk.
    if sum(args.sizes) > 116_000_000:
        parser.error("total rows generated across sizes must not exceed 116000000")
    configure_workers()
    data_dir = fresh_directory(args.data_dir)
    dim, dimension_seconds = generate_dimension(data_dir)
    for n in args.sizes:
        fact, generation_seconds = generate_fact(data_dir, n)
        print(json.dumps({
            "size": n,
            "fact_mib": round(fact.stat().st_size / 1024**2, 2),
            "dimension_mib": round(dim.stat().st_size / 1024**2, 2),
            "fact_generation_s": round(generation_seconds, 3),
            "dimension_generation_s": round(dimension_seconds, 3),
        }), flush=True)
        expected = None
        for engine in ["duckdb", "polars"] + (["pandas"] if n <= 10_000_000 else []):
            resources_ok(data_dir)
            data = run_worker(engine, fact, dim)
            parity = [data[q]["result"] for q in ("filter", "join")]
            if expected is None:
                expected = parity
            elif parity != expected:
                raise RuntimeError(f"cross-engine parity mismatch: {n}/{engine}")
            if sum(row[1] for row in parity[1]) != n:
                raise RuntimeError(f"join count mismatch: {n}/{engine}")
            data["size"] = n
            data["parity_ok"] = True
            for q in ("filter", "join"):
                data[q]["result_groups"] = len(data[q]["result"])
                data[q]["rows_counted"] = sum(row[1] for row in data[q]["result"])
                data[q]["amount_total"] = sum(row[2] for row in data[q]["result"])
                del data[q]["result"]
            print(json.dumps(data), flush=True)
    # Generated Parquet files and spill directory are deliberately retained.
    # This script never deletes user files or recursively removes output.


if __name__ == "__main__":
    main()
