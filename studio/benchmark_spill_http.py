"""Synthetic guarded spill/recovery rehearsal, using the real Studio worker.

Test-only 128 MB buffer and 256 MB / zero scratch limits; production defaults
are unchanged. Selective DuckDB 2.0.1 metrics are private to this benchmark,
never included in ordinary run exports. No raw profile or exception text
is retained. Generated synthetic Parquet files stay in the supplied fresh
directory; engine-owned scratch directories must be removed after each run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
from threading import Thread
from time import perf_counter,sleep
from urllib.request import ProxyHandler,Request,build_opener

import duckdb
from duckdb_engine import EngineError,ParquetEngine
from parquet_runs import RunManager,Source
from server import StudioServer

ROWS=3_000_000
SPILL_MB=256
BUFFER_MB=128
RECIPE={"version":1,"kind":"join_aggregate","left_columns":["id","amount"],
        "right_columns":["id","region"],"keys":["id"],"how":"inner",
        "cardinality":"one_to_one","group_by":["region"],"sum_column":"amount","max_groups":100}


class MeasuredEngine(ParquetEngine):
    """Synthetic-only instrumentation on the actual guarded query boundary."""
    def __init__(self,spill_mb):
        super().__init__(threads=2,memory_mb=BUFFER_MB,temp_mb=spill_mb)
        self.path=Path(self._temp.name)
        self.free_bytes=shutil.disk_usage(self.path).free
        self.profile=self.path/"metrics.json"
        self.metrics=[]
        self.resource_errors=0
        try:
            if self.free_bytes < max(64*1024**2,spill_mb*1024**2):
                raise RuntimeError("Insufficient free space on actual worker scratch volume for this rehearsal.")
            self._con.execute("SET tracked_metrics=['system.peak_temp_dir_size','system.peak_buffer_memory']")
            self._con.execute("SET enable_profiling='json'")
            self._con.execute("SET profiling_output=?",[str(self.profile)])
        except BaseException:
            self.close()
            raise

    def _run(self,sql,params,sources):
        self.profile.unlink(missing_ok=True)
        try:
            result=super()._run(sql,params,sources)
        except EngineError as exc:
            if isinstance(exc.__cause__,duckdb.OutOfMemoryException):
                self.resource_errors+=1
            raise
        else:
            # Only successful completed query metrics. Some metadata
            # statements do not emit a profile; do not confuse that with 0.
            if self.profile.exists():
                system=json.loads(self.profile.read_text(encoding="utf-8")).get("system",{})
                values=(system.get("peak_temp_dir_size"),system.get("peak_buffer_memory"))
                if all(type(n) is int and n>=0 for n in values):
                    self.metrics.append(values)
            return result
        finally:
            self.profile.unlink(missing_ok=True)

    def observation(self):
        return {"profiled_queries":len(self.metrics),
            "max_observed_query_temp_bytes":max((p[0] for p in self.metrics),default=None),
            "max_observed_query_buffer_bytes":max((p[1] for p in self.metrics),default=None),
            "scratch_free_bytes_at_open":self.free_bytes,
            "typed_resource_errors":self.resource_errors,
            "scratch_removed":not self.path.exists()}


class RehearsalManager(RunManager):
    """An internal test fixture, not a browser/CLI resource-setting API."""
    def __init__(self,sources):
        super().__init__(sources)
        self.spill_mb=SPILL_MB
        self.engines=[]

    def _new_engine(self):
        engine=MeasuredEngine(self.spill_mb)
        self.engines.append(engine)
        return engine


def rehearse(root):
    root=Path(root).resolve(strict=True)
    if shutil.disk_usage(root).free < 128*1024**2:
        raise RuntimeError("Insufficient free space for synthetic fixture.")
    started=perf_counter()
    with duckdb.connect(config={"threads":2,"memory_limit":"512MB",
                                "autoload_known_extensions":False,"autoinstall_known_extensions":False}) as c:
        for size,prefix in ((ROWS,"large"),(100,"small")):
            for side,k in (("left",1000003),("right",1000033)):
                path=root/f"{prefix}-{side}.parquet"
                if path.exists():raise ValueError("Fresh synthetic file paths required.")
                # Modular multipliers are coprime to these fixed sizes:
                # deterministic permutations of unique integer keys.
                base=f"SELECT ((i*{k})%{size})::BIGINT id FROM range({size}) t(i)"
                cols="id,(id%1000)::INTEGER amount" if side=="left" else "id,(id%8)::INTEGER region"
                c.execute(f"COPY (SELECT {cols} FROM ({base})) TO ? (FORMAT PARQUET,COMPRESSION ZSTD)",[str(path)])
    generation=perf_counter()-started
    sources=[Source(f"{prefix}-{side}",f"{prefix} {side}",(root/f"{prefix}-{side}.parquet",))
             for prefix in ("large","small") for side in ("left","right")]
    manager=RehearsalManager(sources)
    with StudioServer(0,runs=manager) as server:
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        opener=build_opener(ProxyHandler({}))
        def http(path,body=None):
            req=Request(base+path,data=None if body is None else json.dumps(body).encode(),
                        headers={"Content-Type":"application/json","X-Datatrusted-Studio":"1"})
            with opener.open(req,timeout=15) as response:return response.status,json.load(response)
        def run(prefix):
            t=perf_counter()
            before=len(manager.engines)
            status,r=http("/api/parquet/runs",{"left":f"{prefix}-left","right":f"{prefix}-right","recipe":RECIPE})
            assert status==202
            for _ in range(1200):
                _,r=http("/api/parquet/runs/"+r["id"])
                if r["status"] in ("succeeded","failed","blocked"):
                    assert len(manager.engines)==before+1, "Synthetic engine initialization failed."
                    return r,round(perf_counter()-t,5),manager.engines[-1].observation()
                sleep(.025)
            raise RuntimeError("Synthetic run did not finish.")
        def verify(r,size,oracle):
            assert r["status"]=="succeeded",r.get("error")
            data=r["result"]
            assert data["input_rows"]==[size,size] and data["joined_rows"]==size
            check=data["join_check"]
            assert check["allowed"] and all(check[key]==0 for key in
                ("unmatched_left","unmatched_right","left_duplicates","right_duplicates","null_left","null_right"))
            assert {tuple(x) for x in data["aggregate"]["rows"]}==oracle
        try:
            good,good_s,good_stats=run("large")
            oracle={(g,ROWS//8,str((ROWS//8)*(496+g))) for g in range(8)}
            verify(good,ROWS,oracle)
            measured=good_stats["max_observed_query_temp_bytes"]
            assert type(measured) is int and 0<measured<=SPILL_MB*1_000_000,good_stats
            assert good_stats["scratch_removed"] and good_stats["typed_resource_errors"]==0
            manager.spill_mb=0
            failed,failed_s,failed_stats=run("large")
            assert failed["status"]=="failed" and failed["result"] is None
            assert failed["error"]=="Memory or temporary storage budget exhausted; narrow or partition the inputs and retry."
            assert failed_stats["typed_resource_errors"]==1 and failed_stats["scratch_removed"]
            assert http("/api/parquet/runs/"+good["id"])[1]==good
            _,failure_summary=http("/api/parquet/runs/"+failed["id"]+"/summary")
            assert not failure_summary["result_published"] and failure_summary["evidence"] is None
            recovered,recovery_s,recovered_stats=run("small")
            small={(g,len(range(g,100,8)),str(sum(range(g,100,8)))) for g in range(8)}
            verify(recovered,100,small)
            assert recovered_stats["scratch_removed"] and recovered_stats["typed_resource_errors"]==0
            assert http("/api/parquet/runs/"+good["id"])[1]==good
        finally:server.shutdown();thread.join(timeout=3)
    return {"versions":{"python":platform.python_version(),"duckdb":duckdb.__version__},
        "threads":2,"test_buffer_mb":BUFFER_MB,"rows_per_large_input":ROWS,
        "source_bytes":[(root/f"large-{side}.parquet").stat().st_size for side in ("left","right")],
        "generation_seconds":round(generation,5),"cache":"after generation; not cold cache",
        "success":{"test_spill_mb":SPILL_MB,"http_seconds":good_s,"worker_ms":good["elapsed_ms"],
            "groups":good["result"]["aggregate"]["rows"],"joined_rows":ROWS,**good_stats},
        "failure":{"test_spill_mb":0,"http_seconds":failed_s,"worker_ms":failed["elapsed_ms"],
            "outcome":failed["status"],"result_published":False,"scratch_removed":failed_stats["scratch_removed"],
            "typed_resource_errors":failed_stats["typed_resource_errors"],
            "previous_result_preserved":True},
        "recovery":{"test_spill_mb":0,"http_seconds":recovery_s,"worker_ms":recovered["elapsed_ms"],
            "joined_rows":100,**recovered_stats},
        "reference_verified":True,"profiling":"selective metrics enabled; no raw profiles retained"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",required=True,type=Path)
    args=parser.parse_args()
    path=args.data_dir.absolute()
    if path.exists() or path.is_symlink() or any(c in str(path) for c in "*?[]"):
        parser.error("data-dir must be fresh and literal.")
    path.mkdir(mode=0o700)
    print(json.dumps(rehearse(path),allow_nan=False))


if __name__=="__main__":
    main()
