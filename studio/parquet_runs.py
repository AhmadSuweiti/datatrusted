"""Optional local Parquet recipe runs. One worker, one active run, bounded results."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4

HISTORY=12
MAX_RESULT_BYTES=1_000_000
MAX_CATALOG=32
TERMINAL={"succeeded","blocked","failed"}


class RunRequestError(ValueError):
    def __init__(self,message,status=400):
        super().__init__(message)
        self.status=status


@dataclass(frozen=True)
class Source:
    id:str
    name:str
    files:tuple[Path,...]
    projection:tuple[tuple[str,str],...] | None = None


def _source(entry,base):
    if (not isinstance(entry,dict) or set(entry) not in ({"id","name","files"},{"id","name","files","projection"})
            or not isinstance(entry["id"],str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",entry["id"])
            or not isinstance(entry["name"],str) or not entry["name"].strip() or len(entry["name"])>120
            or not isinstance(entry["files"],list) or not 1<=len(entry["files"])<=128):
        raise RunRequestError("Invalid local catalog source.")
    paths=[]
    for name in entry["files"]:
        if not isinstance(name,str) or not name or any(c in name for c in "*?[]"):
            raise RunRequestError("Catalog accepts explicit local Parquet filenames only.")
        try: path=(base/name).resolve(strict=True)
        except (ValueError,OSError): raise RunRequestError("A catalog file is unavailable.") from None
        if not path.is_file() or path.suffix.lower()!=".parquet" or any(c in str(path) for c in "*?[]"):
            raise RunRequestError("Catalog accepts explicit local Parquet filenames only.")
        paths.append(path)
    if len(set(paths))!=len(paths):
        raise RunRequestError("Catalog source lists a repeated file.")
    projection=None
    if "projection" in entry:
        from duckdb_engine import EngineError, _projection
        raw=entry["projection"]
        if (not isinstance(raw,list) or any(not isinstance(f,dict) or set(f)!={"name","dtype"} for f in raw)):
            raise RunRequestError("Catalog projection requires exact name and dtype entries.")
        try: projection=_projection([(f["name"],f["dtype"]) for f in raw])
        except EngineError as exc: raise RunRequestError(str(exc)) from None
    return Source(entry["id"],entry["name"],tuple(paths),projection)


def load_catalog(path):
    """CLI-only local catalog. Browser requests never supply filenames."""
    path=Path(path).resolve(strict=True)
    if path.stat().st_size>256_000:
        raise RunRequestError("Catalog file exceeds the metadata size limit.")
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError,json.JSONDecodeError,OSError):
        raise RunRequestError("Catalog is not a valid UTF-8 JSON file.") from None
    if not isinstance(data,dict) or set(data)!={"sources"} or not isinstance(data["sources"],list) or not 2<=len(data["sources"])<=MAX_CATALOG:
        raise RunRequestError("Catalog must contain 2–32 explicit source definitions.")
    sources=tuple(_source(x,path.parent) for x in data["sources"])
    if len({s.id for s in sources})!=len(sources):
        raise RunRequestError("Catalog source IDs must be unique.")
    return sources


def demo_catalog():
    """Generate fictional local campaign mapping and exact-value edge fixtures."""
    import duckdb
    owner=TemporaryDirectory(prefix="datatrusted-parquet-demo-")
    root=Path(owner.name).resolve(strict=True)
    queries={
        "orders":("Orders · sample revenue",
                  "SELECT * FROM (VALUES (101::BIGINT,12000::BIGINT,1.0::DOUBLE),(101::BIGINT,7500::BIGINT,NULL::DOUBLE),(102::BIGINT,4500::BIGINT,2.0::DOUBLE),(102::BIGINT,3000::BIGINT,3.0::DOUBLE)) t(campaign_id,amount_cents,quality_signal)"),
        "campaigns":("Campaign mapping · unique",
                     "SELECT * FROM (VALUES (101::BIGINT,'North'),(102::BIGINT,'South')) t(campaign_id,region)"),
        "duplicates":("Campaign mapping · duplicate key",
                      "SELECT * FROM (VALUES (101::BIGINT,'North'),(101::BIGINT,'Extra'),(102::BIGINT,'South')) t(campaign_id,region)"),
        "precision_orders":("Precision fixture · wide integers",
             "SELECT * FROM (VALUES (9007199254740992::BIGINT,9223372036854775807::BIGINT,'NaN'::DOUBLE),(9007199254740992::BIGINT,2::BIGINT,'Infinity'::DOUBLE),(9007199254740993::BIGINT,3::BIGINT,'-Infinity'::DOUBLE),(9007199254740993::BIGINT,NULL::BIGINT,NULL::DOUBLE)) t(campaign_id,amount_cents,quality_signal)"),
        "header_orders":("Exact headers · orders",
                         'SELECT * FROM (VALUES (1::BIGINT,12::BIGINT),(2::BIGINT,7::BIGINT)) t(" Campaign ID ","Ad, spend")'),
        "header_mapping":("Exact headers · mapping",
                          """SELECT * FROM (VALUES (1::BIGINT,'Amman'),(2::BIGINT,'Irbid')) t(" Campaign ID ","مدينة")"""),
        "wide_schema":("Wide schema · 1,000 columns",
                       "SELECT 1::BIGINT AS campaign_id, "+", ".join(f"0::INTEGER AS feature_{i:04d}" for i in range(999))),
        "header_wrong_type":("Exact headers · incompatible mapping",
                             """SELECT * FROM (VALUES ('1','Amman'),('2','Irbid')) t(" Campaign ID ","مدينة")"""),
        "formula_revenue":("Formula fixture · revenue",
                          """SELECT * FROM (VALUES (1::BIGINT,'A',18446744073709551615::UBIGINT),(2,'A',15::UBIGINT),(3,'A',NULL::UBIGINT),(4,'B',7::UBIGINT),(5,'C',3::UBIGINT),(6,'D',10::UBIGINT)) t(id,campaign,revenue_cents)"""),
        "formula_cost":("Formula fixture · costs",
                       """SELECT * FROM (VALUES (1::BIGINT,0::BIGINT),(2,20::BIGINT),(3,20::BIGINT),(4,NULL::BIGINT),(5,3::BIGINT)) t(id,cost_cents)"""),
        "precision_campaigns":("Precision mapping · adjacent IDs",
             "SELECT * FROM (VALUES (9007199254740992::BIGINT,'A'),(9007199254740993::BIGINT,'B')) t(campaign_id,region)"),
    }
    try:
        sources=[]
        with duckdb.connect(config={"threads":2,"memory_limit":"512MB",
              "autoinstall_known_extensions":False,"autoload_known_extensions":False}) as c:
            for ident,(name,sql) in queries.items():
                file=root/(ident+".parquet")
                c.execute(f"COPY ({sql}) TO ? (FORMAT PARQUET)",[str(file)])
                sources.append(Source(ident,name,(file,)))
        return tuple(sources),owner
    except BaseException:
        owner.cleanup()
        raise


DEMO_RECIPE={
    "version":1,"kind":"join_aggregate","left_columns":["campaign_id","amount_cents","quality_signal"],
    "right_columns":["campaign_id","region"],"keys":["campaign_id"],"how":"left",
    "cardinality":"many_to_one","group_by":["campaign_id","region"],
    "sum_column":"amount_cents","max_groups":100,
}


class RunManager:
    def __init__(self,sources,*,demo=False,owner=None,max_rows=200_000_000):
        from duckdb_engine import _int
        import duckdb
        self.engine_version=duckdb.__version__
        self.max_rows=_int(max_rows,"max_rows",1,1_000_000_000)
        self.sources={s.id:s for s in sources}
        self.demo=demo
        self.owner=owner
        self._lock=Lock()
        self._runs=OrderedDict()
        self._active=None
        self._inspecting=False
        self._closed=False
        self._worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="studio-parquet")

    def _new_engine(self):
        """Private construction boundary; production budgets stay fixed."""
        from duckdb_engine import ParquetEngine
        return ParquetEngine(threads=2,memory_mb=512,temp_mb=1024,max_rows=self.max_rows)

    def active(self):
        with self._lock:
            return self._active is not None

    def catalog(self):
        with self._lock:
            return {"enabled":True,"demo":self.demo,
                    "sources":[{"id":s.id,"name":s.name,"files":len(s.files),**({"approved_projection":True} if s.projection is not None else {})} for s in self.sources.values()],
                    "default_recipe":DEMO_RECIPE if self.demo else None,
                    "budget":{"threads":2,"memory_mb":512,"spill_mb":1024,"max_rows":self.max_rows},
                    "active":self._active,
                    "runs":[{k:v for k,v in r.items() if k not in ("result","recipe")} for r in reversed(self._runs.values())]}

    def get(self,ident):
        with self._lock:
            if ident not in self._runs:
                raise RunRequestError("Run not found or expired from local history.",404)
            return dict(self._runs[ident])

    def _terminal_run(self,ident):
        run=self.get(ident)
        if run["status"] not in TERMINAL:
            raise RunRequestError("Wait for this run to finish.",409)
        return run

    def executed_recipe(self,ident):
        """Local recipe definition only; field names may be sensitive."""
        return deepcopy(self._terminal_run(ident)["recipe"])

    def summary(self,ident):
        """Bounded, run-ID-specific, count-only evidence; no labels or cells.

        Explicit allowlist independent of recipe version. An unsuccessful
        attempt has no captured evidence; never copy another run's counts.
        This is not a source identity, full audit, signature or replay proof.
        """
        r=self._terminal_run(ident)
        result=r["result"] if r["status"]=="succeeded" else None
        evidence=None
        timings={"worker_elapsed_ms":r["elapsed_ms"]}
        if result is not None:
            check=result["join_check"]
            # The engine owns these bounded, exact counts; do not expose
            # free-text messages, group keys/values, headers, or any preview.
            allowed_keys=("allowed","rows","unmatched_left","unmatched_right",
                          "left_duplicates","right_duplicates","null_left","null_right",
                          "many_to_many_keys","output_columns")
            aggregate=result["aggregate"]
            contribution_index=next((i for i,f in enumerate(aggregate["fields"])
                                     if f["role"]=="contribution"),None)
            contribution=(sum(row[contribution_index] for row in aggregate["rows"])
                          if contribution_index is not None else None)
            evidence={"input_rows":list(result["input_rows"]),
                      "input_columns":list(result["input_columns"]),
                      "projected_columns":list(result["projected_columns"]),
                      "joined_rows":result["joined_rows"],
                      "join_check":{k:check[k] for k in allowed_keys},
                      "aggregate":{"groups":len(aggregate["rows"]),"exact":aggregate["exact"],
                                   "contributing_rows":contribution}}
            if "eligible_rows" in result:
                evidence["eligible_rows"]=list(result["eligible_rows"])
            timings.update(registration_ms=result["registration_ms"],
                           recipe_ms=result["recipe_ms"],capture_ms=result["capture_ms"])
        return {"summary_version":1,"kind":"datatrusted_studio_run_summary",
                "run_id":r["id"],"outcome":r["status"],
                "created_at":r["created_at"],"started_at":r["started_at"],"completed_at":r["completed_at"],
                "engine":{"name":"duckdb","version":self.engine_version,
                          "budget":{"threads":2,"memory_mb":512,"spill_mb":1024,"max_rows":self.max_rows}},
                "recipe_version":r["recipe"]["version"],"result_published":result is not None,
                "timings_ms":timings,"evidence":evidence}

    def schemas(self,payload):
        """Bounded metadata for two configured sources; never a run approval."""
        from duckdb_engine import EngineError
        if not isinstance(payload,dict) or set(payload)!={"left","right"}:
            raise RunRequestError("Choose two configured sources.")
        ids=(payload["left"],payload["right"])
        if any(not isinstance(i,str) or i not in self.sources for i in ids):
            raise RunRequestError("Choose two configured sources.")
        with self._lock:
            if self._closed: raise RunRequestError("Run service is closed.",503)
            if self._active is not None or self._inspecting:
                raise RunRequestError("Wait for the active recipe or schema inspection.",409)
            self._inspecting=True
        try:
            with self._new_engine() as engine:
                result={}
                for ident in dict.fromkeys(ids):
                    source=self.sources[ident]
                    if any(p.resolve()!=p or not p.is_file() for p in source.files):
                        raise EngineError("A configured Parquet path changed; restart with a verified catalog.")
                    dataset=engine.register_files(source.files,projection=source.projection)
                    engine._check(dataset._sources)
                    result[ident]={"fields":[{"name":n,"dtype":t} for n,t in dataset.columns]}
                return result
        except EngineError as exc:
            raise RunRequestError(str(exc)) from None
        finally:
            with self._lock:
                self._inspecting=False

    def _run_source_label(self,ident):
        source=self.sources[ident]
        # Local history must distinguish otherwise identical display labels.
        if sum(other.name==source.name for other in self.sources.values())>1:
            return f"{source.name} [{ident}]"
        return source.name

    def start(self,payload):
        from duckdb_engine import EngineError
        from join_recipe import parse_recipe
        if not isinstance(payload,dict) or set(payload)!={"left","right","recipe"}:
            raise RunRequestError("Choose two catalog sources and a versioned recipe.")
        a,b=payload["left"],payload["right"]
        if not isinstance(a,str) or not isinstance(b,str) or a==b or a not in self.sources or b not in self.sources:
            raise RunRequestError("Choose two different configured catalog sources.")
        try: spec=parse_recipe(payload["recipe"])
        except EngineError as exc: raise RunRequestError(str(exc)) from None
        with self._lock:
            if self._closed: raise RunRequestError("Run service is closed.",503)
            if self._active is not None or self._inspecting: raise RunRequestError("One recipe or schema inspection is already running.",409)
            while len(self._runs)>=HISTORY:
                self._runs.popitem(last=False)
            ident=uuid4().hex
            run={"id":ident,"status":"queued","phase":"Queued",
                 "created_at":datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "left":self._run_source_label(a),"right":self._run_source_label(b),
                 "recipe":spec.to_dict(),"result":None}
            self._runs[ident]=run
            self._active=ident
            try: self._worker.submit(self._execute,ident,self.sources[a],self.sources[b],spec)
            except RuntimeError:
                del self._runs[ident];self._active=None
                raise RunRequestError("Could not start the local worker.",503) from None
            return dict(run)

    def _phase(self,ident,phase):
        with self._lock:
            self._runs[ident].update(status="running",phase=phase)

    def _execute(self,ident,left,right,spec):
        from duckdb_engine import EngineError
        start=perf_counter()
        with self._lock:
            self._runs[ident]["started_at"]=datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        status="failed"; error=None; captured=None
        try:
            captured=self._run_recipe(ident,left,right,spec)
            # Validate the exact complete wire result before publishing.
            if len(json.dumps(captured,allow_nan=False).encode("utf-8"))>MAX_RESULT_BYTES:
                raise EngineError("The bounded result exceeds the Studio display budget; refine the recipe.")
            status="succeeded"
        except EngineError as exc:
            status="failed" if exc.__cause__ is not None else "blocked"
            error=str(exc)
        except Exception:
            error="Recipe execution failed; no result was published."
        finally:
            with self._lock:
                self._runs[ident].update(status=status,phase=status.capitalize(),
                     completed_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                     elapsed_ms=round((perf_counter()-start)*1000,2),
                     result=captured if status=="succeeded" else None)
                if error is not None: self._runs[ident]["error"]=error
                self._active=None

    def _run_recipe(self,ident,left,right,spec):
        from duckdb_engine import EngineError,_fingerprint
        from duckdb_wire import aggregate_wire,preview_wire
        # New engine every run, owned exclusively by the background worker.
        # A repeat run cannot exhaust the Python handle registry. Capture
        # the exact small result, not a lazy join handle that can rerun later.
        self._phase(ident,"Registering Parquet sources")
        initial={}
        for p in (*left.files,*right.files):
            if p.resolve()!=p or not p.is_file():
                raise EngineError("A configured Parquet path changed; restart with a verified catalog.")
            initial[p]=_fingerprint(p)
        with self._new_engine() as engine:
            t=perf_counter()
            l=engine.register_files(left.files,projection=left.projection); r=engine.register_files(right.files,projection=right.projection)
            registration_ms=round((perf_counter()-t)*1000,2)
            if any(initial.get(s.path)!=s.fingerprint for s in (*l._sources,*r._sources)):
                raise EngineError("A configured source changed during registration.")
            self._phase(ident,"Checking keys and executing recipe")
            t=perf_counter()
            executed=spec.run(engine,l.id,r.id)
            recipe_ms=round((perf_counter()-t)*1000,2)
            self._phase(ident,"Capturing bounded result")
            t=perf_counter()
            # Captured during execution, not a later query into the joined data.
            preview=preview_wire(l.columns,engine.preview(l.id,list(spec.left_columns[:32]),limit=40))
            aggregate=aggregate_wire(executed["output_schema"],executed["result"])
            if any(_fingerprint(p)!=fingerprint for p,fingerprint in initial.items()):
                raise EngineError("A configured source changed during execution.")
            capture_ms=round((perf_counter()-t)*1000,2)
            return {"input_rows":executed["input_rows"],**({"eligible_rows":executed["eligible_rows"]} if "eligible_rows" in executed else {}),"input_columns":[len(l.columns),len(r.columns)],
                    "projected_columns":executed["projected_columns"],"joined_rows":executed["joined_rows"],
                    "join_check":executed["join_check"],"aggregate":aggregate,"left_preview":preview,
                    "registration_ms":registration_ms,"recipe_ms":recipe_ms,"capture_ms":capture_ms}

    def close(self):
        with self._lock:
            if self._closed: return
            self._closed=True
        self._worker.shutdown(wait=True)
        if self.owner is not None:
            self.owner.cleanup()
