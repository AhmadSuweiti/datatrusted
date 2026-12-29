"""Versioned, data-free reusable join-and-aggregate recipe for ParquetEngine.

Bindings are supplied separately as engine-owned dataset IDs. This recipe
does not discover files, load arbitrary code or SQL, or claim file identity.
"""
from __future__ import annotations

from dataclasses import dataclass

from duckdb_engine import EngineError, EXACT, INTEGER_BOUNDS, MAX_COLUMNS, MAX_GROUPS, ParquetEngine


def _names(values, name, maximum, *, empty=False):
    if (not isinstance(values,(tuple,list)) or not (0 if empty else 1)<=len(values)<=maximum
            or any(not isinstance(n,str) or not n.strip() or len(n)>160 for n in values)
            or len({n.casefold() for n in values})!=len(values)):
        raise EngineError(f"{name} must be explicit distinct column names.")
    return tuple(values)


@dataclass(frozen=True)
class JoinRecipe:
    """Project, exact checked join, then bounded integer aggregation.

    This is a versioned recipe definition, not a source manifest or an audit
    approval. Run with caller-bound registered inputs to create lazy handles.
    """
    left_columns: tuple[str,...]
    right_columns: tuple[str,...]
    keys: tuple[str,...]
    how: str
    cardinality: str
    group_by: tuple[str,...]
    sum_column: str | None = None
    max_groups: int = MAX_GROUPS

    def __post_init__(self):
        for field,limit,empty in [
            ("left_columns",MAX_COLUMNS,False),("right_columns",MAX_COLUMNS,False),
            ("keys",8,False),("group_by",8,True),
        ]:
            object.__setattr__(self,field,_names(getattr(self,field),field,limit,empty=empty))
        if self.how not in ("left","inner") or self.cardinality not in ("one_to_one","many_to_one","one_to_many"):
            raise EngineError("Unsupported join type or cardinality.")
        if not set(self.keys)<=set(self.left_columns) or not set(self.keys)<=set(self.right_columns):
            raise EngineError("Both projections must include every join key.")
        # Disallow ambiguous non-key payload names in reusable recipes. A
        # future schema-cast/rename recipe can make those choices explicitly.
        left=set(self.left_columns);right=set(self.right_columns)
        nonkey_right=right-set(self.keys)
        if {n.casefold() for n in left} & {n.casefold() for n in nonkey_right}:
            raise EngineError("Projected payload names overlap; choose explicit distinct output names.")
        output=left|right
        if len(output)>MAX_COLUMNS or not set(self.group_by)<=output:
            raise EngineError("Group fields must exist in the projected output within its width limit.")
        if self.sum_column is not None and (not isinstance(self.sum_column,str) or self.sum_column not in output):
            raise EngineError("Sum field must exist in the projected output.")
        if type(self.max_groups) is not int or not 1<=self.max_groups<=MAX_GROUPS:
            raise EngineError("Invalid bounded group limit.")

    def to_dict(self):
        return {
            "version": 1, "kind": "join_aggregate",
            "left_columns":list(self.left_columns),"right_columns":list(self.right_columns),
            "keys":list(self.keys),"how":self.how,"cardinality":self.cardinality,
            "group_by":list(self.group_by),"sum_column":self.sum_column,"max_groups":self.max_groups,
        }

    @classmethod
    def from_dict(cls,data):
        required={"version","kind","left_columns","right_columns","keys","how",
                  "cardinality","group_by","sum_column","max_groups"}
        if (not isinstance(data,dict) or set(data)!=required
                or type(data["version"]) is not int or data["version"]!=1
                or data["kind"]!="join_aggregate"):
            raise EngineError("Unsupported or incomplete join recipe version.")
        return cls(**{k:v for k,v in data.items() if k not in ("version","kind")})

    def run(self,engine:ParquetEngine,left_id:str,right_id:str):
        """Apply to two registered inputs; fail closed without leftover handles."""
        if not isinstance(engine,ParquetEngine):
            raise EngineError("Supply a registered ParquetEngine.")
        left,right=engine._get(left_id),engine._get(right_id)
        lschema=dict(engine._columns(left,self.left_columns))
        rschema=dict(engine._columns(right,self.right_columns))
        combined=lschema|rschema
        if any(combined[name] not in EXACT for name in self.group_by):
            raise EngineError("Recipe group fields require exact scalar types.")
        if self.sum_column is not None and combined[self.sum_column] not in INTEGER_BOUNDS:
            raise EngineError("Recipe sum requires an exact integer column.")
        # The engine is synchronous and single-session. Stage recipe handles
        # privately and remove only ones created by this run on any failure.
        before=set(engine._datasets)
        try:
            l=engine.project(left_id,self.left_columns)
            r=engine.project(right_id,self.right_columns)
            j,report=engine.join_with_report(l.id,r.id,self.keys,self.how,self.cardinality)
            aggregate=engine.aggregate(j.id,group_by=self.group_by,
                                       sum_column=self.sum_column,max_groups=self.max_groups)
            return {"input_rows":[left.rows,right.rows],"projected_columns":[len(l.columns),len(r.columns)],
                    "output_columns":[n for n,_ in j.columns],"output_schema":j.columns,"joined_rows":j.rows,
                    "joined_dataset":j.id,"join_check":report,"result":aggregate}
        except BaseException:
            for ident in set(engine._datasets)-before:
                del engine._datasets[ident]
            raise
