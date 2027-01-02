"""Versioned, data-free reusable join-and-aggregate recipe for ParquetEngine.

Bindings are supplied separately as engine-owned dataset IDs. This recipe
does not discover files, load arbitrary code or SQL, or claim file identity.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from duckdb_engine import EngineError, EXACT, INTEGER_BOUNDS, MAX_COLUMNS, MAX_GROUPS, ParquetEngine, SUPPORTED, OPS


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
        return self._run(engine,left_id,right_id)

    def _run(self,engine,left_id,right_id,difference=None):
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
        if difference is not None:
            if (lschema[difference.minuend] not in INTEGER_BOUNDS
                    or rschema[difference.subtrahend] not in INTEGER_BOUNDS):
                raise EngineError("Difference operands require exact integer columns.")
        # The engine is synchronous and single-session. Stage recipe handles
        # privately and remove only ones created by this run on any failure.
        before=set(engine._datasets)
        try:
            l=engine.project(left_id,self.left_columns)
            r=engine.project(right_id,self.right_columns)
            j,report=engine.join_with_report(l.id,r.id,self.keys,self.how,self.cardinality)
            if difference is None:
                aggregate=engine.aggregate(j.id,group_by=self.group_by,
                                           sum_column=self.sum_column,max_groups=self.max_groups)
            else:
                aggregate=engine.aggregate_difference(j.id,minuend=difference.minuend,
                            subtrahend=difference.subtrahend,name=difference.name,
                            group_by=self.group_by,max_groups=self.max_groups)
            return {"input_rows":[left.rows,right.rows],"projected_columns":[len(l.columns),len(r.columns)],
                    "output_columns":[n for n,_ in j.columns],"output_schema":j.columns,"joined_rows":j.rows,
                    "joined_dataset":j.id,"join_check":report,"result":aggregate}
        except BaseException:
            for ident in set(engine._datasets)-before:
                del engine._datasets[ident]
            raise


@dataclass(frozen=True)
class DifferenceRecipe:
    """Version 2: one same-unit left-minus-right integer formula, then sum.

    The caller chooses same-unit operands. Right join keys are not permitted:
    a left join keeps the left key for unmatched rows, not a right key value.
    The output is a bounded aggregate, not a registered derived column.
    """
    join: JoinRecipe
    minuend: str
    subtrahend: str
    name: str

    def __post_init__(self):
        if not isinstance(self.join,JoinRecipe) or self.join.sum_column is not None:
            raise EngineError("Difference recipe needs a checked join without a separate sum.")
        for n in (self.minuend,self.subtrahend,self.name):
            _names([n],"formula field",1)
        if self.minuend not in self.join.left_columns or self.subtrahend not in self.join.right_columns or self.subtrahend in self.join.keys:
            raise EngineError("Choose projected left and non-key right integer fields.")
        if self.name.casefold() in {"row_count","contributing_rows"} or any(self.name.casefold()==n.casefold() for n in self.join.left_columns+self.join.right_columns):
            raise EngineError("Formula name must be distinct from projected fields.")

    @property
    def left_columns(self):
        return self.join.left_columns

    def to_dict(self):
        payload=self.join.to_dict()
        del payload["sum_column"]
        payload.update(version=2,kind="join_difference",
                       difference={"left_column":self.minuend,"right_column":self.subtrahend,"name":self.name})
        return payload

    @classmethod
    def from_dict(cls,data):
        if (not isinstance(data,dict) or type(data.get("version")) is not int
                or data["version"]!=2 or data.get("kind")!="join_difference"
                or "sum_column" in data or not isinstance(data.get("difference"),dict)
                or set(data["difference"])!={"left_column","right_column","name"}):
            raise EngineError("Unsupported or incomplete difference recipe version.")
        base={k:v for k,v in data.items() if k!="difference"}
        base.update(version=1,kind="join_aggregate",sum_column=None)
        d=data["difference"]
        return cls(JoinRecipe.from_dict(base),d["left_column"],d["right_column"],d["name"])

    def run(self,engine,left_id,right_id):
        return self.join._run(engine,left_id,right_id,self)


@dataclass(frozen=True)
class InputFilter:
    """One exact typed predicate on a named input, before matching."""
    side: str
    column: str
    dtype: str
    operator: str
    value: str | bool | None

    def __post_init__(self):
        if self.side not in ("left","right"):
            raise EngineError("Filter must name a left or right input.")
        _names([self.column],"filter column",1)
        if not isinstance(self.dtype,str) or self.dtype not in SUPPORTED:
            raise EngineError("Filter requires an exact supported source type.")
        if not isinstance(self.operator,str):
            raise EngineError("Choose a supported filter operator.")
        op=self.operator
        if op in ("is_null","not_null"):
            if self.value is not None:
                raise EngineError("Null filters do not accept a value.")
        elif op not in OPS:
            raise EngineError("Choose a supported filter operator.")
        elif self.dtype in INTEGER_BOUNDS:
            if not isinstance(self.value,str) or not re.fullmatch(r"[+-]?[0-9]{1,20}",self.value):
                raise EngineError("Integer filters require exact decimal text.")
            lo,hi=INTEGER_BOUNDS[self.dtype]
            if not lo <= int(self.value) <= hi:
                raise EngineError("Integer filter value exceeds the declared type.")
        elif self.dtype=="VARCHAR":
            if op not in ("eq","ne") or not isinstance(self.value,str) or len(self.value)>4096 or "\n" in self.value or "\r" in self.value:
                raise EngineError("Text filters support equality/inequality and at most 4096 single-line characters.")
        elif self.dtype=="BOOLEAN":
            if op not in ("eq","ne") or type(self.value) is not bool:
                raise EngineError("Boolean filters require true or false.")
        else:
            raise EngineError("Floating-point fields only support NULL filters.")

    def to_dict(self):
        return {"side":self.side,"column":self.column,"dtype":self.dtype,
                "operator":self.operator,"value":self.value}

    @classmethod
    def from_dict(cls,data):
        if not isinstance(data,dict) or set(data)!={"side","column","dtype","operator","value"}:
            raise EngineError("Incomplete or unsupported input filter.")
        return cls(**data)

    def apply(self,engine,ident):
        dataset=engine._get(ident)
        if dict(dataset.columns).get(self.column)!=self.dtype:
            raise EngineError("Required filter column or exact type changed.")
        return engine.filter(ident,self.column,self.operator,self.value)


@dataclass(frozen=True)
class FilteredRecipe:
    """Version 3: one or two explicit input-stage filters, then v1/v2."""
    recipe: JoinRecipe | DifferenceRecipe
    filters: tuple[InputFilter,...]

    def __post_init__(self):
        if not isinstance(self.recipe,(JoinRecipe,DifferenceRecipe)):
            raise EngineError("Filtered recipe must contain a version-1 or version-2 recipe.")
        if (not isinstance(self.filters,(list,tuple)) or not 1<=len(self.filters)<=2
                or any(not isinstance(f,InputFilter) for f in self.filters)
                or len({f.side for f in self.filters})!=len(self.filters)):
            raise EngineError("Choose at most one filter per input.")
        object.__setattr__(self,"filters",tuple(sorted(self.filters,key=lambda f: f.side)))

    @property
    def left_columns(self):
        return self.recipe.left_columns

    def to_dict(self):
        return {"version":3,"kind":"filter_inputs_then_join","recipe":self.recipe.to_dict(),
                "filters":[f.to_dict() for f in self.filters]}

    @classmethod
    def from_dict(cls,data):
        if (not isinstance(data,dict) or set(data)!={"version","kind","recipe","filters"}
                or type(data["version"]) is not int or data["version"]!=3
                or data["kind"]!="filter_inputs_then_join" or not isinstance(data["filters"],list)
                or not 1<=len(data["filters"])<=2):
            raise EngineError("Unsupported or incomplete filtered recipe.")
        base=data["recipe"]
        if not isinstance(base,dict) or type(base.get("version")) is not int or base["version"] not in (1,2):
            raise EngineError("Filtered recipe requires a version-1 or version-2 join.")
        return cls(parse_recipe(base),tuple(InputFilter.from_dict(f) for f in data["filters"]))

    def run(self,engine,left_id,right_id):
        if not isinstance(engine,ParquetEngine):
            raise EngineError("Supply a registered ParquetEngine.")
        left,right=engine._get(left_id),engine._get(right_id)
        original=[left.rows,right.rows]
        before=set(engine._datasets)
        try:
            inputs={"left":left,"right":right}
            for f in self.filters:
                inputs[f.side]=f.apply(engine,inputs[f.side].id)
            result=self.recipe.run(engine,inputs["left"].id,inputs["right"].id)
            result["eligible_rows"]=result["input_rows"]
            result["input_rows"]=original
            return result
        except BaseException:
            for ident in set(engine._datasets)-before:
                del engine._datasets[ident]
            raise


def parse_recipe(data):
    if isinstance(data,dict) and type(data.get("version")) is int and data["version"]==3:
        return FilteredRecipe.from_dict(data)
    if isinstance(data,dict) and type(data.get("version")) is int and data["version"]==2:
        return DifferenceRecipe.from_dict(data)
    return JoinRecipe.from_dict(data)
