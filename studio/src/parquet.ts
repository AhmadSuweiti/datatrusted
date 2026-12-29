type Recipe = {version:1;kind:"join_aggregate";left_columns:string[];right_columns:string[];keys:string[];
  how:string;cardinality:string;group_by:string[];sum_column:string|null;max_groups:number};
type Field = {name:string;dtype:string;encoding:string;role?:string};
type Cell = string|number|boolean|null|{non_finite:string};
type Table = {fields:Field[];rows:Cell[][]};
type Check = {allowed:boolean;rows:number;unmatched_left:number;unmatched_right:number;left_duplicates:number;right_duplicates:number};
type Result = {input_rows:number[];input_columns:number[];projected_columns:number[];joined_rows:number;
  join_check:Check;aggregate:Table;left_preview:Table;registration_ms:number;recipe_ms:number;capture_ms:number};
type Run = {id:string;status:string;phase:string;left:string;right:string;created_at:string;recipe?:Recipe;
  elapsed_ms?:number;error?:string;result?:Result|null};
type Catalog = {enabled:boolean;demo:boolean;sources:{id:string;name:string;files:number}[];
  default_recipe:Recipe|null;budget:{threads:number;memory_mb:number;spill_mb:number;max_rows:number};
  active:string|null;runs:Run[]};
const $ = <T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const el = <K extends keyof HTMLElementTagNameMap>(tag:K,text="",css="")=>{const n=document.createElement(tag);n.textContent=text;if(css)n.className=css;return n;};
const val=(id:string)=>$<HTMLInputElement|HTMLSelectElement>(id).value;
const set=(id:string,v:string)=>{$<HTMLInputElement|HTMLSelectElement>(id).value=v;};
const names=(id:string)=>val(id).split(",").map(s=>s.trim()).filter(Boolean);
const fmt=(n:number)=>n.toLocaleString();
const terminal=(r:Run)=>["succeeded","blocked","failed"].includes(r.status);
let catalog:Catalog;
let watching="";
let busy=false;
let displayed="";
let timer:number|undefined;
function note(text="",error=false){const n=$("notice");n.textContent=text;n.className=text?(error?"notice error":"notice"):"";}
class HttpError extends Error {constructor(public status:number,message:string){super(message);}}
async function request<T>(path:string,body?:object):Promise<T>{
 const r=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Datatrusted-Studio":"1"},body:JSON.stringify(body)});
 const data=await r.json();if(!r.ok)throw new HttpError(r.status,data.error||"Request failed.");return data as T;
}
function readRecipe():Recipe{return {version:1,kind:"join_aggregate",left_columns:names("left-columns"),right_columns:names("right-columns"),
 keys:names("keys"),how:val("how"),cardinality:val("cardinality"),group_by:names("group-by"),sum_column:val("sum-column").trim()||null,
 max_groups:Number(val("max-groups"))};}
function fillRecipe(r:Recipe){set("left-columns",r.left_columns.join(", "));set("right-columns",r.right_columns.join(", "));
 set("keys",r.keys.join(", "));set("how",r.how);set("cardinality",r.cardinality);set("group-by",r.group_by.join(", "));
 set("sum-column",r.sum_column||"");set("max-groups",String(r.max_groups));}
function controls(flag:boolean){busy=flag;for(const n of $("large-form").querySelectorAll<HTMLInputElement|HTMLSelectElement|HTMLButtonElement>("input,select,button"))n.disabled=flag;}
function table(target:string,data:Table){
 const root=$(target);root.replaceChildren();
 const table=el("table"),head=el("thead"),row=el("tr");
 for(const f of data.fields){const name=f.role==="count"?"Row count":f.role==="sum"?"Sum · "+f.name:f.name;const th=el("th",name);th.append(el("small",f.dtype+(f.encoding==="decimal_string"?" · exact":"")));row.append(th);}
 head.append(row);table.append(head);
 const body=el("tbody");
 for(const r of data.rows){const tr=el("tr");r.forEach((v,i)=>{
   if(v===null){tr.append(el("td","NULL","null"));return;}
   if(typeof v==="object"){tr.append(el("td",v.non_finite,"cell-nonfinite"));return;}
   // Decimal-string cells are exact; never use Number() or locale rounding.
   const td=el("td",String(v),data.fields[i]?.encoding==="decimal_string"?"cell-exact":"");td.title=String(v);tr.append(td);
 });body.append(tr);}table.append(body);root.append(table);
 if(data.rows.length===0)root.append(el("p","No matching rows.","help"));
}
function metric(name:string,value:string,detail=""){const card=el("div","","metric");card.append(el("span",name,"metric-label"),el("strong",value,"metric-value"));if(detail)card.append(el("small",detail));return card;}
function result(r:Run){
 const v=r.result;if(!v)return;
 displayed=r.id;
 $("result-badge").textContent="Checked · "+fmt(v.aggregate.rows.length)+" groups";
 $("result-note").textContent=r.left+" → "+r.right+" · "+fmt(v.joined_rows)+" joined rows · Result from "+r.created_at;
 table("aggregate-table",v.aggregate);table("preview-table",v.left_preview);
 $("preview-note").textContent="Captured left input during this run. Unordered preview of selected columns; NULL differs from NaN/Infinity.";
}
function status(r:Run){
 const root=$("run-status");root.replaceChildren(el("strong",r.phase,r.status==="blocked"||r.status==="failed"?"status-error":r.status==="succeeded"?"good-text":""),
   el("small",r.left+" → "+r.right));
 if(r.error)root.append(el("p",r.error,"status-error"));
 const evidence=$("run-evidence");evidence.replaceChildren();
 if(r.status==="succeeded"&&r.result){
   const v=r.result,c=v.join_check,metrics=el("div","","run-metrics");
   metrics.append(metric("LEFT / RIGHT ROWS",v.input_rows.map(fmt).join(" / ")),metric("JOINED ROWS",fmt(v.joined_rows)),
     metric("PROJECTED COLUMNS",v.projected_columns.map(fmt).join(" / ")),metric("RECIPE",fmt(v.recipe_ms)+" ms","Checks + join + aggregation"),
     metric("REGISTER",fmt(v.registration_ms)+" ms","Input schema and counts"),metric("CAPTURE",fmt(v.capture_ms)+" ms","Bounded result + preview"));
   evidence.append(metrics,el("p","Unmatched rows: "+fmt(c.unmatched_left)+" left / "+fmt(c.unmatched_right)+" right. Duplicate key rows: "+fmt(c.left_duplicates)+" left / "+fmt(c.right_duplicates)+" right.","help"));
   result(r);
 }else if((r.status==="blocked"||r.status==="failed")&&displayed){
   evidence.append(el("p","No result from this attempt. The last displayed successful result is preserved below.","help"));
 }
}
function renderHistory(){
 const root=$("history");root.replaceChildren();
 for(const r of catalog.runs){
   const button=el("button","","dataset history-entry");button.type="button";
   const content=el("span","","dataset-content");content.append(el("strong",r.status.toUpperCase()),el("small",r.left+" → "+r.right));
   button.append(content);button.disabled=busy;button.addEventListener("click",()=>void showHistory(r.id));root.append(button);
 }
}
async function showHistory(id:string){try{status(await request<Run>("/api/parquet/runs/"+id));}catch(e){note(e instanceof Error?e.message:"Run unavailable.",true);}}
async function refresh(){catalog=await request<Catalog>("/api/parquet");if(catalog.enabled)renderHistory();}
async function poll(id:string){
 if(watching!==id)return;
 try{
   const r=await request<Run>("/api/parquet/runs/"+id);status(r);
   if(terminal(r)){watching="";
     try{await refresh();}catch{/* The verified run status remains valid. */}
     controls(false);renderHistory();
     note(r.status==="succeeded"?"Recipe completed.":r.error||"No result published.",r.status!=="succeeded");return;}
   timer=window.setTimeout(()=>void poll(id),350);
 }catch(e){note(e instanceof Error?e.message:"Status unavailable.",true);
   if(e instanceof HttpError&&e.status===404){watching="";controls(false);await refresh();return;}
   timer=window.setTimeout(()=>void poll(id),1000);}
}
async function initialize(){
 try{
  await refresh();
  $("disabled").hidden=catalog.enabled;$("large-workspace").hidden=!catalog.enabled;
  if(!catalog.enabled)return;
  $("demo-explanation").hidden=!catalog.demo;
  $("budget").textContent=fmt(catalog.budget.threads)+" threads · "+fmt(catalog.budget.memory_mb)+" MB engine buffer · "+fmt(catalog.budget.spill_mb)+" MB spill limit.";
  for(const id of ["left-source","right-source"]){$(id).replaceChildren();for(const source of catalog.sources){const option=el("option",source.name);option.value=source.id;$(id).append(option);}}
  if(catalog.sources[1])set("right-source",catalog.sources[1].id);
  if(catalog.default_recipe)fillRecipe(catalog.default_recipe);
  const last=catalog.runs.find(r=>r.status==="succeeded");if(last)result(await request<Run>("/api/parquet/runs/"+last.id));
  if(catalog.active){watching=catalog.active;controls(true);renderHistory();void poll(watching);}
  else if(catalog.runs[0])status(await request<Run>("/api/parquet/runs/"+catalog.runs[0].id));
 }catch(e){note(e instanceof Error?e.message:"Could not load local catalog.",true);}
}
$("large-form").addEventListener("submit",e=>{
 e.preventDefault();if(busy)return;controls(true);renderHistory();note("Submitting checked recipe…");
 void(async()=>{try{
  const run=await request<Run>("/api/parquet/runs",{left:val("left-source"),right:val("right-source"),recipe:readRecipe()});
  watching=run.id;status(run);void poll(run.id);
 }catch(err){controls(false);note(err instanceof Error?err.message:"Recipe request failed.",true);await refresh();if(catalog?.active){watching=catalog.active;controls(true);void poll(watching);}}})();
});
$("download").addEventListener("click",()=>{const blob=new Blob([JSON.stringify(readRecipe(),null,2)],{type:"application/json"});
 const url=URL.createObjectURL(blob),a=el("a");a.href=url;a.download="datatrusted-join-recipe.json";a.click();window.setTimeout(()=>URL.revokeObjectURL(url),1000);});
$("load").addEventListener("click",()=>$<HTMLInputElement>("load-file").click());
$("load-file").addEventListener("change",e=>{const input=e.target as HTMLInputElement,file=input.files?.[0];if(!file||busy)return;
 void(async()=>{try{
   if(file.size>64_000)throw Error("Recipe file exceeds 64 KB.");
   const data=JSON.parse(await file.text()) as Recipe;
   const fields=["version","kind","left_columns","right_columns","keys","how","cardinality","group_by","sum_column","max_groups"];
   if(!data||typeof data!=="object"||Object.keys(data).length!==fields.length||fields.some(k=>!Object.prototype.hasOwnProperty.call(data,k))||data.version!==1||data.kind!=="join_aggregate"||
        ![data.left_columns,data.right_columns,data.keys,data.group_by].every(x=>Array.isArray(x)&&x.every(n=>typeof n==="string"&&!n.includes(",")))||
        !["left","inner"].includes(data.how)||!["one_to_one","many_to_one","one_to_many"].includes(data.cardinality)||
        (data.sum_column!==null&&typeof data.sum_column!=="string")||!Number.isInteger(data.max_groups)||data.max_groups<1||data.max_groups>1000)
      throw Error("Unsupported recipe file or comma-containing column name.");
   fillRecipe(data);note("Recipe loaded. Choose the catalog sources before running.");
 }catch(err){note(err instanceof Error?err.message:"Invalid recipe.",true);}finally{input.value="";}})();
});
window.addEventListener("pagehide",()=>{if(timer!==undefined)window.clearTimeout(timer);watching="";});
void initialize();
export {};
