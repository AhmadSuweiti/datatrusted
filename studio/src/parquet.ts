type RecipeBase = {left_columns:string[];right_columns:string[];keys:string[];
  how:string;cardinality:string;group_by:string[];max_groups:number};
type Recipe = RecipeBase & ({version:1;kind:"join_aggregate";sum_column:string|null} |
 {version:2;kind:"join_difference";difference:{left_column:string;right_column:string;name:string}});
type Field = {name:string;dtype:string;encoding:string;role?:string};
type Cell = string|number|boolean|null|{non_finite:string};
type Table = {fields:Field[];rows:Cell[][]};
type Check = {allowed:boolean;rows:number;unmatched_left:number;unmatched_right:number;left_duplicates:number;right_duplicates:number};
type Result = {input_rows:number[];input_columns:number[];projected_columns:number[];joined_rows:number;
  join_check:Check;aggregate:Table;left_preview:Table;registration_ms:number;recipe_ms:number;capture_ms:number};
type Run = {id:string;status:string;phase:string;left:string;right:string;created_at:string;recipe?:Recipe;
  elapsed_ms?:number;error?:string;result?:Result|null};
type Catalog = {enabled:boolean;demo:boolean;sources:{id:string;name:string;files:number;approved_projection?:boolean}[];
  default_recipe:Recipe|null;budget:{threads:number;memory_mb:number;spill_mb:number;max_rows:number};
  active:string|null;runs:Run[]};
const $ = <T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const el = <K extends keyof HTMLElementTagNameMap>(tag:K,text="",css="")=>{const n=document.createElement(tag);n.textContent=text;if(css)n.className=css;return n;};
const val=(id:string)=>$<HTMLInputElement|HTMLSelectElement>(id).value;
const set=(id:string,v:string)=>{$<HTMLInputElement|HTMLSelectElement>(id).value=v;};
type Column = {name:string;dtype:string};
const pickerIds=["left-columns","right-columns","keys","group-by","sum-column","minuend","subtrahend"] as const;
type Picker = typeof pickerIds[number];
const selected:Record<Picker,string[]>={"left-columns":[],"right-columns":[],"keys":[],"group-by":[],"sum-column":[],"minuend":[],"subtrahend":[]};
const names=(id:Picker)=>[...selected[id]];
const limits:Record<Picker,number>={"left-columns":1024,"right-columns":1024,"keys":8,"group-by":8,"sum-column":1,"minuend":1,"subtrahend":1};
const integers=new Set(["TINYINT","SMALLINT","INTEGER","BIGINT","UTINYINT","USMALLINT","UINTEGER","UBIGINT"]);
const exact=(c:Column)=>integers.has(c.dtype)||["VARCHAR","BOOLEAN"].includes(c.dtype);
let schemas:Record<string,{fields:Column[]}>={};
let schemaReady=false;
function sourceFields(id:string):Column[]{return schemas[val(id)]?.fields??[];}
function candidates(id:Picker):Column[]{
 const l=sourceFields("left-source"),r=sourceFields("right-source");
 if(id==="left-columns")return l;
 if(id==="right-columns")return r;
 const lp=l.filter(c=>selected["left-columns"].includes(c.name)),rp=r.filter(c=>selected["right-columns"].includes(c.name));
 if(id==="keys")return lp.filter(c=>exact(c)&&rp.some(d=>d.name===c.name&&d.dtype===c.dtype));
 if(id==="minuend")return lp.filter(c=>integers.has(c.dtype));
 if(id==="subtrahend")return rp.filter(c=>integers.has(c.dtype)&&!selected.keys.includes(c.name));
 const output=[...lp,...rp.filter(c=>!lp.some(d=>d.name===c.name))];
 return output.filter(id==="sum-column"?c=>integers.has(c.dtype):exact);
}
function schemaProblem():string{
 if(!schemaReady)return "Choose two sources and inspect their schemas.";
 if(val("left-source")===val("right-source"))return "Choose two different catalog sources.";
 for(const id of pickerIds){
   if(val("calculation")==="difference"?id==="sum-column":id==="minuend"||id==="subtrahend")continue;
   const eligible=new Set(candidates(id).map(c=>c.name));
   const missing=selected[id].filter(n=>!eligible.has(n));
   if(missing.length)return id+": unavailable or incompatible "+missing.slice(0,5).map(n=>JSON.stringify(n)).join(", ")+(missing.length>5?" and "+(missing.length-5)+" more":"");
 }
 if(["left-columns","right-columns","keys"].some(id=>!selected[id as Picker].length))return "Select projections on both sides and at least one compatible shared key.";
 const left=selected["left-columns"].map(n=>n.toLowerCase()),right=selected["right-columns"].filter(n=>!selected.keys.includes(n));
 if(right.some(n=>left.includes(n.toLowerCase())))return "Projected payload names overlap; remove the duplicate non-key field.";
 if(left.length+right.length>1024)return "Projected output exceeds 1024 columns.";
 if(val("calculation")==="difference"){
   if(!selected.minuend.length||!selected.subtrahend.length)return "Choose one projected integer operand on each side (right operand cannot be a join key).";
   const name=val("difference-name");
   if(!name.trim()||Array.from(name).length>160||["row_count","contributing_rows",...left,...right.map(n=>n.toLowerCase())].includes(name.toLowerCase()))return "Choose a distinct calculation name, at most 160 characters.";
 }
 return "";
}
function renderPicker(id:Picker){
 const choices=$(id+"-choices"),chips=$(id+"-selected"),query=val(id+"-search").toLocaleLowerCase();
 const fields=candidates(id),byName=new Map(fields.map(c=>[c.name,c]));
 choices.replaceChildren();chips.replaceChildren();
 for(const name of selected[id]){
   const c=byName.get(name),b=el("button",(JSON.stringify(name))+" ×"+(c?"":" · unavailable"),"column-chip"+(c?"":" invalid"));
   b.type="button";b.disabled=busy;b.title="Remove "+name;b.addEventListener("click",()=>{selected[id]=selected[id].filter(n=>n!==name);renderPickers();});chips.append(b);
 }
 const matches=fields.filter(c=>!selected[id].includes(c.name)&&(c.name.toLocaleLowerCase().includes(query)||c.dtype.toLowerCase().includes(query)));
 for(const c of matches.slice(0,24)){
   const b=el("button",JSON.stringify(c.name)+" · "+c.dtype,"column-choice");b.type="button";b.dataset.column=c.name;
   b.disabled=busy||selected[id].length>=limits[id];
   b.addEventListener("click",()=>{selected[id].push(c.name);renderPickers();});choices.append(b);
 }
 if(matches.length>24)choices.append(el("small","Showing 24 of "+fmt(matches.length)+" matches. Search to narrow.","help"));
 if(!matches.length)choices.append(el("small","No available matching columns.","help"));
}
function renderPickers(){
 const difference=val("calculation")==="difference";$("difference-fields").hidden=!difference;$("sum-column").hidden=difference;
 for(const id of pickerIds)renderPicker(id);
 const problem=schemaProblem();
 $("schema-status").textContent=schemaReady?(problem||"Projections and typed key choices are compatible. Execution still verifies the files."):"Source schema is not ready.";
 $<HTMLButtonElement>("run").disabled=busy||!!problem;
}
async function inspectSchemas(){
 if(busy)return;
 schemaReady=false;schemas={};controls(true);note("Inspecting selected source schemas…");
 try{
   schemas=await request<Record<string,{fields:Column[]}>>("/api/parquet/schemas",{left:val("left-source"),right:val("right-source")});
   schemaReady=true;note();
 }catch(e){note(e instanceof Error?e.message:"Could not inspect source schemas.",true);}
 finally{controls(false);}
}
const fmt=(n:number)=>n.toLocaleString();
const terminal=(r:Run)=>["succeeded","blocked","failed"].includes(r.status);
let catalog:Catalog;
let watching="";
let busy=false;
let displayed="";
let selectedRun="";
let selectedTerminal=false;
let historyEpoch=0;
let timer:number|undefined;
function note(text="",error=false){const n=$("notice");n.textContent=text;n.className=text?(error?"notice error":"notice"):"";}
class HttpError extends Error {constructor(public status:number,message:string){super(message);}}
async function request<T>(path:string,body?:object):Promise<T>{
 const r=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Datatrusted-Studio":"1"},body:JSON.stringify(body)});
 const data=await r.json();if(!r.ok)throw new HttpError(r.status,data.error||"Request failed.");return data as T;
}
function readRecipe():Recipe{
 const base:RecipeBase={left_columns:names("left-columns"),right_columns:names("right-columns"),
 keys:names("keys"),how:val("how"),cardinality:val("cardinality"),group_by:names("group-by"),max_groups:Number(val("max-groups"))};
 return val("calculation")==="difference"?{...base,version:2,kind:"join_difference",
   difference:{left_column:selected.minuend[0]??"",right_column:selected.subtrahend[0]??"",name:val("difference-name")}}:
   {...base,version:1,kind:"join_aggregate",sum_column:selected["sum-column"][0]??null};
}
function fillRecipe(r:Recipe){
 selected["left-columns"]=[...r.left_columns];selected["right-columns"]=[...r.right_columns];
 selected.keys=[...r.keys];selected["group-by"]=[...r.group_by];
 if(r.version===1){
   set("calculation","sum");selected["sum-column"]=r.sum_column===null?[]:[r.sum_column];
   selected.minuend=[];selected.subtrahend=[];set("difference-name","difference");
 }else{
   set("calculation","difference");selected["sum-column"]=[];
   selected.minuend=[r.difference.left_column];selected.subtrahend=[r.difference.right_column];set("difference-name",r.difference.name);
 }
 set("how",r.how);set("cardinality",r.cardinality);set("max-groups",String(r.max_groups));renderPickers();
}
function controls(flag:boolean){busy=flag;for(const n of $("large-form").querySelectorAll<HTMLInputElement|HTMLSelectElement|HTMLButtonElement>("input,select,button"))n.disabled=flag;renderPickers();}
function table(target:string,data:Table){
 const root=$(target);root.replaceChildren();
 const table=el("table"),head=el("thead"),row=el("tr");
 for(const f of data.fields){const name=f.role==="count"?"Row count":f.role==="sum"?"Sum · "+f.name:f.role==="contribution"?"Contributing rows":f.name;const th=el("th",name);th.append(el("small",f.dtype+(f.encoding==="decimal_string"?" · exact":"")));row.append(th);}
 head.append(row);table.append(head);
 const body=el("tbody"),countIndex=data.fields.findIndex(f=>f.role==="count");
 for(const r of data.rows){const tr=el("tr");r.forEach((v,i)=>{
   if(data.fields[i]?.role==="contribution"&&typeof v==="number"&&typeof r[countIndex]==="number"){const total=r[countIndex] as number;tr.append(el("td",fmt(v)+" of "+fmt(total),v<total?"status-error":""));return;}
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
 $<HTMLButtonElement>("displayed-summary").disabled=false;$<HTMLButtonElement>("displayed-recipe").disabled=false;
 $("result-badge").textContent="Checked · "+fmt(v.aggregate.rows.length)+" groups";
 $("result-note").textContent=r.left+" → "+r.right+" · "+fmt(v.joined_rows)+" joined rows · Run "+r.id.slice(0,8)+" · Result from "+r.created_at;
 const index=v.aggregate.fields.findIndex(f=>f.role==="contribution");
 if(index>=0){
   const contributed=v.aggregate.rows.reduce((a,r)=>a+(r[index] as number),0);
   if(r.recipe?.version===2)$("result-note").textContent+=" · Sum of left "+JSON.stringify(r.recipe.difference.left_column)+" − right "+JSON.stringify(r.recipe.difference.right_column);
   $("result-note").textContent+=" · "+fmt(contributed)+" of "+fmt(v.joined_rows)+" rows contributed. "+(contributed<v.joined_rows?"Partial formula coverage; unknown operands are excluded, not zero.":"Every joined row contributed.");
   if(contributed<v.joined_rows)$("result-badge").textContent="Checked join · partial formula";
 }else if(v.aggregate.fields.some(f=>f.role==="sum"))$("result-note").textContent+=" · v1 sum ignores NULL inputs; contribution count is not measured.";
 table("aggregate-table",v.aggregate);table("preview-table",v.left_preview);
 $("preview-note").textContent="Captured left input during this run. Unordered preview of selected columns; NULL differs from NaN/Infinity.";
}
function status(r:Run){
 selectedRun=r.id;selectedTerminal=terminal(r);
 $<HTMLButtonElement>("selected-summary").disabled=!selectedTerminal;
 $<HTMLButtonElement>("selected-recipe").disabled=!selectedTerminal;
 $("selected-export-note").textContent="Selected run "+r.id.slice(0,8)+" · "+r.status+". Summary contains counts and timing; review before sharing. Executed recipe contains field names and is for local use.";
 const root=$("run-status");root.replaceChildren(el("strong",r.phase,r.status==="blocked"||r.status==="failed"?"status-error":r.status==="succeeded"?"good-text":""),
   el("small",r.left+" → "+r.right+" · Run "+r.id.slice(0,8)));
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
   const button=el("button","","dataset history-entry"+(r.id===selectedRun?" selected":""));button.type="button";button.dataset.runId=r.id;if(r.id===selectedRun)button.setAttribute("aria-current","true");
   const content=el("span","","dataset-content");content.append(el("strong",r.status.toUpperCase()+" · "+r.id.slice(0,8)),el("small",r.left+" → "+r.right));
   button.append(content);button.disabled=busy;button.addEventListener("click",()=>void showHistory(r.id));root.append(button);
 }
}
async function showHistory(id:string){
 const epoch=++historyEpoch;
 try{const r=await request<Run>("/api/parquet/runs/"+id);if(epoch===historyEpoch&&!busy){status(r);renderHistory();}}
 catch(e){if(epoch===historyEpoch)note(e instanceof Error?e.message:"Run unavailable.",true);}
}
async function refresh(){catalog=await request<Catalog>("/api/parquet");if(catalog.enabled)renderHistory();}
async function poll(id:string){
 if(watching!==id)return;
 try{
   const r=await request<Run>("/api/parquet/runs/"+id);status(r);
   if(terminal(r)){watching="";
     try{await refresh();}catch{/* The verified run status remains valid. */}
     controls(false);renderHistory();
     if(!schemaReady)await inspectSchemas();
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
  $("demo-explanation").hidden=!catalog.demo;$("formula-demo").hidden=!catalog.demo;
  $("budget").textContent=fmt(catalog.budget.threads)+" threads · "+fmt(catalog.budget.memory_mb)+" MB engine buffer · "+fmt(catalog.budget.spill_mb)+" MB spill limit.";
  for(const id of ["left-source","right-source"]){$(id).replaceChildren();for(const source of catalog.sources){const option=el("option",source.name+(source.approved_projection?" · approved columns":""));option.value=source.id;$(id).append(option);}}
  if(catalog.sources[1])set("right-source",catalog.sources[1].id);
  if(catalog.default_recipe)fillRecipe(catalog.default_recipe);
  const last=catalog.runs.find(r=>r.status==="succeeded");if(last)result(await request<Run>("/api/parquet/runs/"+last.id));
  if(catalog.active){watching=catalog.active;controls(true);renderHistory();void poll(watching);}
  else{if(catalog.runs[0])status(await request<Run>("/api/parquet/runs/"+catalog.runs[0].id));await inspectSchemas();}
 }catch(e){note(e instanceof Error?e.message:"Could not load local catalog.",true);}
}
$("large-form").addEventListener("submit",e=>{
 e.preventDefault();if(busy||schemaProblem())return;historyEpoch++;selectedTerminal=false;$<HTMLButtonElement>("selected-summary").disabled=true;$<HTMLButtonElement>("selected-recipe").disabled=true;controls(true);renderHistory();note("Submitting checked recipe…");
 void(async()=>{try{
  const run=await request<Run>("/api/parquet/runs",{left:val("left-source"),right:val("right-source"),recipe:readRecipe()});
  watching=run.id;status(run);void poll(run.id);
 }catch(err){controls(false);note(err instanceof Error?err.message:"Recipe request failed.",true);await refresh();if(catalog?.active){watching=catalog.active;controls(true);void poll(watching);}}})();
});
function saveJson(data:object,name:string){
 const blob=new Blob([JSON.stringify(data,null,2)],{type:"application/json"});
 const url=URL.createObjectURL(blob),a=el("a");a.href=url;a.download=name;a.click();window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function exportRun(id:string,kind:"summary"|"executed-recipe"){
 if(!id)return;
 try{
   const data=await request<object>("/api/parquet/runs/"+id+"/"+kind);
   saveJson(data,"datatrusted-"+kind+"-"+id+".json");
 }catch(e){note(e instanceof Error?e.message:"Run export unavailable.",true);}
}
$("download").addEventListener("click",()=>saveJson(readRecipe(),"datatrusted-recipe-template.json"));
$("selected-summary").addEventListener("click",()=>{if(selectedTerminal)void exportRun(selectedRun,"summary");});
$("selected-recipe").addEventListener("click",()=>{if(selectedTerminal)void exportRun(selectedRun,"executed-recipe");});
$("displayed-summary").addEventListener("click",()=>void exportRun(displayed,"summary"));
$("displayed-recipe").addEventListener("click",()=>void exportRun(displayed,"executed-recipe"));
$("load").addEventListener("click",()=>$<HTMLInputElement>("load-file").click());
$("load-file").addEventListener("change",e=>{const input=e.target as HTMLInputElement,file=input.files?.[0];if(!file||busy)return;
 void(async()=>{try{
   if(file.size>2_100_000)throw Error("Recipe file exceeds 2.1 MB.");
   const data=JSON.parse(await file.text()) as Recipe;
   const name=(n:unknown):n is string=>typeof n==="string"&&!!n.trim()&&Array.from(n).length<=160;
   if(!data||typeof data!=="object"||!((data.version===1&&data.kind==="join_aggregate")||
        (data.version===2&&data.kind==="join_difference")))throw Error("Unsupported recipe version.");
   const fields=["version","kind","left_columns","right_columns","keys","how","cardinality","group_by","max_groups",data.version===1?"sum_column":"difference"];
   if(Object.keys(data).length!==fields.length||fields.some(k=>!Object.prototype.hasOwnProperty.call(data,k))||
        ![data.left_columns,data.right_columns,data.keys,data.group_by].every(x=>Array.isArray(x)&&x.length<=1024&&x.every(name))||
        !["left","inner"].includes(data.how)||!["one_to_one","many_to_one","one_to_many"].includes(data.cardinality)||
        (data.version===1&&data.sum_column!==null&&!name(data.sum_column))||
        (data.version===2&&(!data.difference||typeof data.difference!=="object"||Object.keys(data.difference).length!==3||
          ![data.difference.left_column,data.difference.right_column,data.difference.name].every(name)))||
        data.keys.length>8||data.group_by.length>8||[data.left_columns,data.right_columns,data.keys,data.group_by].some(x=>new Set(x.map(n=>n.toLowerCase())).size!==x.length)||!Number.isInteger(data.max_groups)||data.max_groups<1||data.max_groups>1000)
      throw Error("Unsupported recipe file.");
   fillRecipe(data);note("Recipe loaded. Choose the catalog sources before running.");
 }catch(err){note(err instanceof Error?err.message:"Invalid recipe.",true);}finally{input.value="";}})();
});
window.addEventListener("pagehide",()=>{if(timer!==undefined)window.clearTimeout(timer);watching="";});
$("formula-demo").addEventListener("click",()=>{
 if(busy||!catalog?.demo)return;
 set("left-source","formula_revenue");set("right-source","formula_cost");
 for(const picker of pickerIds)set(picker+"-search","");
 fillRecipe({version:2,kind:"join_difference",left_columns:["id","campaign","revenue_cents"],right_columns:["id","cost_cents"],
  keys:["id"],how:"left",cardinality:"one_to_one",group_by:["campaign"],max_groups:100,
  difference:{left_column:"revenue_cents",right_column:"cost_cents",name:"profit_cents"}});
 void inspectSchemas();
});
$("calculation").addEventListener("change",()=>renderPickers());
$("difference-name").addEventListener("input",()=>renderPickers());
for(const id of pickerIds)$(id+"-search").addEventListener("input",()=>renderPicker(id));
$("refresh-schema").addEventListener("click",()=>void inspectSchemas());
for(const id of ["left-source","right-source"])$(id).addEventListener("change",()=>{for(const picker of pickerIds)set(picker+"-search","");void inspectSchemas();});
void initialize();
export {};
