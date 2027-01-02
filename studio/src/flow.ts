type Kind="integer"|"number"|"boolean"|"text";
type Column={name:string;kind:Kind;dtype:string};
type Dataset={id:string;name:string;rows:number;columns:Column[];profile:{score:number;missing_cells:number;duplicate_rows:number;warnings:string[];input_gate:{passed:boolean}};operation:string;parents:string[];elapsed_ms:number;audit_ms:number};
type Plan={allowed:boolean;reasons:string[];report:{unmatched_left:number;unmatched_right:number}|null};
type RecipeKind="join"|"filter"|"parquet_join";
type ParquetField={name:string;dtype:string};
type CatalogSource={id:string;name:string;files:number;approved_projection?:boolean};
type Catalog={enabled:boolean;sources?:CatalogSource[];active?:string|null};
type ParquetResult={input_rows:number[];joined_rows:number;join_check:{unmatched_left:number;unmatched_right:number};aggregate:{fields:({name:string;role:string;encoding:string})[];rows:unknown[][];exact:boolean};registration_ms:number;recipe_ms:number;capture_ms:number};
type ParquetRun={id:string;status:"queued"|"running"|"succeeded"|"blocked"|"failed";phase:string;result:ParquetResult|null;error?:string;elapsed_ms?:number};
type Schemas=Record<string,{fields:ParquetField[]}>;
const exactTypes=new Set(["TINYINT","SMALLINT","INTEGER","BIGINT","UTINYINT","USMALLINT","UINTEGER","UBIGINT","VARCHAR","BOOLEAN"]);
type RecipeConfig={key:string;how:"left"|"inner";cardinality:"many_to_one"|"one_to_one"|"one_to_many";column:string;operator:string;value:string};
type Node={id:string;kind:"source"|"recipe"|"output";name:string;x:number;y:number;dataset?:string;recipe?:RecipeKind;inputs?:string[];producer?:string;config?:RecipeConfig;status?:"pending"|"running"|"done"|"blocked";error?:string;outputId?:string;catalogId?:string;schemas?:Schemas;group?:string;runId?:string;run?:ParquetRun;submissionUncertain?:boolean};
const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const el=<K extends keyof HTMLElementTagNameMap>(tag:K,text="",cls="")=>{const n=document.createElement(tag);n.textContent=text;if(cls)n.className=cls;return n;};
const btn=(text:string,cls="btn")=>{const b=el("button",text,cls);b.type="button";return b;};
const WIDTH=180,HEIGHT=104,MAX_NODES=30;
let nodes:Node[]=[],datasets:Dataset[]=[],selected="",sequence=0,busy=false,armed="",zoom=1;
let stageW=1120,stageH=620,previewEpoch=0;
let catalog:Catalog={enabled:false};
const get=(id:string|undefined)=>nodes.find(n=>n.id===id);
const data=(id:string|undefined)=>datasets.find(d=>d.id===id);
const newId=()=>"node-"+(++sequence);
const defaultConfig=():RecipeConfig=>({key:"",how:"left",cardinality:"many_to_one",column:"",operator:"eq",value:""});
const fmt=(n:number)=>n.toLocaleString();
const statusText=(s:string)=>{$("flow-status").textContent=s;};
function log(text:string,error=false){const p=el("p",new Date().toLocaleTimeString()+"  "+text,error?"event-error":"");$("log").append(p);while($("log").children.length>40)$("log").firstChild?.remove();$("log").scrollTop=$("log").scrollHeight;}
class HttpError extends Error{constructor(message:string,readonly status:number){super(message);}}
async function request<T>(path:string,body?:object):Promise<T>{
 const response=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Datatrusted-Studio":"1"},body:JSON.stringify(body)});
 const value=await response.json();if(!response.ok)throw new HttpError(value.error||"Request failed.",response.status);return value as T;
}
function recipeLabel(kind:RecipeKind|undefined){return kind==="parquet_join"?"Checked join + group":kind==="join"?"Join":"Filter";}
function label(n:Node){return n.kind==="recipe"?recipeLabel(n.recipe):n.name;}
function parquetSource(id:string|undefined){return catalog.sources?.find(s=>s.id===id);}
function sourceLabel(s:CatalogSource){return catalog.sources?.filter(x=>x.name===s.name).length===1?s.name:s.name+" ["+s.id+"]";}
function grouped(n:Node|undefined){return n?.kind==="output"&&get(n.producer)?.recipe==="parquet_join";}
function compatible(from:Node,to:Node){return from.kind!=="recipe"&&!grouped(from)&&(to.recipe==="parquet_join"?!!from.catalogId:!from.catalogId);}
function runResult(n:Node){return n.kind==="recipe"?n.run:grouped(n)?get(n.producer)?.run:undefined;}
function readyOutput(n:Node){return !!n.outputId||n.status==="done"&&n.run?.status==="succeeded";}
function icon(n:Node){return n.kind==="source"?["▤","data-icon"]:n.kind==="output"?["▦","result-icon"]:n.recipe==="filter"?["ƒ","filter-icon"]:["↔","join-icon"];}
function resolved(id:string|undefined):Dataset|undefined{const n=get(id);return n?.kind==="source"?data(n.dataset):n?.kind==="output"?data(get(n.producer)?.outputId):undefined;}
function fields(id:string|undefined,seen=new Set<string>()):Column[]{
 const actual=resolved(id);if(actual)return actual.columns;
 const n=get(id);if(!n||seen.has(n.id)||n.kind!=="output"||grouped(n))return [];
 seen.add(n.id);const r=get(n.producer);if(!r||!r.config)return [];
 const l=fields(r.inputs?.[0],new Set(seen));if(r.recipe==="filter")return l;
 const rr=fields(r.inputs?.[1],new Set(seen)),key=r.config.key;if(!key||!l.some(c=>c.name===key)||!rr.some(c=>c.name===key))return [];
 const overlap=(name:string)=>name!==key&&l.some(c=>c.name===name)&&rr.some(c=>c.name===name);
 const out=[...l.map(c=>({...c,name:overlap(c.name)?c.name+"_left":c.name})),...rr.filter(c=>c.name!==key).map(c=>({...c,name:overlap(c.name)?c.name+"_right":c.name}))];
 return new Set(out.map(c=>c.name)).size===out.length?out:[];
}
function depends(on:string,target:string,seen=new Set<string>()):boolean{
 if(on===target)return true;if(seen.has(on))return false;seen.add(on);const n=get(on);
 return n?.kind==="output"&&!!n.producer?(n.producer===target||depends(n.producer,target,seen)):n?.kind==="recipe"?(n.inputs??[]).some(id=>id&&depends(id,target,seen)):false;
}
function invalidate(r:Node){if(r.kind!=="recipe")return;for(const n of nodes.filter(n=>n.kind==="recipe"&&(n.id===r.id||depends(n.id,r.id)))){delete n.outputId;delete n.error;delete n.run;delete n.runId;delete n.submissionUncertain;n.status="pending";}}
function connect(source:string,target:string,slot:number){
 if(busy)return;const from=get(source),to=get(target);
 if(!from||from.kind==="recipe"||!to||to.kind!=="recipe"||!to.inputs||slot<0||slot>=to.inputs.length){statusText("Choose a dataset output and a recipe input.");return;}
 if(!compatible(from,to)){statusText("Incompatible data: Parquet recipes need catalog sources; grouped results are terminal.");armed="";renderGraph();return;}
 if(depends(source,target)){statusText("A flow cannot contain cycles.");log("Connection blocked: cyclic dependency.",true);armed="";renderGraph();return;}
 if(to.inputs.some((v,i)=>v===source&&i!==slot)){statusText("Choose two different input nodes.");armed="";renderGraph();return;}
 to.inputs[slot]=source;delete to.schemas;to.group="";if(to.recipe==="parquet_join")to.config!.key="";invalidate(to);armed="";selected=to.id;statusText("Connected "+from.name+" → "+label(to));render();
}
function point(evt:DragEvent){const rect=$("stage").getBoundingClientRect();return {x:Math.max(10,(evt.clientX-rect.left)/zoom),y:Math.max(10,(evt.clientY-rect.top)/zoom)};}
function position(x?:number,y?:number){return {x:x??(38+((nodes.length*2)%4)*215),y:y??(75+Math.floor(nodes.length/4)*145)};}
function addSource(id:string,x?:number,y?:number){if(busy||nodes.length>=MAX_NODES)return;const d=data(id);if(!d)return;const n:Node={id:newId(),kind:"source",name:d.name,dataset:id,...position(x,y)};nodes.push(n);selected=n.id;render();}
function addCatalogSource(id:string,x?:number,y?:number){if(busy||nodes.length>=MAX_NODES)return;const d=parquetSource(id);if(!d)return;const n:Node={id:newId(),kind:"source",name:sourceLabel(d),catalogId:id,...position(x,y)};nodes.push(n);selected=n.id;render();}
function addRecipe(kind:RecipeKind,x?:number,y?:number){if(busy||nodes.length+2>MAX_NODES||(kind==="parquet_join"&&!catalog.enabled))return;const pos=position(x,y),r:Node={id:newId(),kind:"recipe",recipe:kind,name:recipeLabel(kind),...pos,inputs:kind==="filter"?[""]:["",""],config:defaultConfig(),status:"pending"};const o:Node={id:newId(),kind:"output",name:kind==="parquet_join"?"Grouped result":kind==="join"?"Joined data":"Filtered data",producer:r.id,x:pos.x+224,y:pos.y};nodes.push(r,o);selected=r.id;render();}
function remove(n:Node){
 if(busy)return;
 const removeIds=n.kind==="recipe"?[n.id,...nodes.filter(x=>x.producer===n.id).map(x=>x.id)]:n.kind==="output"?[n.id,n.producer!]:[n.id];
 for(const x of nodes.filter(x=>x.kind==="recipe"&&!removeIds.includes(x.id))){if(x.inputs?.some(id=>removeIds.includes(id))){invalidate(x);delete x.schemas;x.group="";x.inputs=x.inputs.map(id=>removeIds.includes(id)?"":id);}}
 nodes=nodes.filter(x=>!removeIds.includes(x.id));selected="";armed="";render();
}
function fit(){const viewport=$("viewport");stageW=Math.max(1120,...nodes.map(n=>n.x+WIDTH+40));stageH=Math.max(620,...nodes.map(n=>n.y+HEIGHT+36));zoom=Math.max(.45,Math.min(1,(viewport.clientWidth-8)/stageW,(viewport.clientHeight-8)/stageH));applyZoom();}
function applyZoom(){stageW=Math.max(1120,...nodes.map(n=>n.x+WIDTH+40));stageH=Math.max(620,...nodes.map(n=>n.y+HEIGHT+36));$("stage").style.width=stageW+"px";$("stage").style.height=stageH+"px";$("stage").style.transform="scale("+zoom+")";$("surface").style.width=stageW*zoom+"px";$("surface").style.height=stageH*zoom+"px";$("zoom").textContent=Math.round(zoom*100)+"%";}
function drawWires(){const svg=$("wires");svg.replaceChildren();const wire=(a:Node,b:Node,slot:number,out=false)=>{
 const x1=a.x+WIDTH,y1=a.y+53,x2=b.x,y2=b.y+(slot===1?83:53),bend=Math.max(45,Math.abs(x2-x1)*.5);
 const path=document.createElementNS("http://www.w3.org/2000/svg","path");path.setAttribute("d",`M ${x1} ${y1} C ${x1+bend} ${y1}, ${x2-bend} ${y2}, ${x2} ${y2}`);path.setAttribute("class","wire"+(out?" output":"")+(out&&!readyOutput(a)?" pending":""));svg.append(path);};
 for(const n of nodes){if(n.kind==="recipe")n.inputs?.forEach((id,i)=>{const a=get(id);if(a)wire(a,n,i);});else if(n.kind==="output"){const r=get(n.producer);if(r)wire(r,n,0,true);}}
}
function renderGraph(){
 $("nodes").replaceChildren();$("empty").hidden=nodes.length>0;$("node-count").textContent=nodes.length+" nodes";
 for(const n of nodes){
  const card=el("div","","node "+n.kind+(n.recipe?" "+n.recipe:"")+(n.id===selected?" selected":""));card.dataset.nodeId=n.id;card.style.left=n.x+"px";card.style.top=n.y+"px";card.tabIndex=0;card.setAttribute("aria-label",label(n));card.title=label(n)+(n.catalogId?" ["+n.catalogId+"]":"");
  const top=el("div","","node-top"),[symbol,cls]=icon(n),title=el("div","","node-title");title.append(el("small",n.catalogId?"PARQUET":grouped(n)?"TERMINAL RESULT":n.kind==="source"?"DATASET":n.kind==="recipe"?"RECIPE":"OUTPUT"),el("strong",label(n)));top.append(el("span",symbol,"tile-icon "+cls),title);card.append(top);
  const d=resolved(n.id),asset=parquetSource(n.catalogId),run=runResult(n);let state=n.kind==="source"?(d||asset?"ready":"blocked"):grouped(n)?(run?.status==="succeeded"?"done":get(n.producer)?.status??"pending"):n.kind==="output"?(d?"done":"pending"):n.status??"pending";
  const status=el("div","","node-status "+state);status.append(el("span","","dot"),el("span",d?fmt(d.rows)+" rows · "+d.columns.length+" cols":asset?asset.files+" Parquet file(s)":run?.status==="succeeded"?run.result!.aggregate.rows.length+" result groups":n.kind==="source"?"Source unavailable":state==="done"?"Built":state==="blocked"?"Blocked":state==="running"?"Running…":n.kind==="output"?"Not built":n.inputs?.every(Boolean)?"Ready to run":"Connect inputs"));card.append(status);
  const select=()=>{selected=n.id;renderGraph();renderInspector();};card.addEventListener("click",e=>{if(!(e.target as HTMLElement).closest(".port"))select();});card.addEventListener("keydown",e=>{if(e.target===card&&(e.key==="Enter"||e.key===" ")){e.preventDefault();select();}});
  card.addEventListener("pointerdown",e=>{if(busy||e.button!==0||(e.target as HTMLElement).closest(".port"))return;const ox=n.x,oy=n.y,px=e.clientX,py=e.clientY;let moved=false;
   card.setPointerCapture(e.pointerId);
   const move=(m:PointerEvent)=>{if(Math.abs(m.clientX-px)+Math.abs(m.clientY-py)>5)moved=true;if(!moved)return;n.x=Math.max(8,Math.min(2800,ox+(m.clientX-px)/zoom));n.y=Math.max(8,Math.min(1800,oy+(m.clientY-py)/zoom));card.style.left=n.x+"px";card.style.top=n.y+"px";applyZoom();drawWires();};
   const end=()=>{card.removeEventListener("pointermove",move);card.removeEventListener("pointerup",end);card.removeEventListener("pointercancel",end);if(moved){selected=n.id;renderGraph();renderInspector();}};
   card.addEventListener("pointermove",move);card.addEventListener("pointerup",end);card.addEventListener("pointercancel",end);
  });
  if(n.kind!=="recipe"&&!grouped(n)){
   const port=btn("","port out"+(armed===n.id?" arming":""));port.setAttribute("aria-label","Connect "+n.name);port.title="Connect dataset to recipe";port.draggable=!busy;port.disabled=busy;
   port.addEventListener("click",e=>{e.stopPropagation();if(busy)return;armed=armed===n.id?"":n.id;statusText(armed?"Choose a recipe input port":"Ready");renderGraph();});
   port.addEventListener("dragstart",e=>{e.stopPropagation();e.dataTransfer?.setData("application/x-dt-wire",n.id);});card.append(port);
  }else if(n.kind==="recipe")for(let i=0;i<n.inputs!.length;i++){
   const port=btn("","port in"+(i?" second":"")+(n.inputs![i]?" connected":""));port.setAttribute("aria-label",label(n)+" "+(i?"right input":"left input"));port.title=i?"Right input":n.recipe!=="filter"?"Left input":"Input";port.disabled=busy;
   port.addEventListener("click",e=>{e.stopPropagation();if(armed)connect(armed,n.id,i);else{selected=n.id;render();statusText("Select a dataset output or use the inspector.");}});
   port.addEventListener("dragover",e=>{if(e.dataTransfer?.types.includes("application/x-dt-wire")){e.preventDefault();e.stopPropagation();}});
   port.addEventListener("drop",e=>{e.preventDefault();e.stopPropagation();const from=e.dataTransfer?.getData("application/x-dt-wire");if(from)connect(from,n.id,i);});
   card.append(port,el("span",i?"R":"L","port-label"+(i?" second":"")));
  }
  $("nodes").append(card);
 }
 applyZoom();drawWires();
}
function option(value:string,label:string){const o=el("option",label);o.value=value;return o;}
function selectField(root:HTMLElement,label:string,options:[string,string][],current:string,change:(v:string)=>void){const l=el("label",label),s=el("select");for(const [v,t] of options)s.append(option(v,t));if(current&&!options.some(([v])=>v===current))s.append(option(current,current+" · unavailable"));s.value=current;s.disabled=busy;s.addEventListener("change",()=>change(s.value));l.append(s);root.append(l);return s;}
function inputField(root:HTMLElement,label:string,current:string,change:(v:string)=>void){const l=el("label",label),input=el("input");input.value=current;input.disabled=busy;input.addEventListener("change",()=>change(input.value));l.append(input);root.append(l);}
function section(root:HTMLElement,title:string){const s=el("section","","detail-section");s.append(el("h4",title));root.append(s);return s;}
async function showPreview(d:Dataset,root:HTMLElement,epoch:number){try{const p=await request<{rows:unknown[][]}>("/api/preview/"+d.id);if(epoch!==previewEpoch)return;const wrap=el("div","","preview-scroll"),table=el("table"),head=el("thead"),hr=el("tr");for(const c of d.columns)hr.append(el("th",c.name));head.append(hr);table.append(head);const body=el("tbody");for(const row of p.rows.slice(0,8)){const tr=el("tr");for(const v of row)tr.append(el("td",v===null?"NULL":String(v)));body.append(tr);}table.append(body);wrap.append(table);root.append(wrap);}catch(e){if(epoch===previewEpoch)root.append(el("p","Preview unavailable.","hint"));}}
function renderInspector(){
 const epoch=++previewEpoch,root=$("details");root.replaceChildren();const n=get(selected);
 if(!n){const b=el("div","","blank-inspector");b.append(el("span","◎"),el("h3","Select a node"),el("p","Configure recipes, inspect datasets and see the result of each checked operation."));root.append(b);return;}
 const [sym,cls]=icon(n),header=el("div","","inspect-header"),info=el("div");info.append(el("small",n.kind.toUpperCase()),el("h3",label(n)));header.append(el("span",sym,"tile-icon "+cls),info);root.append(header);
 if(n.kind==="recipe"){
  const config=n.config!,inputs=n.inputs!,f=section(root,"Inputs"),controls=el("div","","fields");f.append(controls);
  const opts:[string,string][]=[["","Choose dataset"],...nodes.filter(a=>compatible(a,n)&&!depends(a.id,n.id)).map(a=>[a.id,a.name] as [string,string])];
  inputs.forEach((id,i)=>selectField(controls,n.recipe!=="filter"?(i?"Right dataset":"Left dataset"):"Dataset",opts,id,v=>{if(!v){inputs[i]="";delete n.schemas;n.group="";if(n.recipe==="parquet_join")config.key="";invalidate(n);render();}else connect(v,n.id,i);}));
  const params=section(root,"Recipe configuration"),p=el("div","","fields");params.append(p);
  const change=(k:keyof RecipeConfig,v:string)=>{(config as unknown as Record<string,string>)[k]=v;invalidate(n);render();};
  const left=fields(inputs[0]),right=fields(inputs[1]);
  if(n.recipe==="parquet_join"){renderParquetConfig(n,p,params);}
  else if(n.recipe==="join"){
   const keys=left.filter(c=>right.some(r=>r.name===c.name&&r.kind===c.kind&&(c.kind==="text"||r.dtype===c.dtype)));
   selectField(p,"Shared key",[["","Select exact key"],...keys.map(c=>[c.name,c.name+" · "+c.kind] as [string,string])],config.key,v=>change("key",v));
   selectField(p,"Join type",[["left","Left join"],["inner","Inner join"]],config.how,v=>change("how",v));
   selectField(p,"Cardinality",[["many_to_one","Many → one"],["one_to_one","One → one"],["one_to_many","One → many"]],config.cardinality,v=>change("cardinality",v));
   params.append(el("p","The engine checks declared key types, duplicates, null keys and output size before executing.","hint"));
  }else{
   const col=left.find(c=>c.name===config.column);
   selectField(p,"Column",[["","Select column"],...left.map(c=>[c.name,c.name+" · "+c.kind] as [string,string])],config.column,v=>change("column",v));
   const ops:[string,string][]=[["eq","Equals"],["ne","Not equal"],...(col&&["integer","number"].includes(col.kind)?[["gt","Greater than"],["gte","At least"],["lt","Less than"],["lte","At most"]] as [string,string][]:[]),["is_null","Is null"],["not_null","Is not null"]];
   selectField(p,"Operator",ops,config.operator,v=>change("operator",v));if(!["is_null","not_null"].includes(config.operator))inputField(p,"Exact value",config.value,v=>change("value",v));
   params.append(el("p","Filter values use the selected column's type. Missing values require explicit null comparisons.","hint"));
  }
  if(n.error)root.append(el("div",n.error,"danger"));
  if(readyOutput(n)){const output=nodes.find(a=>a.producer===n.id);if(output){const b=btn("Inspect output");b.addEventListener("click",()=>{selected=output.id;render();});root.append(b);}}
 }else if(grouped(n)){renderGrouped(n,root);}
 else if(n.catalogId){const asset=parquetSource(n.catalogId);root.append(el("p",asset?asset.files+" configured local Parquet file(s). Catalog ID: "+asset.id+". Choose a Checked join + group recipe to inspect fields.":"Catalog source unavailable.","hint"));}
 else{
  const d=resolved(n.id);if(!d)root.append(el("p","Run the connected recipe to build this dataset.","hint"));
  else {const q=section(root,"Quality & shape"),grid=el("div","","stat-grid");for(const [v,l] of [[fmt(d.rows),"Rows"],[String(d.columns.length),"Columns"],[d.profile.score+"/100","Audit score"],[fmt(d.profile.missing_cells),"Missing cells"]]){const s=el("div","","stat");s.append(el("strong",v),el("small",l));grid.append(s);}q.append(grid,el("p",d.profile.input_gate.passed?"Basic input check passed.":"Basic input check blocked.","hint"));const a=section(root,"Audit warnings"),list=el("ul","","audit-list");for(const w of d.profile.warnings.slice(0,5))list.append(el("li",w));if(!d.profile.warnings.length)list.append(el("li","No heuristic warnings."));a.append(list);a.append(el("p",d.operation+" · "+d.elapsed_ms+" ms transformation / "+d.audit_ms+" ms audit","hint"));void showPreview(d,section(root,"Data preview"),epoch);}
 }
 const del=btn("Remove from canvas","btn delete");del.disabled=busy;del.addEventListener("click",()=>remove(n));root.append(del);
}
function pairFor(n:Node){const a=get(n.inputs?.[0])?.catalogId,b=get(n.inputs?.[1])?.catalogId;if(!a||!b||a===b||!parquetSource(a)||!parquetSource(b))throw Error("Choose two different configured Parquet catalog sources.");return [a,b] as const;}
function parquetFields(n:Node){const [a,b]=pairFor(n);return [n.schemas?.[a]?.fields??[],n.schemas?.[b]?.fields??[]] as const;}
function parquetKeys(n:Node){const [l,r]=parquetFields(n);return l.filter(c=>exactTypes.has(c.dtype)&&r.some(d=>d.name===c.name&&d.dtype===c.dtype));}
function groupOptions(n:Node):[string,string][]{const [l,r]=parquetFields(n),key=n.config!.key;return [["","All rows (one group)"],...l.filter(c=>exactTypes.has(c.dtype)).map(c=>[JSON.stringify([0,c.name]),"Left · "+c.name] as [string,string]),...r.filter(c=>exactTypes.has(c.dtype)&&c.name!==key).map(c=>[JSON.stringify([1,c.name]),"Right · "+c.name] as [string,string])];}
function renderParquetConfig(n:Node,p:HTMLElement,params:HTMLElement){
 const c=n.config!,a=get(n.inputs?.[0])?.catalogId,b=get(n.inputs?.[1])?.catalogId,valid=!!a&&!!b&&a!==b&&!!parquetSource(a)&&!!parquetSource(b);
 const inspect=btn("Inspect selected source schemas");inspect.disabled=busy||!valid;
 inspect.addEventListener("click",()=>void action(async()=>{const [left,right]=pairFor(n);const schemas=await request<Schemas>("/api/parquet/schemas",{left,right});if(!schemas[left]||!schemas[right])throw Error("Source schema response incomplete.");invalidate(n);n.schemas=schemas;c.key="";n.group="";statusText("Schemas ready · select shared key and group");render();}));p.append(inspect);
 if(valid&&n.schemas){
  const change=(k:"key"|"how"|"cardinality",v:string)=>{(c as unknown as Record<string,string>)[k]=v;if(k==="key")n.group="";invalidate(n);render();};
  selectField(p,"Shared key",[["","Select exact key"],...parquetKeys(n).map(x=>[x.name,x.name+" · "+x.dtype] as [string,string])],c.key,v=>change("key",v));
  selectField(p,"Join type",[["left","Left join"],["inner","Inner join"]],c.how,v=>change("how",v));
  selectField(p,"Cardinality",[["many_to_one","Many → one"],["one_to_one","One → one"],["one_to_many","One → many"]],c.cardinality,v=>change("cardinality",v));
  selectField(p,"Group by",groupOptions(n),n.group??"",v=>{n.group=v;invalidate(n);render();});
 }
 params.append(el("p","DuckDB · exact count per group. Only the chosen key and group fields are projected. The terminal result is not a joined row dataset.","hint"));
 if(n.runId)params.append(el("p","Run "+n.runId+" · "+(n.run?.phase??"Awaiting status"),"hint"));
 if(n.submissionUncertain)params.append(el("p","Submission not confirmed. Check Large-data recipes history before editing or retrying.","danger"));
 if(n.run?.status==="succeeded"||n.run?.status==="blocked"||n.run?.status==="failed"){const again=btn("Prepare another run");again.disabled=busy;again.addEventListener("click",()=>{invalidate(n);render();});params.append(again);}
}
function renderGrouped(n:Node,root:HTMLElement){
 const r=get(n.producer),run=r?.run;if(!run||r?.status!=="done"||run.status!=="succeeded"||!run.result?.aggregate.exact){root.append(el("p",run?"Run "+run.id+" · "+run.phase:"Run the connected Parquet recipe to capture groups.","hint"));return;}
 const v=run.result,summary=section(root,"Exact grouped result"),stats=el("div","","stat-grid");
 for(const [value,label] of [[fmt(v.joined_rows),"Joined rows"],[fmt(v.aggregate.rows.length),"Groups"],[fmt(v.join_check.unmatched_left),"Unmatched left"],[fmt(v.join_check.unmatched_right),"Unmatched right"]]){const cell=el("div","","stat");cell.append(el("strong",value),el("small",label));stats.append(cell);}summary.append(stats);
 const wrap=el("div","","preview-scroll"),table=el("table"),head=el("thead"),hr=el("tr");
 for(const f of v.aggregate.fields)hr.append(el("th",f.role==="count"?"Row count":f.name));head.append(hr);table.append(head);const body=el("tbody");for(const row of v.aggregate.rows){const tr=el("tr");for(const value of row)tr.append(el("td",value===null?"NULL":String(value)));body.append(tr);}table.append(body);wrap.append(table);summary.append(wrap);
 const a=section(root,"Run evidence");a.append(el("p","Run "+run.id,"hint"),el("p","DuckDB · "+run.status+" · "+run.elapsed_ms+" ms worker","hint"),el("p","Registration "+v.registration_ms+" ms · Recipe "+v.recipe_ms+" ms · Capture "+v.capture_ms+" ms","hint"),el("p","Count-only audit summary; not a materialized joined table.","hint"));
 const link=el("a","Open count-only run summary");link.href="/api/parquet/runs/"+encodeURIComponent(run.id)+"/summary";link.target="_blank";link.rel="noopener";a.append(link);
}
function renderAssets(){
 $("assets").replaceChildren();$("dataset-count").textContent=String(datasets.length+(catalog.sources?.length??0));
 if(!datasets.length&&!catalog.sources?.length)$("assets").append(el("p","Import a file or load the sample flow.","hint"));
 for(const d of datasets){const tile=btn("","tile");tile.dataset.datasetId=d.id;tile.draggable=!busy;tile.disabled=busy;const desc=el("span");desc.append(el("strong",d.name),el("small",fmt(d.rows)+" rows · "+d.columns.length+" cols"));tile.append(el("span","▤","tile-icon data-icon"),desc,el("span","⋮⋮","grip"));tile.addEventListener("click",()=>addSource(d.id));tile.addEventListener("dragstart",e=>e.dataTransfer?.setData("application/x-dt-dataset",d.id));$("assets").append(tile);}
 for(const d of catalog.sources??[]){const tile=btn("","tile");tile.dataset.catalogId=d.id;tile.title=d.name+" ["+d.id+"]";tile.draggable=!busy;tile.disabled=busy;const desc=el("span");desc.append(el("strong",sourceLabel(d)),el("small","Parquet · "+d.files+" file(s)"));tile.append(el("span","▤","tile-icon data-icon"),desc,el("span","⋮⋮","grip"));tile.addEventListener("click",()=>addCatalogSource(d.id));tile.addEventListener("dragstart",e=>e.dataTransfer?.setData("application/x-dt-parquet",d.id));$("assets").append(tile);}
 $("recipe-count").textContent=catalog.enabled?"3":"2";$("parquet-recipe").hidden=!catalog.enabled;
}
function render(){renderAssets();renderGraph();renderInspector();for(const id of ["run","demo","empty-demo","upload","import","separator","clear","refresh"])($<HTMLButtonElement>(id)).disabled=busy;for(const b of document.querySelectorAll<HTMLButtonElement>("[data-recipe]")){b.disabled=busy;b.draggable=!busy;}}
async function refresh(){datasets=(await request<{datasets:Dataset[]}>("/api/state")).datasets;catalog=await request<Catalog>("/api/parquet");for(const r of nodes.filter(n=>n.kind==="recipe"&&n.outputId&&!data(n.outputId)))invalidate(r);render();}
async function action(task:()=>Promise<void>){if(busy)return;busy=true;render();try{await task();}catch(e){const msg=e instanceof Error?e.message:"Operation failed.";statusText(msg);log(msg,true);}finally{busy=false;render();}}
function loadDemo(){if(datasets.length&&!window.confirm("Replace the local workspace with fictional demo data?"))return;void action(async()=>{const response=await request<{datasets:Dataset[]}>("/api/demo",{});datasets=response.datasets;const [orders,customers]=datasets;if(!orders||!customers)throw Error("Demo data is unavailable.");nodes=[];sequence=0;const a:Node={id:newId(),kind:"source",name:orders.name,dataset:orders.id,x:24,y:105},b:Node={id:newId(),kind:"source",name:customers.name,dataset:customers.id,x:24,y:290};const j:Node={id:newId(),kind:"recipe",name:"Join",recipe:"join",inputs:[a.id,b.id],config:{...defaultConfig(),key:"customer_id"},status:"pending",x:248,y:198};const o:Node={id:newId(),kind:"output",name:"Enriched orders",producer:j.id,x:472,y:198};const f:Node={id:newId(),kind:"recipe",name:"Filter",recipe:"filter",inputs:[o.id],config:{...defaultConfig(),column:"amount",operator:"gt",value:"100"},status:"pending",x:696,y:198};const z:Node={id:newId(),kind:"output",name:"High-value orders",producer:f.id,x:920,y:198};nodes=[a,b,j,o,f,z];selected=j.id;armed="";$("log").replaceChildren();log("Sample flow loaded; no recipes executed yet.");statusText("Sample ready · run to build 2 outputs");render();fit();});}
function orderRecipes():Node[]{
 const result:Node[]=[],done=new Set<string>(),visiting=new Set<string>();
 function visit(r:Node){if(done.has(r.id))return;if(visiting.has(r.id))throw Error("Flow contains a cycle.");visiting.add(r.id);for(const id of r.inputs??[]){const n=get(id);if(!n||n.kind==="recipe")throw Error(label(r)+": connect all inputs.");if(!compatible(n,r))throw Error("Incompatible recipe input.");if(n.kind==="source"&&!(n.catalogId?parquetSource(n.catalogId):resolved(n.id)))throw Error("A source dataset is unavailable.");if(n.kind==="output"){const producer=get(n.producer);if(!producer||producer.kind!=="recipe")throw Error("Output has no recipe.");visit(producer);}}if(r.recipe==="parquet_join"){pairFor(r);if(!r.schemas||!parquetKeys(r).some(x=>x.name===r.config?.key))throw Error("Inspect Parquet schemas and choose an exact key.");}if(r.recipe==="join"&&!r.config?.key)throw Error("Join: select a shared key.");if(r.recipe==="filter"&&!r.config?.column)throw Error("Filter: select a column.");visiting.delete(r.id);done.add(r.id);result.push(r);}
 for(const r of nodes.filter(n=>n.kind==="recipe"))visit(r);return result;
}
function typedValue(col:Column,operator:string,v:string):string|boolean|number|null{
 if(["is_null","not_null"].includes(operator))return null;
 if(col.kind==="integer"){if(!/^[+-]?[0-9]{1,20}$/.test(v.trim()))throw Error("Enter a whole integer.");return v.trim();}
 if(col.kind==="number"){const n=Number(v);if(!v.trim()||!Number.isFinite(n)||(Number.isInteger(n)&&!Number.isSafeInteger(n)))throw Error("Enter a finite, safely represented numeric value.");return n;}
 if(col.kind==="boolean"){if(!["true","false"].includes(v.toLowerCase()))throw Error("Enter true or false.");return v.toLowerCase()==="true";}return v;
}
function namedField(s: Schemas|undefined,id:string,name:string){return s?.[id]?.fields.find(f=>f.name===name);}
async function runParquet(r:Node){
 const [left,right]=pairFor(r),c=r.config!,key=c.key;
 if(r.submissionUncertain)throw Error("Submission not confirmed; review Large-data recipes history before editing or retrying.");
 if(!r.runId){
  if(!groupOptions(r).some(([v])=>v===(r.group??"")))throw Error("Choose an available exact group field.");
  const l=[key],rr=[key],groups:string[]=[];
  if(r.group){const [side,name]=JSON.parse(r.group) as [number,string];groups.push(name);const selected=side===0?l:rr;if(!selected.includes(name))selected.push(name);}
  const fresh=await request<Schemas>("/api/parquet/schemas",{left,right});
  for(const [id,fields] of [[left,l],[right,rr]] as const){for(const name of fields){const old=namedField(r.schemas,id,name),current=namedField(fresh,id,name);if(!old||!current||old.dtype!==current.dtype)throw Error("Selected Parquet fields changed; inspect source schemas again.");}}
  const recipe={version:1,kind:"join_aggregate",left_columns:l,right_columns:rr,keys:[key],how:c.how,cardinality:c.cardinality,group_by:groups,sum_column:null,max_groups:1000};
  // An ambiguous POST response must never silently submit a second run.
  r.submissionUncertain=true;
  let run:ParquetRun;try{run=await request<ParquetRun>("/api/parquet/runs",{left,right,recipe});}catch(e){if(e instanceof HttpError&&[400,409,415,413,403].includes(e.status))delete r.submissionUncertain;throw e;}
  if(!/^[a-f0-9]{32}$/.test(run.id))throw Error("Missing valid run identity.");
  r.runId=run.id;delete r.submissionUncertain;r.run=run;
 }
 const id=r.runId;let previous="";
 for(let i=0;i<600;i++){
  const run=await request<ParquetRun>("/api/parquet/runs/"+encodeURIComponent(id));
  if(run.id!==id)throw Error("Run identity mismatch; result not displayed.");
  r.run=run;
  if(run.phase!==previous){previous=run.phase;statusText("Parquet · "+run.phase);log("Parquet · "+run.phase);render();}
  if(run.status==="succeeded"){if(!run.result?.aggregate.exact)throw Error("Missing exact grouped result.");r.status="done";log("Grouped result captured · "+fmt(run.result.joined_rows)+" joined rows");return;}
  if(run.status==="blocked"||run.status==="failed"){throw Error(run.error||"Parquet recipe did not succeed.");}
  await new Promise(resolve=>setTimeout(resolve,350));
 }
 throw Error("Run still pending; Run flow will resume this run ID, not resubmit.");
}
function runFlow(){void action(async()=>{await refresh();const ordered=orderRecipes();if(!ordered.length)throw Error("Add a recipe to run the flow.");let built=0;for(const r of ordered){if(r.outputId&&data(r.outputId)||r.recipe==="parquet_join"&&r.status==="done"&&r.run?.status==="succeeded")continue;
 r.status="running";delete r.error;statusText("Running "+label(r)+"…");log("Running "+label(r));selected=r.id;render();
 try{if(r.recipe==="parquet_join"){await runParquet(r);built++;render();continue;}const l=resolved(r.inputs![0]),rr=resolved(r.inputs![1]),c=r.config!;if(!l)throw Error("Input is not built.");let d:Dataset;
 if(r.recipe==="join"){if(!rr)throw Error("Right input is not built.");const params={left:l.id,right:rr.id,keys:[c.key],how:c.how,cardinality:c.cardinality};const plan=await request<Plan>("/api/join/inspect",params);if(!plan.allowed)throw Error(plan.reasons.join(" ")||"Join blocked.");log("Join checks passed · "+(plan.report?.unmatched_left??0)+" unmatched left");d=await request<Dataset>("/api/join",params);}
 else {const col=l.columns.find(x=>x.name===c.column);if(!col)throw Error("Filter column is unavailable.");d=await request<Dataset>("/api/filter",{dataset:l.id,column:col.name,operator:c.operator,value:typedValue(col,c.operator,c.value)});}
 datasets.push(d);r.outputId=d.id;r.status="done";built++;log(label(r)+" succeeded · "+fmt(d.rows)+" rows · audit "+d.profile.score+"/100");render();
 }catch(e){r.status="blocked";r.error=e instanceof Error?e.message:"Recipe failed.";log(label(r)+" blocked: "+r.error,true);statusText("Flow blocked · downstream not executed");render();return;}
 }const final=nodes.find(n=>n.producer===ordered[ordered.length-1]!.id);if(final)selected=final.id;statusText(built?"Flow completed · "+built+" outputs built":"Flow is current · outputs already built");render();});}
$("demo").addEventListener("click",loadDemo);$("empty-demo").addEventListener("click",loadDemo);$("run").addEventListener("click",runFlow);
$("refresh").addEventListener("click",()=>void action(refresh));
$("clear").addEventListener("click",()=>{if(busy||!window.confirm("Clear this canvas? Imported and built datasets remain in the local workspace."))return;nodes=[];selected="";armed="";statusText("Canvas cleared");render();fit();});
$("fit").addEventListener("click",fit);$("zoom-in").addEventListener("click",()=>{zoom=Math.min(1.5,zoom+.1);applyZoom();});$("zoom-out").addEventListener("click",()=>{zoom=Math.max(.35,zoom-.1);applyZoom();});
for(const b of document.querySelectorAll<HTMLButtonElement>("[data-recipe]")){const k=b.dataset.recipe as RecipeKind;b.addEventListener("click",()=>addRecipe(k));b.addEventListener("dragstart",e=>e.dataTransfer?.setData("application/x-dt-recipe",k));}
$("viewport").addEventListener("dragover",e=>{if(!busy&&e.dataTransfer?.types.some(t=>t==="application/x-dt-recipe"||t==="application/x-dt-dataset"||t==="application/x-dt-parquet"))e.preventDefault();});
$("viewport").addEventListener("drop",e=>{if(busy)return;const k=e.dataTransfer?.getData("application/x-dt-recipe"),d=e.dataTransfer?.getData("application/x-dt-dataset"),pId=e.dataTransfer?.getData("application/x-dt-parquet");if(!k&&!d&&!pId)return;e.preventDefault();const p=point(e);if(k==="join"||k==="filter"||k==="parquet_join")addRecipe(k,p.x,p.y);else if(d)addSource(d,p.x,p.y);else if(pId)addCatalogSource(pId,p.x,p.y);});
$("import").addEventListener("click",()=>$<HTMLInputElement>("upload").click());$("upload").addEventListener("change",e=>{const input=e.target as HTMLInputElement,f=input.files?.[0],delimiter=$<HTMLSelectElement>("separator").value;if(!f)return;void action(async()=>{try{if(f.size>4_000_000)throw Error("CSV is too large (4 MB maximum).");const csv=new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer());const d=await request<Dataset>("/api/upload",{name:f.name,csv,delimiter});datasets.push(d);log("Imported "+d.name+" · "+d.columns.length+" columns");statusText(d.columns.length===1?"Imported 1 column · check separator if unexpected":"Imported "+d.columns.length+" columns");}finally{input.value="";}});});
window.addEventListener("resize",()=>applyZoom());void action(async()=>{await refresh();fit();});
export {};
