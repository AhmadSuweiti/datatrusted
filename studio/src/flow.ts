type Kind="integer"|"number"|"boolean"|"text";
type Column={name:string;kind:Kind;dtype:string};
type Dataset={id:string;name:string;rows:number;columns:Column[];profile:{score:number;missing_cells:number;duplicate_rows:number;warnings:string[];input_gate:{passed:boolean}};operation:string;parents:string[];elapsed_ms:number;audit_ms:number};
type Plan={allowed:boolean;reasons:string[];report:{unmatched_left:number;unmatched_right:number}|null};
type RecipeKind="join"|"filter";
type RecipeConfig={key:string;how:"left"|"inner";cardinality:"many_to_one"|"one_to_one"|"one_to_many";column:string;operator:string;value:string};
type Node={id:string;kind:"source"|"recipe"|"output";name:string;x:number;y:number;dataset?:string;recipe?:RecipeKind;inputs?:string[];producer?:string;config?:RecipeConfig;status?:"pending"|"running"|"done"|"blocked";error?:string;outputId?:string};
const $=<T extends HTMLElement=HTMLElement>(id:string)=>document.getElementById(id) as T;
const el=<K extends keyof HTMLElementTagNameMap>(tag:K,text="",cls="")=>{const n=document.createElement(tag);n.textContent=text;if(cls)n.className=cls;return n;};
const btn=(text:string,cls="btn")=>{const b=el("button",text,cls);b.type="button";return b;};
const WIDTH=180,HEIGHT=104,MAX_NODES=30;
let nodes:Node[]=[],datasets:Dataset[]=[],selected="",sequence=0,busy=false,armed="",zoom=1;
let stageW=1120,stageH=620,previewEpoch=0;
const get=(id:string|undefined)=>nodes.find(n=>n.id===id);
const data=(id:string|undefined)=>datasets.find(d=>d.id===id);
const newId=()=>"node-"+(++sequence);
const defaultConfig=():RecipeConfig=>({key:"",how:"left",cardinality:"many_to_one",column:"",operator:"eq",value:""});
const fmt=(n:number)=>n.toLocaleString();
const statusText=(s:string)=>{$("flow-status").textContent=s;};
function log(text:string,error=false){const p=el("p",new Date().toLocaleTimeString()+"  "+text,error?"event-error":"");$("log").append(p);while($("log").children.length>40)$("log").firstChild?.remove();$("log").scrollTop=$("log").scrollHeight;}
async function request<T>(path:string,body?:object):Promise<T>{
 const response=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json","X-Datatrusted-Studio":"1"},body:JSON.stringify(body)});
 const value=await response.json();if(!response.ok)throw Error(value.error||"Request failed.");return value as T;
}
function label(n:Node){return n.kind==="recipe"?(n.recipe==="join"?"Join":"Filter"):n.name;}
function icon(n:Node){return n.kind==="source"?["▤","data-icon"]:n.kind==="output"?["▦","result-icon"]:n.recipe==="join"?["⨝","join-icon"]:["ƒ","filter-icon"];}
function resolved(id:string|undefined):Dataset|undefined{const n=get(id);return n?.kind==="source"?data(n.dataset):n?.kind==="output"?data(get(n.producer)?.outputId):undefined;}
function fields(id:string|undefined,seen=new Set<string>()):Column[]{
 const actual=resolved(id);if(actual)return actual.columns;
 const n=get(id);if(!n||seen.has(n.id)||n.kind!=="output")return [];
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
function invalidate(r:Node){if(r.kind!=="recipe")return;for(const n of nodes.filter(n=>n.kind==="recipe"&&(n.id===r.id||depends(n.id,r.id)))){delete n.outputId;delete n.error;n.status="pending";}}
function connect(source:string,target:string,slot:number){
 if(busy)return;const from=get(source),to=get(target);
 if(!from||from.kind==="recipe"||!to||to.kind!=="recipe"||!to.inputs||slot<0||slot>=to.inputs.length){statusText("Choose a dataset output and a recipe input.");return;}
 if(depends(source,target)){statusText("A flow cannot contain cycles.");log("Connection blocked: cyclic dependency.",true);armed="";renderGraph();return;}
 if(to.inputs.some((v,i)=>v===source&&i!==slot)){statusText("Choose two different input nodes.");armed="";renderGraph();return;}
 to.inputs[slot]=source;invalidate(to);armed="";selected=to.id;statusText("Connected "+from.name+" → "+label(to));render();
}
function point(evt:DragEvent){const rect=$("stage").getBoundingClientRect();return {x:Math.max(10,(evt.clientX-rect.left)/zoom),y:Math.max(10,(evt.clientY-rect.top)/zoom)};}
function position(x?:number,y?:number){return {x:x??(38+((nodes.length*2)%4)*215),y:y??(75+Math.floor(nodes.length/4)*145)};}
function addSource(id:string,x?:number,y?:number){if(busy||nodes.length>=MAX_NODES)return;const d=data(id);if(!d)return;const n:Node={id:newId(),kind:"source",name:d.name,dataset:id,...position(x,y)};nodes.push(n);selected=n.id;render();}
function addRecipe(kind:RecipeKind,x?:number,y?:number){if(busy||nodes.length+2>MAX_NODES)return;const pos=position(x,y),r:Node={id:newId(),kind:"recipe",recipe:kind,name:kind==="join"?"Join":"Filter",...pos,inputs:kind==="join"?["",""]:[""],config:defaultConfig(),status:"pending"};const o:Node={id:newId(),kind:"output",name:kind==="join"?"Joined data":"Filtered data",producer:r.id,x:pos.x+224,y:pos.y};nodes.push(r,o);selected=r.id;render();}
function remove(n:Node){
 if(busy)return;
 const removeIds=n.kind==="recipe"?[n.id,...nodes.filter(x=>x.producer===n.id).map(x=>x.id)]:n.kind==="output"?[n.id,n.producer!]:[n.id];
 for(const x of nodes.filter(x=>x.kind==="recipe"&&!removeIds.includes(x.id))){if(x.inputs?.some(id=>removeIds.includes(id))){invalidate(x);x.inputs=x.inputs.map(id=>removeIds.includes(id)?"":id);}}
 nodes=nodes.filter(x=>!removeIds.includes(x.id));selected="";armed="";render();
}
function fit(){const viewport=$("viewport");stageW=Math.max(1120,...nodes.map(n=>n.x+WIDTH+40));stageH=Math.max(620,...nodes.map(n=>n.y+HEIGHT+36));zoom=Math.max(.45,Math.min(1,(viewport.clientWidth-8)/stageW,(viewport.clientHeight-8)/stageH));applyZoom();}
function applyZoom(){stageW=Math.max(1120,...nodes.map(n=>n.x+WIDTH+40));stageH=Math.max(620,...nodes.map(n=>n.y+HEIGHT+36));$("stage").style.width=stageW+"px";$("stage").style.height=stageH+"px";$("stage").style.transform="scale("+zoom+")";$("surface").style.width=stageW*zoom+"px";$("surface").style.height=stageH*zoom+"px";$("zoom").textContent=Math.round(zoom*100)+"%";}
function drawWires(){const svg=$("wires");svg.replaceChildren();const wire=(a:Node,b:Node,slot:number,out=false)=>{
 const x1=a.x+WIDTH,y1=a.y+53,x2=b.x,y2=b.y+(slot===1?83:53),bend=Math.max(45,Math.abs(x2-x1)*.5);
 const path=document.createElementNS("http://www.w3.org/2000/svg","path");path.setAttribute("d",`M ${x1} ${y1} C ${x1+bend} ${y1}, ${x2-bend} ${y2}, ${x2} ${y2}`);path.setAttribute("class","wire"+(out?" output":"")+(out&&!a.outputId?" pending":""));svg.append(path);};
 for(const n of nodes){if(n.kind==="recipe")n.inputs?.forEach((id,i)=>{const a=get(id);if(a)wire(a,n,i);});else if(n.kind==="output"){const r=get(n.producer);if(r)wire(r,n,0,true);}}
}
function renderGraph(){
 $("nodes").replaceChildren();$("empty").hidden=nodes.length>0;$("node-count").textContent=nodes.length+" nodes";
 for(const n of nodes){
  const card=el("div","","node "+n.kind+(n.recipe?" "+n.recipe:"")+(n.id===selected?" selected":""));card.dataset.nodeId=n.id;card.style.left=n.x+"px";card.style.top=n.y+"px";card.tabIndex=0;card.setAttribute("aria-label",label(n));
  const top=el("div","","node-top"),[symbol,cls]=icon(n),title=el("div","","node-title");title.append(el("small",n.kind==="source"?"DATASET":n.kind==="recipe"?"RECIPE":"OUTPUT"),el("strong",label(n)));top.append(el("span",symbol,"tile-icon "+cls),title);card.append(top);
  const d=resolved(n.id);let state=n.kind==="source"?(d?"ready":"blocked"):n.kind==="output"?(d?"done":"pending"):n.status??"pending";
  const status=el("div","","node-status "+state);status.append(el("span","","dot"),el("span",d?fmt(d.rows)+" rows · "+d.columns.length+" cols":n.kind==="source"?"Source unavailable":state==="done"?"Built":state==="blocked"?"Blocked":state==="running"?"Running…":n.kind==="output"?"Not built":n.inputs?.every(Boolean)?"Ready to run":"Connect inputs"));card.append(status);
  const select=()=>{selected=n.id;renderGraph();renderInspector();};card.addEventListener("click",e=>{if(!(e.target as HTMLElement).closest(".port"))select();});card.addEventListener("keydown",e=>{if(e.target===card&&(e.key==="Enter"||e.key===" ")){e.preventDefault();select();}});
  card.addEventListener("pointerdown",e=>{if(busy||e.button!==0||(e.target as HTMLElement).closest(".port"))return;const ox=n.x,oy=n.y,px=e.clientX,py=e.clientY;let moved=false;
   card.setPointerCapture(e.pointerId);
   const move=(m:PointerEvent)=>{if(Math.abs(m.clientX-px)+Math.abs(m.clientY-py)>5)moved=true;if(!moved)return;n.x=Math.max(8,Math.min(2800,ox+(m.clientX-px)/zoom));n.y=Math.max(8,Math.min(1800,oy+(m.clientY-py)/zoom));card.style.left=n.x+"px";card.style.top=n.y+"px";applyZoom();drawWires();};
   const end=()=>{card.removeEventListener("pointermove",move);card.removeEventListener("pointerup",end);card.removeEventListener("pointercancel",end);if(moved){selected=n.id;renderGraph();renderInspector();}};
   card.addEventListener("pointermove",move);card.addEventListener("pointerup",end);card.addEventListener("pointercancel",end);
  });
  if(n.kind!=="recipe"){
   const port=btn("","port out"+(armed===n.id?" arming":""));port.setAttribute("aria-label","Connect "+n.name);port.title="Connect dataset to recipe";port.draggable=!busy;port.disabled=busy;
   port.addEventListener("click",e=>{e.stopPropagation();if(busy)return;armed=armed===n.id?"":n.id;statusText(armed?"Choose a recipe input port":"Ready");renderGraph();});
   port.addEventListener("dragstart",e=>{e.stopPropagation();e.dataTransfer?.setData("application/x-dt-wire",n.id);});card.append(port);
  }else for(let i=0;i<n.inputs!.length;i++){
   const port=btn("","port in"+(i?" second":"")+(n.inputs![i]?" connected":""));port.setAttribute("aria-label",label(n)+" "+(i?"right input":"left input"));port.title=i?"Right input":n.recipe==="join"?"Left input":"Input";port.disabled=busy;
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
  const opts:[string,string][]=[["","Choose dataset"],...nodes.filter(a=>a.kind!=="recipe"&&!depends(a.id,n.id)).map(a=>[a.id,a.name] as [string,string])];
  inputs.forEach((id,i)=>selectField(controls,n.recipe==="join"?(i?"Right dataset":"Left dataset"):"Dataset",opts,id,v=>{if(!v){inputs[i]="";invalidate(n);render();}else connect(v,n.id,i);}));
  const params=section(root,"Recipe configuration"),p=el("div","","fields");params.append(p);
  const change=(k:keyof RecipeConfig,v:string)=>{(config as unknown as Record<string,string>)[k]=v;invalidate(n);render();};
  const left=fields(inputs[0]),right=fields(inputs[1]);
  if(n.recipe==="join"){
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
  if(n.outputId){const output=nodes.find(a=>a.producer===n.id);if(output){const b=btn("Inspect output");b.addEventListener("click",()=>{selected=output.id;render();});root.append(b);}}
 }else{
  const d=resolved(n.id);if(!d)root.append(el("p","Run the connected recipe to build this dataset.","hint"));
  else {const q=section(root,"Quality & shape"),grid=el("div","","stat-grid");for(const [v,l] of [[fmt(d.rows),"Rows"],[String(d.columns.length),"Columns"],[d.profile.score+"/100","Audit score"],[fmt(d.profile.missing_cells),"Missing cells"]]){const s=el("div","","stat");s.append(el("strong",v),el("small",l));grid.append(s);}q.append(grid,el("p",d.profile.input_gate.passed?"Basic input check passed.":"Basic input check blocked.","hint"));const a=section(root,"Audit warnings"),list=el("ul","","audit-list");for(const w of d.profile.warnings.slice(0,5))list.append(el("li",w));if(!d.profile.warnings.length)list.append(el("li","No heuristic warnings."));a.append(list);a.append(el("p",d.operation+" · "+d.elapsed_ms+" ms transformation / "+d.audit_ms+" ms audit","hint"));void showPreview(d,section(root,"Data preview"),epoch);}
 }
 const del=btn("Remove from canvas","btn delete");del.disabled=busy;del.addEventListener("click",()=>remove(n));root.append(del);
}
function renderAssets(){
 $("assets").replaceChildren();$("dataset-count").textContent=String(datasets.length);
 if(!datasets.length)$("assets").append(el("p","Import a file or load the sample flow.","hint"));
 for(const d of datasets){const tile=btn("","tile");tile.dataset.datasetId=d.id;tile.draggable=!busy;tile.disabled=busy;const desc=el("span");desc.append(el("strong",d.name),el("small",fmt(d.rows)+" rows · "+d.columns.length+" cols"));tile.append(el("span","▤","tile-icon data-icon"),desc,el("span","⋮⋮","grip"));tile.addEventListener("click",()=>addSource(d.id));tile.addEventListener("dragstart",e=>e.dataTransfer?.setData("application/x-dt-dataset",d.id));$("assets").append(tile);}
}
function render(){renderAssets();renderGraph();renderInspector();for(const id of ["run","demo","empty-demo","upload","import","separator","clear","refresh"])($<HTMLButtonElement>(id)).disabled=busy;for(const b of document.querySelectorAll<HTMLButtonElement>("[data-recipe]")){b.disabled=busy;b.draggable=!busy;}}
async function refresh(){datasets=(await request<{datasets:Dataset[]}>("/api/state")).datasets;for(const r of nodes.filter(n=>n.kind==="recipe"&&n.outputId&&!data(n.outputId)))invalidate(r);render();}
async function action(task:()=>Promise<void>){if(busy)return;busy=true;render();try{await task();}catch(e){const msg=e instanceof Error?e.message:"Operation failed.";statusText(msg);log(msg,true);}finally{busy=false;render();}}
function loadDemo(){if(datasets.length&&!window.confirm("Replace the local workspace with fictional demo data?"))return;void action(async()=>{const response=await request<{datasets:Dataset[]}>("/api/demo",{});datasets=response.datasets;const [orders,customers]=datasets;if(!orders||!customers)throw Error("Demo data is unavailable.");nodes=[];sequence=0;const a:Node={id:newId(),kind:"source",name:orders.name,dataset:orders.id,x:24,y:105},b:Node={id:newId(),kind:"source",name:customers.name,dataset:customers.id,x:24,y:290};const j:Node={id:newId(),kind:"recipe",name:"Join",recipe:"join",inputs:[a.id,b.id],config:{...defaultConfig(),key:"customer_id"},status:"pending",x:248,y:198};const o:Node={id:newId(),kind:"output",name:"Enriched orders",producer:j.id,x:472,y:198};const f:Node={id:newId(),kind:"recipe",name:"Filter",recipe:"filter",inputs:[o.id],config:{...defaultConfig(),column:"amount",operator:"gt",value:"100"},status:"pending",x:696,y:198};const z:Node={id:newId(),kind:"output",name:"High-value orders",producer:f.id,x:920,y:198};nodes=[a,b,j,o,f,z];selected=j.id;armed="";$("log").replaceChildren();log("Sample flow loaded; no recipes executed yet.");statusText("Sample ready · run to build 2 outputs");render();fit();});}
function orderRecipes():Node[]{
 const result:Node[]=[],done=new Set<string>(),visiting=new Set<string>();
 function visit(r:Node){if(done.has(r.id))return;if(visiting.has(r.id))throw Error("Flow contains a cycle.");visiting.add(r.id);for(const id of r.inputs??[]){const n=get(id);if(!n||n.kind==="recipe")throw Error(label(r)+": connect all inputs.");if(n.kind==="source"&&!resolved(n.id))throw Error("A source dataset is unavailable.");if(n.kind==="output"){const producer=get(n.producer);if(!producer||producer.kind!=="recipe")throw Error("Output has no recipe.");visit(producer);}}if(r.recipe==="join"&&!r.config?.key)throw Error("Join: select a shared key.");if(r.recipe==="filter"&&!r.config?.column)throw Error("Filter: select a column.");visiting.delete(r.id);done.add(r.id);result.push(r);}
 for(const r of nodes.filter(n=>n.kind==="recipe"))visit(r);return result;
}
function typedValue(col:Column,operator:string,v:string):string|boolean|number|null{
 if(["is_null","not_null"].includes(operator))return null;
 if(col.kind==="integer"){if(!/^[+-]?[0-9]{1,20}$/.test(v.trim()))throw Error("Enter a whole integer.");return v.trim();}
 if(col.kind==="number"){const n=Number(v);if(!v.trim()||!Number.isFinite(n)||(Number.isInteger(n)&&!Number.isSafeInteger(n)))throw Error("Enter a finite, safely represented numeric value.");return n;}
 if(col.kind==="boolean"){if(!["true","false"].includes(v.toLowerCase()))throw Error("Enter true or false.");return v.toLowerCase()==="true";}return v;
}
function runFlow(){void action(async()=>{await refresh();const ordered=orderRecipes();if(!ordered.length)throw Error("Add a recipe to run the flow.");let built=0;for(const r of ordered){if(r.outputId&&data(r.outputId))continue;
 r.status="running";delete r.error;statusText("Running "+label(r)+"…");log("Running "+label(r));selected=r.id;render();
 try{const l=resolved(r.inputs![0]),rr=resolved(r.inputs![1]),c=r.config!;if(!l)throw Error("Input is not built.");let d:Dataset;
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
$("viewport").addEventListener("dragover",e=>{if(!busy&&e.dataTransfer?.types.some(t=>t==="application/x-dt-recipe"||t==="application/x-dt-dataset"))e.preventDefault();});
$("viewport").addEventListener("drop",e=>{if(busy)return;const k=e.dataTransfer?.getData("application/x-dt-recipe"),d=e.dataTransfer?.getData("application/x-dt-dataset");if(!k&&!d)return;e.preventDefault();const p=point(e);if(k==="join"||k==="filter")addRecipe(k,p.x,p.y);else if(d)addSource(d,p.x,p.y);});
$("import").addEventListener("click",()=>$<HTMLInputElement>("upload").click());$("upload").addEventListener("change",e=>{const input=e.target as HTMLInputElement,f=input.files?.[0],delimiter=$<HTMLSelectElement>("separator").value;if(!f)return;void action(async()=>{try{if(f.size>4_000_000)throw Error("CSV is too large (4 MB maximum).");const csv=new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer());const d=await request<Dataset>("/api/upload",{name:f.name,csv,delimiter});datasets.push(d);log("Imported "+d.name+" · "+d.columns.length+" columns");statusText(d.columns.length===1?"Imported 1 column · check separator if unexpected":"Imported "+d.columns.length+" columns");}finally{input.value="";}});});
window.addEventListener("resize",()=>applyZoom());void action(async()=>{await refresh();fit();});
export {};
