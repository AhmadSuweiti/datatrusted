import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {readFile} from "node:fs/promises";
import {JSDOM} from "jsdom";
const base="http://127.0.0.1:18787";
const server=spawn(process.env.STUDIO_PYTHON||"python",["server.py","--port","18787","--parquet-demo"],{stdio:"inherit"});
const pause=ms=>new Promise(r=>setTimeout(r,ms));
async function until(check,label){for(let i=0;i<400;i++){if(await check())return;await pause(25);}throw Error("Timeout: "+label);}
let dom;
try {
 await until(async()=>{try{return (await fetch(base+"/api/state")).ok;}catch{return false;}},"server");
 const response=await fetch(base+"/api/demo",{method:"POST",headers:{"Content-Type":"application/json","X-Datatrusted-Studio":"1"},body:"{}"});assert(response.ok);
 dom=new JSDOM(await(await fetch(base)).text(),{url:base,runScripts:"outside-only"});
 const w=dom.window,posts=[],ids=[];let wrong=true;
 w.fetch=async(p,o)=>{if(o?.method==="POST") posts.push([p,JSON.parse(o.body)]);const res=await fetch(new URL(p,base),o);
  if(p==="/api/parquet/runs"&&res.ok){const c=res.clone();ids.push((await c.json()).id);}
  if(wrong&&typeof p==="string"&&p.startsWith("/api/parquet/runs/")&&res.ok){wrong=false;return new Response(JSON.stringify({...await res.json(),id:"0".repeat(32)}),{status:200});}
  return res;};w.confirm=()=>true;
 w.eval((await readFile("dist/flow.js","utf8")).replace(/export\s*\{\s*\};?\s*$/,""));const $=id=>w.document.getElementById(id),q=s=>w.document.querySelector(s),click=s=>q(s).click();
 const field=(label,value)=>{const el=[...w.document.querySelectorAll("#details label")].find(l=>l.firstChild.textContent===label).querySelector("select");el.value=value;el.dispatchEvent(new w.Event("change"));};
 const port=(id,kind,which=0)=>w.document.querySelectorAll('[data-node-id="'+id+'"] .port.'+kind)[which].click();
 await until(()=>!$("parquet-recipe").hidden&&!$("run").disabled,"catalog");
 click('[data-catalog-id="formula_revenue"]');click('[data-catalog-id="formula_cost"]');click("[data-dataset-id]");click('[data-recipe="parquet_join"]');
 port("node-3","out");port("node-4","in");assert($("flow-status").textContent.includes("Incompatible"));
 port("node-1","out");port("node-4","in");port("node-2","out");port("node-4","in",1);
 assert.equal(q('[data-node-id="node-5"] .port.out'),null);
 [...$("details").querySelectorAll("button")].find(b=>b.textContent==="Inspect selected source schemas").click();
 await until(()=>!$("run").disabled&&$("details").textContent.includes("Shared key"),"schemas");
 field("Shared key","id");field("Group by",JSON.stringify([1,"cost_cents"]));
 $("run").click();await until(()=>!$("run").disabled&&$("details").textContent.includes("Run identity mismatch"),"wrong id");
 assert.equal(ids.length,1);assert(!q("#details tbody"));
 $("run").click();await until(()=>!$("run").disabled&&$("flow-status").textContent.includes("Flow completed"),"resume");
 assert.equal(ids.length,1);assert($("details").textContent.includes(ids[0]));
 const rows=[...w.document.querySelectorAll("#details tbody tr")].map(r=>[...r.children].map(c=>c.textContent).join(":")).sort();
 assert.deepEqual(rows,["0:1","20:2","3:1","NULL:2"]);
 const run=await(await fetch(base+"/api/parquet/runs/"+ids[0])).json();assert.equal(run.result.join_check.unmatched_left,1);assert.equal(run.result.joined_rows,6);
 $("run").click();await until(()=>!$("run").disabled&&$("flow-status").textContent.includes("Flow is current"),"cached");assert.equal(ids.length,1);
 click('[data-recipe="filter"]');const opts=[...$("details").querySelector("select").options].map(x=>x.value);assert(!opts.includes("node-5")&&!opts.includes("node-1"));
 assert.equal(posts.filter(([p])=>p==="/api/join"||p==="/api/filter").length,0);
 $("clear").click();click('[data-catalog-id="orders"]');click('[data-catalog-id="duplicates"]');click('[data-recipe="parquet_join"]');
 field("Left dataset","node-8");field("Right dataset","node-9"); // clear retains sequence
 [...$("details").querySelectorAll("button")].find(b=>b.textContent==="Inspect selected source schemas").click();
 await until(()=>!$("run").disabled&&$("details").textContent.includes("Shared key"),"duplicate schemas");
 field("Shared key","campaign_id");$("run").click();await until(()=>!$("run").disabled&&$("flow-status").textContent.includes("Flow blocked"),"duplicate block");
 const blocked=await(await fetch(base+"/api/parquet/runs/"+ids[1])).json();assert.equal(blocked.status,"blocked");assert.equal(blocked.result,null);assert(!$("details").querySelector("tbody"));
 console.log("Parquet flow DOM/API: exact groups and NULLs, stale run-ID rejection and same-run recovery, terminal and mixed-input guards, duplicate block.");
}finally{dom?.window.close();server.kill();}
