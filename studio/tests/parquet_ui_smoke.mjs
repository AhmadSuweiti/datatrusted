import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {readFile} from "node:fs/promises";
import {JSDOM} from "jsdom";
const port=Number(process.env.STUDIO_TEST_PORT||18769),base="http://127.0.0.1:"+port;
const server=spawn(process.env.STUDIO_PYTHON||"python",["server.py","--port",String(port),"--parquet-demo"],{stdio:"inherit"});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function until(check,label){for(let i=0;i<300;i++){if(await check())return;await sleep(25);}throw Error("Timeout: "+label);}
let dom;
try{
 await until(async()=>{try{return (await fetch(base+"/api/parquet")).ok;}catch{return false;}},"start");
 dom=new JSDOM(await (await fetch(base+"/parquet")).text(),{url:base,runScripts:"outside-only"});
 const win=dom.window;win.fetch=(path,opts)=>fetch(new URL(path,base),opts);
 // TypeScript emits an empty module export; jsdom evaluates script body only.
 win.eval((await readFile("dist/parquet.js","utf8")).replace(/export\s*\{\s*\};?\s*$/,""));
 const $=id=>win.document.getElementById(id);
 const downloads=[];
 win.URL.createObjectURL=blob=>{const reader=new win.FileReader();reader.onload=()=>downloads.push(JSON.parse(reader.result));reader.readAsText(blob);return "blob:local-test";};
 win.URL.revokeObjectURL=()=>{};
 win.HTMLAnchorElement.prototype.click=()=>{};
 const download=async(id)=>{const n=downloads.length;$(id).click();await until(()=>downloads.length===n+1,"export "+id);return downloads[n];};
 const source=async(id,value)=>{$(id).value=value;$(id).dispatchEvent(new win.Event("change"));await until(()=>!$(id).disabled,"schema selection");};
 const choose=(id,name)=>{
   const search=$(id+"-search");search.value=name;search.dispatchEvent(new win.Event("input"));
   const button=Array.from($(id+"-choices").querySelectorAll("button")).find(b=>b.dataset.column===name);
   assert(button&&!button.disabled);button.click();
 };
 const kick=()=> $("large-form").dispatchEvent(new win.Event("submit",{bubbles:true,cancelable:true}));
 const rows=()=>Array.from(win.document.querySelectorAll("#aggregate-table tbody tr"),r=>[...r.querySelectorAll("td")].map(td=>td.textContent)).sort();
 await until(()=>$("left-source").value==="orders"&&!$("large-workspace").hidden&&!$("run").disabled,"catalog").catch(e=>{console.error("notice",$("notice").textContent,"sources",$("left-source").innerHTML);throw e;});
 kick();
 await until(()=>$("result-badge").textContent.includes("2 groups")&&!$("run").disabled,"success");
 assert.deepEqual(rows(),[["101","North","2","19500"],["102","South","2","7500"]]);
 const first=await download("displayed-summary"),recipeA=await download("displayed-recipe");
 assert.equal(first.evidence.joined_rows,4);
 [...$("group-by-selected").querySelectorAll("button")].find(b=>b.title==="Remove campaign_id").click();
 await source("right-source","duplicates");kick();
 await until(()=>$("run-status").textContent.includes("Blocked")&&!$("run").disabled,"blocked");
 assert.deepEqual(rows(),[["101","North","2","19500"],["102","South","2","7500"]]);
 const second=await download("selected-summary");
 assert.equal(second.outcome,"blocked");assert.equal(second.evidence,null);assert.notEqual(second.run_id,first.run_id);
 assert.deepEqual(await download("displayed-summary"),first);
 assert.deepEqual(await download("displayed-recipe"),recipeA);
 const recipeB=await download("selected-recipe");assert.deepEqual(recipeB.group_by,["region"]);
 assert.deepEqual(await download("download"),recipeB);
 assert(!JSON.stringify(first).includes("campaign_id"));
 await source("right-source","campaigns");
 $("right-filter-column").value="region";$("right-filter-column").dispatchEvent(new win.Event("change"));
 $("right-filter-value").value="North";$("right-filter-value").dispatchEvent(new win.Event("input"));
 const filtered=await download("download");assert.equal(filtered.version,3);
 assert.deepEqual(filtered.filters,[{side:"right",column:"region",dtype:"VARCHAR",operator:"eq",value:"North"}]);
 kick();await until(()=>$("run-evidence").textContent.includes("ELIGIBLE LEFT / RIGHT ROWS")&&!$("run").disabled,"filtered run");
 assert.deepEqual(rows(),[["NULL","2","7500"],["North","2","19500"]]);
 const filteredSummary=await download("displayed-summary");assert.deepEqual(filteredSummary.evidence.eligible_rows,[4,1]);
 assert(!JSON.stringify(filteredSummary).includes("North"));
 $("right-filter-column").value="";$("right-filter-column").dispatchEvent(new win.Event("change"));

 // Restore original group order for subsequent precision scenario.
 $("group-by-selected").querySelector("button").click();choose("group-by","campaign_id");choose("group-by","region");
 await source("left-source","precision_orders");await source("right-source","precision_campaigns");kick();
 await until(()=>$("result-note").textContent.includes("Precision fixture")&&!$("run").disabled,"precision");
 assert.deepEqual(rows(),[["9007199254740992","A","2","9223372036854775809"],["9007199254740993","B","2","3"]]);
 const cells=[...win.document.querySelectorAll("#preview-table td")].map(x=>x.textContent);
 assert(["NULL","NaN","Infinity","-Infinity"].every(x=>cells.includes(x)));
 await until(()=>$("notice").textContent==="Recipe completed.","settled status");
 await source("left-source","header_orders");await source("right-source","header_mapping");
 assert($("run").disabled);assert($("schema-status").textContent.includes("unavailable"));
 for(const id of ["left-columns","right-columns","keys","group-by","sum-column"]){
   while($(id+"-selected").querySelector("button"))$(id+"-selected").querySelector("button").click();
 }
 choose("left-columns"," Campaign ID ");choose("left-columns","Ad, spend");
 choose("right-columns"," Campaign ID ");choose("right-columns","مدينة");
 choose("keys"," Campaign ID ");choose("group-by","مدينة");choose("sum-column","Ad, spend");
 assert(!$("run").disabled);kick();
 await until(()=>$("result-note").textContent.includes("Exact headers")&&!$("run").disabled,"exact headers");
 assert.deepEqual(rows(),[["Amman","1","12"],["Irbid","1","7"]]);
 await source("right-source","header_wrong_type");
 assert($("run").disabled);assert($("schema-status").textContent.includes("incompatible"));
 await source("right-source","header_mapping");assert(!$("run").disabled);
 await source("left-source","wide_schema");
 assert($("left-columns-choices").textContent.includes("of 1,000"));
 choose("left-columns","feature_0998");
 assert($("left-columns-selected").textContent.includes("feature_0998"));
 assert($("run").disabled);
 $("formula-demo").click();
 await until(()=>!$("run").disabled,"formula choices");
 assert.equal($("calculation").value,"difference");
 assert($("minuend-selected").textContent.includes("revenue_cents"));
 assert($("subtrahend-selected").textContent.includes("cost_cents"));
 kick();
 await until(()=>$("result-note").textContent.includes("3 of 6 rows contributed")&&!$("run").disabled,"formula");
 assert.deepEqual(rows(),[["A","3","2 of 3","18446744073709551610"],["B","1","0 of 1","NULL"],["C","1","1 of 1","0"],["D","1","0 of 1","NULL"]]);
 assert($("result-badge").textContent.includes("partial formula"));
 $("difference-name").value="CAMPAIGN";$("difference-name").dispatchEvent(new win.Event("input"));
 assert($("run").disabled);
 console.log("Parquet DOM/API integration passed: actual checked run, blocked result preserved, exact keys/sums and nonfinite/null.");
}finally{dom?.window.close();server.kill();}
