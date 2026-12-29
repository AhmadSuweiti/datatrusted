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
 const kick=()=> $("large-form").dispatchEvent(new win.Event("submit",{bubbles:true,cancelable:true}));
 const rows=()=>Array.from(win.document.querySelectorAll("#aggregate-table tbody tr"),r=>[...r.querySelectorAll("td")].map(td=>td.textContent)).sort();
 await until(()=>$("left-source").value==="orders"&&!$("large-workspace").hidden,"catalog").catch(e=>{console.error("notice",$("notice").textContent,"sources",$("left-source").innerHTML);throw e;});
 kick();
 await until(()=>$("result-badge").textContent.includes("2 groups")&&!$("run").disabled,"success");
 assert.deepEqual(rows(),[["101","North","2","19500"],["102","South","2","7500"]]);
 $("right-source").value="duplicates";kick();
 await until(()=>$("run-status").textContent.includes("Blocked")&&!$("run").disabled,"blocked");
 assert.deepEqual(rows(),[["101","North","2","19500"],["102","South","2","7500"]]);
 $("left-source").value="precision_orders";$("right-source").value="precision_campaigns";kick();
 await until(()=>$("result-note").textContent.includes("Precision fixture")&&!$("run").disabled,"precision");
 assert.deepEqual(rows(),[["9007199254740992","A","2","9223372036854775809"],["9007199254740993","B","2","3"]]);
 const cells=[...win.document.querySelectorAll("#preview-table td")].map(x=>x.textContent);
 assert(["NULL","NaN","Infinity","-Infinity"].every(x=>cells.includes(x)));
 await until(()=>$("notice").textContent==="Recipe completed.","settled status");
 console.log("Parquet DOM/API integration passed: actual checked run, blocked result preserved, exact keys/sums and nonfinite/null.");
}finally{dom?.window.close();server.kill();}
