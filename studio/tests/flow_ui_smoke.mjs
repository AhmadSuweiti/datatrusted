import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {readFile} from "node:fs/promises";
import {JSDOM} from "jsdom";
const port=18785, base="http://127.0.0.1:"+port;
const server=spawn(process.env.STUDIO_PYTHON||"python",["server.py","--port",String(port)],{stdio:"inherit"});
const pause=ms=>new Promise(r=>setTimeout(r,ms));
async function until(check,label){for(let i=0;i<250;i++){if(await check())return;await pause(25);}throw Error("Timeout: "+label);}
let dom;
try{
 await until(async()=>{try{return(await fetch(base+"/api/state")).ok;}catch{return false;}},"server");
 dom=new JSDOM(await(await fetch(base)).text(),{url:base,runScripts:"outside-only"});
 const w=dom.window,posts=[];w.fetch=(p,o)=>{if(o?.method==="POST")posts.push([p,JSON.parse(o.body)]);return fetch(new URL(p,base),o);};w.confirm=()=>true;
 w.eval((await readFile("dist/flow.js","utf8")).replace(/export\s*\{\s*\};?\s*$/,""));const $=id=>w.document.getElementById(id);
 await until(()=>!$("demo").disabled,"initial");
 $("demo").click();await until(()=>$("node-count").textContent.includes("6 nodes")&&!$("run").disabled,"sample");
 assert.equal(w.document.querySelectorAll(".wire").length,5);
 $("run").click();await until(()=>$("flow-status").textContent.includes("Flow completed")&&!$("run").disabled,"run");
 assert.deepEqual(posts.filter(p=>["/api/join","/api/filter"].includes(p[0])).map(p=>p[0]),["/api/join","/api/filter"]);
 await until(()=>$("details").textContent.includes("Aud")&&$("details").querySelector("tbody")?.children.length===3,"preview");
 assert.equal(w.document.querySelectorAll(".node-status.done").length,4);
 const state=await(await fetch(base+"/api/state")).json();assert.equal(state.datasets.length,5);
 const preview=await(await fetch(base+"/api/preview/"+state.datasets.at(-1).id)).json();assert.deepEqual(preview.rows.map(r=>r[0]).sort(),["O-101","O-105","O-108"]);
 $("run").click();await until(()=>$("flow-status").textContent.includes("Flow is current")&&!$("run").disabled,"cached");
 assert.equal(posts.filter(p=>["/api/join","/api/filter"].includes(p[0])).length,2);
 const filter=w.document.querySelector('[data-recipe="filter"]');filter.click();assert.equal(w.document.querySelectorAll(".node").length,8);
 $("run").click();await until(()=>$("flow-status").textContent.includes("connect all inputs"),"missing");
 assert.equal(posts.filter(p=>["/api/join","/api/filter"].includes(p[0])).length,2);
 console.log("Flow DOM/API smoke: exact 3-row result, five edges, cached rerun and incomplete-flow guard.");
}finally{dom?.window.close();server.kill();}
