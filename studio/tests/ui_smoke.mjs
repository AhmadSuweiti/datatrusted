/** DOM integration smoke with the actual local Python HTTP server, not a browser rendering test. */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { JSDOM } from "jsdom";

const port = Number(process.env.STUDIO_TEST_PORT || 18767);
const base = "http://127.0.0.1:" + port;
const server = spawn(process.env.STUDIO_PYTHON || "python", ["server.py", "--port", String(port)], {stdio: "inherit"});
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(predicate, label) {
  for (let i=0;i<200;i++) { if (await predicate()) return; await sleep(25); }
  throw new Error("Timeout: " + label);
}
let dom;
try {
  await until(async()=>{ try { return (await fetch(base+"/api/state")).ok; } catch { return false; }}, "server start");
  const html = await (await fetch(base+"/workbench")).text();
  assert(html.includes("Datatrusted Studio"));
  dom = new JSDOM(html, {url:base, runScripts:"outside-only"});
  const win = dom.window;
  win.fetch = (path, options) => fetch(new URL(path, base), options);
  win.confirm = () => true;
  win.TextDecoder = TextDecoder;
  win.eval(await readFile("dist/app.js","utf8"));
  const $ = id => win.document.getElementById(id);
  const change = (id, value) => {$ (id).value = value; $(id).dispatchEvent(new win.Event("change",{bubbles:true}));};
  const submit = id => $(id).dispatchEvent(new win.Event("submit",{bubbles:true,cancelable:true}));
  await until(()=>!$("empty-demo").disabled, "initial load");
  $("empty-demo").click();
  await until(()=>$("preview-limit").textContent==="Showing 8 of 8" && !$("join-tab").disabled,"demo preview");
  $("join-tab").click();
  const risky = [...$("join-right").options].find(o=>o.textContent==="Customers (duplicate key)");
  change("join-right", risky.value);
  $("inspect").click();
  await until(()=>$("join-plan").textContent.includes("Join blocked") && !$("inspect").disabled,"blocked plan");
  assert($("execute-join").disabled);
  const good = [...$("join-right").options].find(o=>o.textContent==="Customers");
  change("join-right",good.value);
  $("inspect").click();
  await until(()=>$("join-plan").textContent.includes("Join checks passed") && !$("execute-join").disabled,"safe plan");
  submit("join-form");
  await until(()=>$("title").textContent==="Orders + Customers" && !$("filter-tab").disabled,"joined dataset");
  assert($("comparison").textContent.includes("8 → 8 rows"));
  $("filter-tab").click();
  change("filter-column","amount"); change("filter-op","gt");
  $("filter-value").value = "100"; submit("filter-form");
  await until(()=>$("preview-limit").textContent==="Showing 3 of 3" && !$("filter-tab").disabled,"filtered dataset");
  assert($("comparison").textContent.includes("8 → 3 rows"));
  assert($("audit").textContent.includes("Full current dataset audit"));
  // Exercise user-supplied strings as text nodes, not markup.
  const raw = new TextEncoder().encode("id\n1\n");
  Object.defineProperty($("upload"), "files", {configurable:true,value: [{
    name:"<img onerror=alert(1)>",size:raw.length,arrayBuffer:async()=>raw.buffer
  }]});
  $("upload").dispatchEvent(new win.Event("change",{bubbles:true}));
  await until(()=>$("title").textContent==="<img onerror=alert(1)>" && $("preview-limit").textContent==="Showing 1 of 1" && !$("filter-tab").disabled,"import as text");
  assert.equal(win.document.querySelectorAll("img").length,0);
  const wide = new TextEncoder().encode("invoice,line\n9007199254740990,1\n9007199254740991,2\n9007199254740992,3\n9007199254740993,4\n");
  Object.defineProperty($("upload"), "files", {configurable:true,value: [{name:"wide.csv",size:wide.length,arrayBuffer:async()=>wide.buffer}]});
  $("upload").dispatchEvent(new win.Event("change",{bubbles:true}));
  await until(()=>$("title").textContent==="wide.csv" && $("preview-limit").textContent==="Showing 4 of 4" && !$("filter-tab").disabled,"wide integer import");
  change("filter-column","invoice"); change("filter-op","eq");
  $("filter-value").value="9007199254740990.9"; submit("filter-form");
  await until(()=>$("notice").textContent.includes("Enter a whole integer") && !$("filter-tab").disabled,"reject fractional integer literal");
  assert.equal($("title").textContent,"wide.csv");
  $("filter-value").value="9007199254740993"; submit("filter-form");
  await until(()=>$("preview-limit").textContent==="Showing 1 of 1" && $("title").textContent.includes("wide.csv · filter") && !$("filter-tab").disabled,"exact wide integer filter");
  assert.deepEqual([...win.document.querySelectorAll("#table tbody tr td")].map(td=>td.textContent),["1","9007199254740993","4"]);
  change("csv-delimiter", ";");
  const localized = new TextEncoder().encode("\ufeffرمز;المدينة\r\n001;عمّان\r\n1;إربد");
  Object.defineProperty($("upload"), "files", {configurable:true,value: [{name:"localized.csv",size:localized.length,arrayBuffer:async()=>localized.buffer}]});
  $("upload").dispatchEvent(new win.Event("change",{bubbles:true}));
  await until(()=>$("title").textContent==="localized.csv" && $("preview-limit").textContent==="Showing 2 of 2" && !$("upload-button").disabled,"localized semicolon file");
  await until(()=>win.document.querySelectorAll("#table tbody td").length===6,"localized preview");
  assert.deepEqual([...win.document.querySelectorAll("#table tbody td")].map(td=>td.textContent),["1","001","عمّان","2","1","إربد"]);
  assert($("notice").textContent.includes("semicolon (2 columns)"));
  assert($("lineage").textContent.includes("CSV import · semicolon"));
  console.log("DOM/API integration smoke passed: synthetic import, blocked join, checked join, filter, row counts, lineage and audit.");
} finally {
  dom?.window.close();
  server.kill();
}
