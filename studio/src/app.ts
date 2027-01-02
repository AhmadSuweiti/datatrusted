type Kind = "integer" | "number" | "boolean" | "text";
type Column = { name: string; dtype: string; kind: Kind };
type Profile = { score: number; summary: string; warnings: string[]; missing_cells: number;
  duplicate_rows: number; input_gate: { passed: boolean; issues: { code: string }[] } };
type Dataset = { id: string; name: string; rows: number; columns: Column[]; profile: Profile;
  parents: string[]; operation: string; elapsed_ms: number; audit_ms: number };
type State = { datasets: Dataset[]; limits: { rows: number; columns: number; cells: number; preview_rows: number } };
type Cell = string | number | boolean | null;
type Preview = { id: string; rows: Cell[][] };
type Plan = { allowed: boolean; reasons: string[]; max_output_rows: number | null; output_columns: number | null;
  inspection_ms: number; report: { warnings: string[]; left_duplicates: number; right_duplicates: number;
    unmatched_left: number; unmatched_right: number; is_many_to_many: boolean } | null };
class APIError extends Error { constructor(message: string, public plan?: Plan) { super(message); } }

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const node = <K extends keyof HTMLElementTagNameMap>(tag: K, text = "", className = "") => {
  const el = document.createElement(tag); el.textContent = text; if (className) el.className = className; return el;
};
function clear(id: string) { $(id).replaceChildren(); return $(id); }
function fmt(n: number) { return n.toLocaleString(); }
let state: State = { datasets: [], limits: { rows: 100000, columns: 64, cells: 1000000, preview_rows: 40 } };
let selected = "";
let tab: "filter" | "join" = "filter";
let busy = false;
let previewToken = 0;
let currentPlan: Plan | undefined;
function active() { return state.datasets.find(d => d.id === selected); }
const controls = () => Array.from(document.querySelectorAll<HTMLInputElement | HTMLButtonElement | HTMLSelectElement>("input,button,select"));
function setBusy(flag: boolean) {
  busy = flag;
  for (const el of controls()) el.disabled = flag;
  if (!flag) {
    $("execute-join").toggleAttribute("disabled", !currentPlan?.allowed);
    $("inspect").toggleAttribute("disabled", !$<HTMLSelectElement>("join-right").value);
  }
}
async function request<T>(path: string, body?: object): Promise<T> {
  const res = await fetch(path, body === undefined ? {} : { method: "POST",
    headers: { "Content-Type": "application/json", "X-Datatrusted-Studio": "1" }, body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new APIError(data.error || "Request failed.", data.plan);
  return data as T;
}
function message(text = "", error = false) {
  const el = $("notice"); el.textContent = text; el.className = text ? (error ? "notice error" : "notice success") : "";
}
async function run(task: () => Promise<void>, status: string) {
  if (busy) return;
  setBusy(true); message(status);
  try { await task(); } catch (error) {
    if (error instanceof APIError && error.plan) renderPlan(error.plan);
    message(error instanceof Error ? error.message : "Operation failed.", true);
  } finally { setBusy(false); }
}
function setOptions(select: HTMLSelectElement, options: { value: string; label: string }[]) {
  select.replaceChildren(...options.map(o => { const option = node("option", o.label); option.value = o.value; return option; }));
}
function metric(label: string, value: string, note: string, tone = "") {
  const card = node("div", "", "metric " + tone); card.append(node("span", label, "metric-label"),
    node("strong", value, "metric-value"), node("small", note)); return card;
}
function updateOps() {
  const col = active()?.columns.find(c => c.name === $<HTMLSelectElement>("filter-column").value);
  const ops = [["eq", "Equals"], ["ne", "Not equal"]];
  if (col?.kind === "integer" || col?.kind === "number") ops.push(["gt", "Greater than"], ["gte", "Greater or equal"], ["lt", "Less than"], ["lte", "Less or equal"]);
  ops.push(["is_null", "Is null"], ["not_null", "Is not null"]);
  setOptions($<HTMLSelectElement>("filter-op"), ops.map(([value, label]) => ({value: value!, label: label!})));
  $<HTMLInputElement>("filter-value").placeholder = col?.kind === "integer" ? "Whole integer, e.g. 100" : col?.kind === "number" ? "e.g. 100.5" : col?.kind === "boolean" ? "true or false" : "Exact text";
  updateValueVisibility();
}
function updateValueVisibility() {
  $("filter-value-label").hidden = ["is_null", "not_null"].includes($<HTMLSelectElement>("filter-op").value);
}
function invalidatePlan() {
  currentPlan = undefined; $("join-plan").replaceChildren(); $("execute-join").setAttribute("disabled", "");
}
function updateKeys() {
  const left = active(); const right = state.datasets.find(d => d.id === $<HTMLSelectElement>("join-right").value);
  const keys = left?.columns.filter(c => right?.columns.some(r => r.name === c.name)) || [];
  const select = $<HTMLSelectElement>("join-keys");
  setOptions(select, keys.map(c => ({value: c.name, label: c.name})));
  const preferred = Array.from(select.options).find(o => o.value === "customer_id") || select.options[0];
  if (preferred) preferred.selected = true;
  invalidatePlan();
}
function renderTabs() {
  $("filter-form").hidden = tab !== "filter"; $("join-form").hidden = tab !== "join";
  for (const name of ["filter", "join"] as const) {
    const el = $(name + "-tab"); el.classList.toggle("active", tab === name); el.setAttribute("aria-selected", String(tab === name));
  }
}
function renderSidebar() {
  $("count").textContent = String(state.datasets.length);
  const list = clear("datasets");
  for (const d of state.datasets) {
    const item = node("button", "", "dataset" + (d.id === selected ? " selected" : ""));
    item.type = "button"; item.append(node("span", d.parents.length ? "↳" : "▦", "dataset-icon"));
    const content = node("span", "", "dataset-content");
    content.append(node("strong", d.name), node("small", fmt(d.rows) + " rows · " + d.columns.length + " cols"));
    item.append(content);
    item.addEventListener("click", () => select(d.id)); list.append(item);
  }
}
async function renderPreview(d: Dataset) {
  const token = ++previewToken;
  clear("table").append(node("p", "Loading preview…", "help"));
  try {
    const preview = await request<Preview>("/api/preview/" + d.id);
    if (token !== previewToken || d.id !== selected) return;
    const wrap = clear("table"); $("preview-limit").textContent = "Showing " + fmt(preview.rows.length) + " of " + fmt(d.rows);
    const table = node("table"), head = node("thead"), header = node("tr");
    header.append(node("th", "#"));
    for (const c of d.columns) { const th = node("th", c.name); th.append(node("small", c.dtype)); header.append(th); }
    head.append(header); table.append(head);
    const body = node("tbody");
    preview.rows.forEach((row, i) => { const tr = node("tr"); tr.append(node("td", String(i+1), "row-index"));
      for (const cell of row) tr.append(node("td", cell === null ? "NULL" : String(cell), cell === null ? "null" : ""));
      body.append(tr); });
    table.append(body); wrap.append(table);
    if (!preview.rows.length) wrap.append(node("p", "This dataset contains no rows.", "help"));
  } catch (e) { if (token === previewToken) message(e instanceof Error ? e.message : "Preview failed.", true); }
}
function renderAudit(d: Dataset) {
  const el = clear("audit");
  const status = node("div", "", "audit-status");
  status.append(node("strong", d.profile.input_gate.passed ? "Basic input check passed" : "Basic input check blocked",
    d.profile.input_gate.passed ? "good-text" : "bad-text"), node("small", "Checks flat, unique headers and non-empty input; no contract is inferred."));
  el.append(status, node("p", d.profile.summary, "audit-summary"));
  if (d.profile.input_gate.issues.length) el.append(node("p", d.profile.input_gate.issues.map(i => i.code).join(" · "), "bad-text"));
  const warnings = node("ul", "", "warnings");
  if (!d.profile.warnings.length) warnings.append(node("li", "No heuristic warnings reported."));
  else for (const w of d.profile.warnings) warnings.append(node("li", w));
  el.append(node("h3", "Audit warnings"), warnings, node("p", "Full current dataset audit · " + d.audit_ms + " ms · cached until a new dataset is created.", "help"));
}
function renderLineage(d: Dataset) {
  const lineage = clear("lineage"), comparison = clear("comparison"), seen = new Set<string>();
  function visit(id: string) {
    if (seen.has(id)) return; seen.add(id);
    const row = state.datasets.find(x => x.id === id); if (!row) return;
    row.parents.forEach(visit);
    const item = node("button", "", "lineage-step" + (id === d.id ? " current" : ""));
    item.type = "button";
    item.append(node("span", row.parents.length ? "↳" : "▦", "lineage-icon"));
    const texts = node("span", "", "lineage-content");
    texts.append(node("strong", row.name), node("small", row.operation + " · " + fmt(row.rows) + " rows"));
    item.append(texts); item.addEventListener("click", () => select(id)); lineage.append(item);
  }
  visit(d.id);
  if (d.parents.length) {
    const title = node("h3", "Before → after"); comparison.append(title);
    for (const id of d.parents) {
      const parent = state.datasets.find(x => x.id === id); if (!parent) continue;
      const compare = node("div", "", "comparison-row");
      compare.append(node("span", parent.name), node("strong", fmt(parent.rows) + " → " + fmt(d.rows) + " rows"),
      node("small", "Audit score " + parent.profile.score + " → " + d.profile.score + " / 100"));
      comparison.append(compare);
    }
    comparison.append(node("p", "Transformation: " + d.elapsed_ms + " ms · output audit: " + d.audit_ms + " ms. Audit score changes alone do not prove correctness.", "help"));
  }
}
function render() {
  renderSidebar(); invalidatePlan();
  const d = active();
  $("empty").hidden = !!d; $("workbench").hidden = !d;
  $("title").textContent = d?.name || "Your data, in focus.";
  $("subtitle").textContent = d ? d.operation + " · Keep every preparation step inspectable." : "Load a synthetic demo or import a CSV to start building a traceable workflow.";
  if (!d) return;
  clear("metrics").append(metric("ROWS", fmt(d.rows), d.columns.length + " columns"),
    metric("AUDIT SCORE", d.profile.score + "/100", "Heuristic score", "teal"),
    metric("MISSING CELLS", fmt(d.profile.missing_cells), "Full dataset audit"),
    metric("DUPLICATE ROWS", fmt(d.profile.duplicate_rows), "Full row duplicates"));
  renderAudit(d); renderLineage(d);
  setOptions($<HTMLSelectElement>("filter-column"), d.columns.map(c => ({value: c.name, label: c.name + " · " + c.kind})));
  updateOps();
  setOptions($<HTMLSelectElement>("join-right"), state.datasets.filter(x => x.id !== d.id).map(x => ({value:x.id,label:x.name})));
  updateKeys(); renderTabs();
  void renderPreview(d);
}
function select(id: string) { if (busy) return; selected = id; render(); }
async function refresh(id?: string) {
  state = await request<State>("/api/state");
  selected = id || state.datasets[0]?.id || "";
  render();
}
function joinParams() {
  return { left: selected, right: $<HTMLSelectElement>("join-right").value,
    keys: [...$<HTMLSelectElement>("join-keys").selectedOptions].map(o=>o.value),
    how: $<HTMLSelectElement>("join-how").value, cardinality: $<HTMLSelectElement>("join-cardinality").value };
}
function renderPlan(plan: Plan) {
  currentPlan = plan;
  const el = clear("join-plan");
  const report = node("div", "", "plan " + (plan.allowed ? "pass" : "block"));
  report.append(node("strong", plan.allowed ? "Join checks passed" : "Join blocked"));
  if (plan.report && plan.max_output_rows !== null) {
    report.append(node("p", "Output upper bound: " + fmt(plan.max_output_rows) + " rows · " + plan.output_columns + " columns",
      "help"), node("p", "Unmatched rows: " + fmt(plan.report.unmatched_left) + " left / " + fmt(plan.report.unmatched_right) + " right", "help"));
  } else report.append(node("p", "Match counts not checked because key types differ.", "help"));
  const notes = node("ul", "", "warnings"); for (const reason of [...plan.reasons, ...(plan.report?.warnings || [])]) notes.append(node("li", reason));
  report.append(notes, node("small", "Inspection: " + plan.inspection_ms + " ms")); el.append(report);
  $("execute-join").toggleAttribute("disabled", busy || !plan.allowed);
}
function loadDemo() {
  if (state.datasets.length && !window.confirm("Replace this in-memory workspace with the synthetic demo?")) return;
  void run(async () => { state = await request<State>("/api/demo", {}); selected = state.datasets[0]?.id || ""; render(); message("Synthetic demo loaded."); }, "Loading synthetic demo…");
}
$("demo").addEventListener("click", loadDemo); $("empty-demo").addEventListener("click", loadDemo);
$("reset").addEventListener("click", () => { if (state.datasets.length && window.confirm("Clear all datasets in this process?")) void run(async()=>{state=await request<State>("/api/reset",{});selected="";render();message("Workspace cleared.");},"Clearing…"); });
$("upload-button").addEventListener("click",()=> $<HTMLInputElement>("upload").click());
$<HTMLInputElement>("upload").addEventListener("change", e => {
  const input = e.target as HTMLInputElement; const file = input.files?.[0]; if (!file) return;
  const delimiter = $<HTMLSelectElement>("csv-delimiter").value;
  void run(async()=>{try {
    if(file.size>4_000_000) throw Error("CSV is too large (4 MB maximum).");
    const csv = new TextDecoder("utf-8", {fatal: true}).decode(await file.arrayBuffer());
    const d = await request<Dataset>("/api/upload",{name:file.name,csv,delimiter}); await refresh(d.id);
    const label = delimiter === ";" ? "semicolon" : "comma";
    message("Imported " + d.name + " using " + label + " (" + d.columns.length +
      (d.columns.length === 1 ? " column). If you expected more columns, check the CSV separator and re-import. A single-column file is valid." : " columns)."));
  } finally { input.value=""; }},"Importing and auditing CSV…");
});
$("filter-tab").addEventListener("click",()=>{tab="filter";renderTabs();});
$("join-tab").addEventListener("click",()=>{tab="join";renderTabs();});
$("filter-column").addEventListener("change",updateOps); $("filter-op").addEventListener("change",updateValueVisibility);
$("join-right").addEventListener("change",updateKeys); for (const id of ["join-keys","join-how","join-cardinality"]) $(id).addEventListener("change",invalidatePlan);
$("filter-form").addEventListener("submit",e=>{e.preventDefault();void run(async()=>{
  const column=$<HTMLSelectElement>("filter-column").value, operator=$<HTMLSelectElement>("filter-op").value;
  const text=$<HTMLInputElement>("filter-value").value, kind=active()?.columns.find(c=>c.name===column)?.kind;
  let value: string|number|boolean|null=text;
  if (operator==="is_null"||operator==="not_null") value=null;
  else if (kind==="integer") { if (!/^[+-]?[0-9]{1,20}$/.test(text.trim())) throw Error("Enter a whole integer without a decimal point or exponent."); value=text.trim(); }
  else if (kind==="number") { if (!text.trim() || !Number.isFinite(Number(text))) throw Error("Enter a finite number."); value=Number(text); if (Number.isInteger(value) && !Number.isSafeInteger(value)) throw Error("Integer exceeds the browser safe numeric precision."); }
  else if(kind==="boolean"){ if(!["true","false"].includes(text.toLowerCase())) throw Error("Enter true or false."); value=text.toLowerCase()==="true"; }
  const d=await request<Dataset>("/api/filter",{dataset:selected,column,operator,value}); await refresh(d.id);message("Filter created a new dataset.");
},"Filtering and auditing…");});
$("inspect").addEventListener("click",()=>void run(async()=>{renderPlan(await request<Plan>("/api/join/inspect",joinParams())); message("Join inspection complete.");},"Checking join integrity…"));
$("join-form").addEventListener("submit",e=>{e.preventDefault();void run(async()=>{
  const d=await request<Dataset>("/api/join",joinParams()); await refresh(d.id);message("Checked join created a new dataset.");
},"Joining and auditing…");});
void run(async()=>{await refresh();message();},"Connecting to local engine…");
