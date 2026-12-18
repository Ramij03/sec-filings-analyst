"use strict";
// All text from the server (answers, filing snippets, URLs) is untrusted: it goes in via textContent only.

const $ = (id) => document.getElementById(id);
const SEC_URL = /^https:\/\/www\.sec\.gov\//;
const MARKERS = /\[([FC]\d+(?:\s*,\s*[FC]\d+)*)\]/g;
const MAX_CHARS = 500;
const MAX_COMPANIES = 5; // same limit as the planner (graph/state.py)
const STEPS = {
  plan: "Understood the question",
  fetch_metrics: "Looked up reported figures (XBRL)",
  retrieve_text: "Searched the filing text",
  generate: "Drafted an answer",
  verify: "Checked every number and citation",
  respond: "Done",
};

const RUNNING = { // what the pipeline is doing after each finished step
  start: "Reading your question", plan: "Looking in the filings", fetch_metrics: "Working on the answer",
  retrieve_text: "Writing the answer", generate: "Checking every number and citation", verify: "Finishing",
};
const TOPICS = [ // [label, wording in the question, metric to chart]; "risks" is about the text of one filing
  ["Revenue", "revenue", "revenue"], ["Net income", "net income", "net_income"],
  ["Operating income", "operating income", "operating_income"], ["Gross margin", "gross margin", "gross_margin"],
  ["Operating margin", "operating margin", "operating_margin"], ["Net margin", "net margin", "net_margin"],
  ["R&D spending", "R&D spending", "r_and_d"], ["Cash flow", "operating cash flow", "operating_cash_flow"],
  ["Diluted EPS", "diluted EPS", "eps_diluted"], ["Main risks", "risks", null],
];
const START_WITH = ["AAPL", "MSFT", "NVDA"]; // so the explorer shows something real on arrival
// SEC names are often capitals ("AMAZON COM INC"); these do not come out right by rule
const NAMES = { AMZN: "Amazon", COP: "ConocoPhillips", FDX: "FedEx", IBM: "IBM", JPM: "JPMorgan Chase", KO: "Coca-Cola",
  LOW: "Lowe's", MCD: "McDonald's", NEE: "NextEra Energy", PEP: "PepsiCo", SCHW: "Charles Schwab",
  UNH: "UnitedHealth", UPS: "United Parcel Service", NVDA: "NVIDIA", GS: "Goldman Sachs" };
const TABS = ["chart", "figures", "sources", "reasoning"];

let requestId = null;
let busy = false;
let companies = [];
let topic = TOPICS[0];
let picked = [];      // tickers, in the order they were picked
let asked = 0;        // counts questions, so a late reply to an old one is dropped
let timer = null;
const figureCache = new Map();

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  node.append(...children); // strings become text nodes
  return node;
}

function show(id, on = true) { $(id).hidden = !on; }

function updateCount() {
  $("count").textContent = `${$("question").value.length} / ${MAX_CHARS}`;
}

async function loadCompanies() {
  try {
    const r = await fetch("/companies");
    const d = await r.json();
    $("coverage").textContent = `${d.companies.length} large US companies`;
    renderStats(d.companies);
    renderExamples(d.examples);
    renderBuilder(d.companies);
  } catch {
    // the page still answers typed questions; only the examples and the builder are missing
  }
}

function renderExamples(list) {
  $("examples").replaceChildren(...list.map((q) => {
    const b = el("button", { type: "button", class: "example" }, q);
    b.addEventListener("click", () => { setQuestion(q); ask(q); });
    return b;
  }));
}

function renderStats(list) {
  const filings = list.reduce((n, c) => n + c.years.length, 0);
  $("stats").replaceChildren(...[[list.length, "companies"], [filings, "annual reports"], ["SEC", "source of every figure"]]
    .map(([n, label]) => el("div", {}, el("dt", {}, label), el("dd", {}, String(n)))));
  show("stats");
}

function shortName(ticker, name) {
  if (NAMES[ticker]) return NAMES[ticker];
  let n = name.replace(/\s*\/.*$/, "").replace(/,?\s+(inc|corp|co|company|companies|ltd|plc)\.?$/i, "").replace(/\s*&$/, "").replace(/,$/, "");
  if (n === n.toUpperCase()) {
    n = n.split(" ").map((w) => (w === ticker || /[&\d]/.test(w) ? w : w[0] + w.slice(1).toLowerCase())).join(" ");
  }
  return n.replace(" Of ", " of ");
}

async function loadFigures(tickers, metric, start, end) {
  const key = new URLSearchParams([...tickers.map((t) => ["ticker", t]), ["metric", metric], ["start", start], ["end", end]]).toString();
  if (!figureCache.has(key)) {
    const r = await fetch(`/figures?${key}`);
    if (!r.ok) throw new Error(`figures: ${r.status}`);
    figureCache.set(key, (await r.json()).rows);
  }
  return figureCache.get(key);
}

function setQuestion(q) { $("question").value = q; updateCount(); }

// --- question builder ---

function sharedYears(picked) {
  return picked.length ? picked[0].years.filter((y) => picked.every((c) => c.years.includes(y))).sort() : [];
}

function buildQuestion(tickers, topic, from, to) {
  const names = tickers.length > 1 ? `${tickers.slice(0, -1).join(", ")} and ${tickers.at(-1)}` : tickers[0];
  if (topic === "risks") return `What are the main risks ${names} ${tickers.length > 1 ? "describe" : "describes"} in the fiscal ${to} 10-K?`;
  if (from >= to) return tickers.length > 1 ? `Compare ${names} ${topic} in fiscal ${to}.` : `What was ${names} ${topic} in fiscal ${to}?`;
  return tickers.length > 1 ? `Compare ${names} ${topic} from fiscal ${from} to fiscal ${to}.`
    : `How did ${names} ${topic} change from fiscal ${from} to fiscal ${to}?`;
}

function fillYears(select, years, fallback) {
  const keep = years.includes(Number(select.value)) ? Number(select.value) : fallback;
  select.replaceChildren(...(years.length ? years.map((y) => el("option", { value: y }, `FY${y}`)) : [el("option", { value: "" }, "—")]));
  if (years.length) select.value = keep;
  select.disabled = !years.length;
}

function updateBuilder() {
  const years = sharedYears(companies.filter((c) => picked.includes(c.ticker)));
  const [, wording, metric] = topic;
  for (const b of $("companies").children) b.setAttribute("aria-pressed", picked.includes(b.value));
  for (const b of $("topics").children) b.setAttribute("aria-pressed", b.value === wording);
  $("picked").replaceChildren(...picked.map((t) => {
    const b = el("button", { type: "button", class: "pick", value: t, "aria-label": `Remove ${t}` }, t, el("span", { "aria-hidden": "true" }, "×"));
    b.addEventListener("click", () => toggle(t));
    return b;
  }), el("a", { class: "add", href: "#company-filter" }, "+ Add company"));
  fillYears($("from"), years, years[0]);
  fillYears($("to"), years, years.at(-1));
  if (Number($("from").value) > Number($("to").value)) $("from").value = $("to").value;
  show("from-field", metric !== null);
  const tooMany = picked.length > MAX_COMPANIES;
  const ready = years.length > 0 && !tooMany;
  $("ask-built").disabled = !ready;
  $("built").textContent = !picked.length ? `Pick up to ${MAX_COMPANIES} companies to start.`
    : tooMany ? `Pick up to ${MAX_COMPANIES} companies. You have ${picked.length}.`
      : ready ? buildQuestion(picked, wording, Number($("from").value), Number($("to").value))
        : "These companies have no fiscal year in common here.";
  showLive(ready ? metric : undefined);
}

async function showLive(metric) {
  const label = topic[0];
  const key = $("built").textContent; // what is on screen now; a slower reply for an older choice is dropped
  const note = (text) => { $("live-title").textContent = label; $("live").replaceChildren(el("p", { class: "muted empty" }, text)); };
  if (metric === undefined) { note("The chart appears here once your choice works."); return; }
  if (metric === null) { note("Risks are in the text of the filing, not in a table. Ask, and you get a summary with sources."); return; }
  try {
    const rows = (await loadFigures(picked, metric, $("from").value, $("to").value));
    if ($("built").textContent !== key) return;
    const shown = rows.filter((f) => f.metric === metric);
    if (!shown.length) { note("Not reported under a standard tag by these companies."); return; }
    drawChart(metric, shown, { title: $("live-title"), box: $("live"), changes: rows });
    const without = picked.filter((t) => !shown.some((f) => f.ticker === t));
    if (without.length) $("live").append(el("p", { class: "muted small" }, `Not reported by ${without.join(", ")}.`));
  } catch {
    if ($("built").textContent === key) note("The figures could not be loaded. You can still ask.");
  }
}

function toggle(ticker) {
  picked = picked.includes(ticker) ? picked.filter((t) => t !== ticker) : [...picked, ticker];
  updateBuilder();
}

function filterCompanies() {
  const find = $("company-filter").value.trim().toLowerCase();
  let hits = 0;
  for (const b of $("companies").children) {
    const hit = `${b.value} ${b.dataset.name}`.toLowerCase().includes(find);
    hits += hit;
    b.hidden = !hit;
  }
  show("no-company", hits === 0);
}

function renderBuilder(list) {
  companies = list;
  picked = START_WITH.filter((t) => list.some((c) => c.ticker === t));
  $("companies").replaceChildren(...list.map((c) => {
    const name = shortName(c.ticker, c.name);
    const b = el("button", { type: "button", class: "company", value: c.ticker, "data-name": `${name} ${c.name}` },
      el("b", {}, c.ticker), el("span", {}, name));
    if (c.years.length === 1) b.append(el("span", {}, `FY${c.years[0]} only`));
    b.addEventListener("click", () => toggle(c.ticker));
    return b;
  }));
  $("topics").replaceChildren(...TOPICS.map((t) => {
    const b = el("button", { type: "button", class: "chip", value: t[1] }, t[0]);
    b.addEventListener("click", () => { topic = t; updateBuilder(); });
    return b;
  }));
  $("company-filter").addEventListener("input", filterCompanies);
  for (const id of ["from", "to"]) $(id).addEventListener("change", updateBuilder);
  $("ask-built").addEventListener("click", () => { const q = $("built").textContent; setQuestion(q); ask(q); });
  updateBuilder();
  show("builder");
}

function reset() {
  requestId = null;
  $("progress").replaceChildren();
  stopWaiting();
  show("message", false);
  show("result", false);
  hideTip();
}

function startWaiting() {
  const started = Date.now();
  const tick = () => {
    const s = Math.floor((Date.now() - started) / 1000);
    $("timer").textContent = `${s} s`;
    show("slow", s >= 15);
  };
  $("early-title").textContent = "Preparing the evidence";
  $("early").replaceChildren(...[88, 64, 76].map((w) => {
    const line = el("div", { class: "skeleton", "aria-hidden": "true" });
    line.style.width = `${w}%`;
    return line;
  }));
  show("early-note", false);
  tick();
  timer = setInterval(tick, 1000);
  show("status");
}

function stopWaiting() {
  clearInterval(timer);
  show("status", false);
}

async function showEarlyFigures(plan, turn) {
  // reported figures need no model: show them while the answer is written and checked
  const [metric] = plan.metrics;
  if (plan.abstain_reason || !metric || !plan.fiscal_years.length) return;
  try {
    const rows = await loadFigures(plan.tickers, metric, Math.min(...plan.fiscal_years), Math.max(...plan.fiscal_years));
    const shown = rows.filter((f) => f.metric === metric);
    if (turn !== asked || !shown.length) return;
    drawChart(metric, shown, { title: $("early-title"), box: $("early"), changes: rows });
    show("early-note");
  } catch { /* the answer brings its own figures */ }
}

function showMessage(text, examples, retry) {
  $("message-text").textContent = text;
  show("retry", Boolean(retry));
  show("message");
  if (examples && examples.length) renderExamples(examples);
}

function stepDetail(e) {
  switch (e.node) {
    case "plan": {
      const p = e.plan;
      if (p.abstain_reason) return "outside what the filings can answer";
      return [p.tickers.join(", "), p.fiscal_years.map((y) => `FY${y}`).join(", "),
        p.metrics.length ? p.metrics.map(pretty).join(", ") : p.intent].filter(Boolean).join(" · ");
    }
    case "fetch_metrics":
      return `${e.facts} found` + (e.missing.length ? `, ${e.missing.length} not reported` : "");
    case "retrieve_text": return `${e.chunks.length} passages`;
    case "generate": return e.attempt > 1 ? `retry ${e.attempt - 1}` : "";
    case "verify": return e.issues.length ? `${e.issues.length} problem(s) found` : "all supported";
    default: return "";
  }
}

function setRunning(text) {
  $("progress").querySelector(".pending")?.remove();
  if (text) $("progress").append(el("li", { class: "pending" }, text));
}

function addStep(e) {
  setRunning(null);
  $("progress").append(el("li", {}, el("span", {}, STEPS[e.node] || e.node, " ",
    el("span", { class: "muted" }, stepDetail(e))), el("span", { class: "ms" }, `${(e.ms / 1000).toFixed(1)} s`)));
  setRunning(RUNNING[e.node]);
}

function pretty(metric) {
  return metric.replace(/_change_pct$/, " change, %").replaceAll("_", " ").replace("r and d", "R&D").replace("eps", "EPS");
}

function formatValue(value, unit) {
  const n = Number(value);
  if (!Number.isFinite(n)) return `${value} ${unit}`;
  return `${n.toLocaleString("en-US", { maximumFractionDigits: 4 })} ${unit}`;
}

function compact(value, unit) {
  // rounded for the chart only; the answer, table and tooltip keep the exact figure
  const n = Number(value);
  if (unit === "%") return `${n}%`;
  if (!unit.startsWith("USD")) return formatValue(value, unit);
  const short = Math.abs(n).toLocaleString("en-US", Math.abs(n) >= 1e6
    ? { notation: "compact", minimumFractionDigits: 1, maximumFractionDigits: 1 } : { maximumFractionDigits: 2 });
  return `${n < 0 ? "−" : ""}$${short}`;
}

function withMarkers(text) {
  // "[F1, C2]" markers become links to the matching source entry
  const out = [];
  let last = 0;
  for (const m of text.matchAll(MARKERS)) {
    out.push(text.slice(last, m.index));
    for (const id of m[1].split(",").map((s) => s.trim())) {
      out.push(el("a", { href: `#cite-${id}`, class: "marker", "data-cite": id, "aria-label": `Source ${id}` }, id));
    }
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function inline(text) {
  // **bold** and *italic* spans; everything else stays text
  return text.split(/(\*\*.+?\*\*|\*[^*\s][^*]*\*)/g).flatMap((part) => {
    if (/^\*\*.+\*\*$/.test(part)) return [el("strong", {}, ...withMarkers(part.slice(2, -2)))];
    if (/^\*[^*\s][^*]*\*$/.test(part)) return [el("em", {}, ...withMarkers(part.slice(1, -1)))];
    return withMarkers(part);
  });
}

function renderAnswerText(text) {
  // the model writes light Markdown (headings, nested bullets, bold, italic), built as DOM nodes, never parsed as HTML
  const box = $("answer");
  box.replaceChildren();
  let lists = []; // open lists, outermost first: {indent, ul}
  for (const line of text.split("\n")) {
    const bullet = line.match(/^(\s*)[*-]\s+(.*)$/);
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (bullet) {
      const indent = bullet[1].length;
      while (lists.length && lists.at(-1).indent > indent) lists.pop();
      if (!lists.length || lists.at(-1).indent < indent) {
        const ul = el("ul");
        (lists.at(-1)?.ul.lastElementChild || box).append(ul);
        lists.push({ indent, ul });
      }
      lists.at(-1).ul.append(el("li", {}, ...inline(bullet[2])));
    } else if (line.trim()) {
      lists = [];
      box.append(heading ? el("h3", {}, ...inline(heading[1])) : el("p", {}, ...inline(line)));
    }
  }
}

function badgeFor(a) {
  if (!a.abstained) {
    if (!a.verified) return ["Not checked", ""];
    return (a.notes || []).length ? ["Numbers checked; claim check unavailable", "warn"] : ["Verified", "ok"];
  }
  return a.verified === false ? ["Could not verify", "warn"] : ["Declined", ""];
}

function snippetNodes(text) {
  if (text.length <= 320) return [el("p", { class: "snippet" }, text)];
  return [el("p", { class: "snippet" }, `${text.slice(0, 280)}…`),
    el("details", {}, el("summary", {}, "Read the full passage"), el("p", { class: "snippet" }, text))];
}

function renderCitations(citations) {
  $("citations").replaceChildren(...citations.map((c) => {
    const source = c.kind === "fact" ? "Reported figure (XBRL)" : `Filing text${c.section ? `, Item ${c.section}` : ""}`;
    const head = el("div", { class: "cite-head" }, el("span", { class: "cite-id" }, c.id), el("span", { class: "muted" }, source));
    if (SEC_URL.test(c.filing_url)) {
      head.append(el("a", { href: c.filing_url, target: "_blank", rel: "noopener noreferrer" }, "Open filing ↗"));
    }
    return el("li", { id: `cite-${c.id}`, tabindex: "-1" }, head, ...snippetNodes(c.snippet));
  }));
}

function renderFigures(rows) {
  $("figures").tBodies[0].replaceChildren(...rows.map((f) => el("tr", { id: `figure-${f.id}`, tabindex: "-1" },
    el("td", {}, f.id), el("td", {}, f.ticker), el("td", {}, pretty(f.metric)), el("td", {}, `FY${f.fiscal_year}`),
    el("td", { class: "num" }, formatValue(f.value, f.unit)))));
}

// --- chart: one metric at a time, bars grouped by company, one shared zero-based scale ---

function chartable(rows) {
  const metrics = new Map();
  for (const f of rows) {
    if (/_change(_pct)?$/.test(f.metric) || !Number.isFinite(Number(f.value))) continue;
    metrics.set(f.metric, [...(metrics.get(f.metric) || []), f]);
  }
  return metrics;
}

function barSpans(values) {
  // each bar's start and width in % of the track; losses run left of zero
  const lo = Math.min(0, ...values);
  const range = Math.max(0, ...values) - lo || 1;
  return values.map((v) => ({ start: (Math.min(v, 0) - lo) / range * 100, width: Math.abs(v) / range * 100 }));
}

function overallChange(rows, ticker, metric) {
  // the server adds first-to-last after the year-on-year steps, so the last match covers the whole range
  const c = rows.filter((f) => f.ticker === ticker && (f.metric === `${metric}_change_pct`
    || (f.metric === `${metric}_change` && f.unit === "pp"))).at(-1);
  if (!c) return null;
  const n = Number(c.value);
  const size = Math.abs(n).toLocaleString("en-US", { maximumFractionDigits: 1 });
  return { text: `${n < 0 ? "▼" : "▲"} ${size}${c.unit === "pp" ? " pp" : "%"}`, up: n >= 0 };
}

function drawChart(metric, rows, { title, box, changes = [], jump = false }) {
  const name = pretty(metric);
  title.textContent = `${name[0].toUpperCase() + name.slice(1)} by fiscal year`;
  const spans = barSpans(rows.map((f) => Number(f.value)));
  const groups = new Map();
  rows.forEach((f, i) => {
    if (!groups.has(f.ticker)) {
      const change = overallChange(changes, f.ticker, metric);
      groups.set(f.ticker, el("div", { class: "group" }, el("h4", {}, f.ticker,
        ...(change ? [el("span", { class: change.up ? "delta up" : "delta" }, change.text)] : []))));
    }
    const value = compact(f.value, f.unit);
    const bar = el("span", { class: Number(f.value) < 0 ? "bar neg" : "bar" });
    bar.style.width = `${spans[i].width}%`; // set through the DOM: the page's CSP blocks style attributes
    bar.style.marginLeft = `${spans[i].start}%`;
    const tip = { class: "bar-row", "data-tip": `${f.ticker} ${name}, FY${f.fiscal_year}: ${formatValue(f.value, f.unit)}` };
    groups.get(f.ticker).append(el(jump ? "button" : "div", jump ? { ...tip, type: "button", "data-figure": f.id,
      "aria-label": `${f.ticker} FY${f.fiscal_year}: ${value}. Show in figures` } : tip,
    el("span", { class: "year" }, `FY${f.fiscal_year}`), el("span", { class: "track" }, bar, el("span", { class: "value" }, value))));
  });
  box.replaceChildren(...groups.values());
}

function renderChart(rows, planned) {
  const metrics = chartable(rows);
  // what was asked about first; inputs such as gross profit after it
  const order = [...metrics.keys()].sort((a, b) => (planned.indexOf(a) + 1 || 99) - (planned.indexOf(b) + 1 || 99));
  const buttons = order.map((m) => {
    const b = el("button", { type: "button", class: "chip" }, pretty(m));
    b.addEventListener("click", () => pick(m));
    return b;
  });
  function pick(metric) {
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", order[i] === metric));
    drawChart(metric, metrics.get(metric), { title: $("chart-title"), box: $("chart"), changes: rows, jump: true });
  }
  $("metrics").replaceChildren(...buttons);
  show("metrics", order.length > 1);
  if (order.length) pick(order[0]);
  return order.some((m) => metrics.get(m).length > 1); // one figure is a tile, not a chart
}

function renderTiles(rows, planned) {
  // the newest value of what was asked about, one tile per company
  const metrics = chartable(rows);
  const metric = planned.find((m) => metrics.has(m));
  const latest = new Map();
  for (const f of metrics.get(metric) || []) {
    if (!latest.has(f.ticker) || f.fiscal_year > latest.get(f.ticker).fiscal_year) latest.set(f.ticker, f);
  }
  $("tiles").replaceChildren(...[...latest.values()].map((f) => {
    const change = overallChange(rows, f.ticker, metric);
    return el("li", { class: "tile", "data-tip": formatValue(f.value, f.unit) },
      el("span", { class: "muted small" }, `${f.ticker} · ${pretty(metric)} · FY${f.fiscal_year}`),
      el("b", {}, compact(f.value, f.unit)),
      ...(change ? [el("span", { class: change.up ? "delta up" : "delta" }, change.text)] : []));
  }));
  show("tiles", latest.size > 0);
}

// --- tabs, jumps from a marker or bar to its evidence, tooltip ---

function selectTab(name) {
  for (const t of TABS) {
    $(`tab-${t}`).setAttribute("aria-selected", t === name);
    $(`tab-${t}`).tabIndex = t === name ? 0 : -1;
    show(`panel-${t}`, t === name);
  }
}

function jumpTo(tab, id) {
  const target = $(id);
  if (!target) return;
  hideTip();
  selectTab(tab);
  document.querySelectorAll(".lit").forEach((n) => n.classList.remove("lit"));
  target.classList.add("lit");
  target.focus({ preventScroll: true });
  target.scrollIntoView({ block: "center" });
}

function tipText(node) {
  if (node.dataset.tip) return node.dataset.tip;
  const text = $(`cite-${node.dataset.cite}`)?.querySelector(".snippet").textContent || "";
  return text.length > 220 ? `${text.slice(0, 220)}…` : text;
}

function showTip(ev) {
  const node = ev.target.closest?.("[data-tip], [data-cite]");
  const text = node && tipText(node);
  if (!text) { hideTip(); return; }
  const tip = $("tip");
  tip.textContent = text;
  tip.hidden = false;
  const at = node.getBoundingClientRect();
  const { width, height } = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(12, Math.min(at.left, document.documentElement.clientWidth - width - 12))}px`;
  tip.style.top = `${at.top > height + 12 ? at.top - height - 8 : at.bottom + 8}px`;
}

function hideTip() { $("tip").hidden = true; }

function reasoningRow(term, ...value) { return [el("dt", {}, term), el("dd", {}, ...value)]; }

function renderReasoning(a, nodes, cached) {
  const p = a.plan || {};
  const rows = [];
  if (p.intent) {
    rows.push(...reasoningRow("Plan", [p.intent, (p.tickers || []).join(", "),
      (p.fiscal_years || []).map((y) => `FY${y}`).join(", "), (p.metrics || []).map(pretty).join(", ")]
      .filter(Boolean).join(" · ")));
  }
  if (p.sub_questions && p.sub_questions.length) {
    rows.push(...reasoningRow("Sub-questions", el("ul", {}, ...p.sub_questions.map((q) => el("li", {}, q)))));
  }
  const search = nodes.find((n) => n.node === "retrieve_text");
  if (search) {
    const sections = [...new Set(search.chunks.map((c) => `${c.ticker} FY${c.fiscal_year}${c.section ? ` Item ${c.section}` : ""}`))];
    rows.push(...reasoningRow("Text searched", sections.join("; ") || "nothing found"));
  }
  const issues = [...(a.issues || []), ...(a.notes || [])];
  rows.push(...reasoningRow("Verification", a.verified === null ? "not run"
    : issues.length ? el("ul", {}, ...issues.map((i) => el("li", {}, i))) : "every number and citation supported"));
  if (nodes.length) {
    rows.push(...reasoningRow("Step timings", nodes.map((n) => `${n.node} ${n.ms} ms`).join(" · ")));
  }
  rows.push(...reasoningRow("Models", a.models.length ? a.models.join(", ") : "none needed"));
  rows.push(...reasoningRow("Tokens", `${a.input_tokens} in · ${a.output_tokens} out`));
  rows.push(...reasoningRow("Served", cached ? "from cache" : `${(a.latency_ms / 1000).toFixed(1)} s`));
  rows.push(...reasoningRow("Request id", requestId || ""));
  $("reasoning").replaceChildren(...rows);
}

function renderAnswer(e, nodes, question) {
  const a = e.answer;
  requestId = e.request_id;
  const [label, cls] = badgeFor(a);
  $("badge").textContent = label;
  $("badge").className = `badge ${cls}`;
  $("meta").textContent = [e.cached ? "cached answer" : `${(a.latency_ms / 1000).toFixed(1)} s`,
    a.models.join(", ")].filter(Boolean).join(" · ");
  renderAnswerText(a.text);
  const figures = a.metrics_table || [];
  const citations = a.citations || [];
  $("asked").textContent = question;
  renderFigures(figures);
  renderCitations(citations);
  renderReasoning(a, nodes, e.cached);
  renderTiles(a.abstained ? [] : figures, a.plan?.metrics || []);
  $("copy").textContent = "Copy answer";
  const has = { chart: renderChart(figures, a.plan?.metrics || []), figures: figures.length, sources: citations.length, reasoning: true };
  for (const t of TABS) show(`tab-${t}`, Boolean(has[t]));
  $("tab-figures").textContent = `Figures (${figures.length})`;
  $("tab-sources").textContent = `Sources (${citations.length})`;
  selectTab(TABS.find((t) => has[t]));
  document.querySelectorAll("#feedback button").forEach((b) => { b.disabled = false; });
  show("feedback-done", false);
  stopWaiting(); // the steps stay readable under "Steps"
  show("result");
}

function messageFor(status, body) {
  if (body && typeof body.detail === "string") return body.detail;
  if (status === 422) return `Please enter a question of up to ${MAX_CHARS} characters.`;
  return "Something went wrong. Please try again.";
}

function handle(e, nodes, question) {
  if (e.type === "node") {
    nodes.push(e);
    addStep(e);
    if (e.node === "plan") showEarlyFigures(e.plan, asked);
  }
  else if (e.type === "answer") renderAnswer(e, nodes, question);
  else if (e.type === "error") { stopWaiting(); showMessage(e.detail, null, true); }
}

async function ask(question) {
  question = question.trim();
  if (busy || !question) return;
  busy = true;
  asked += 1;
  reset();
  $("ask-btn").disabled = true;
  startWaiting();
  setRunning(RUNNING.start);
  $("output").scrollIntoView();
  const nodes = [];
  try {
    const r = await fetch("/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    if (!r.ok) {
      const body = await r.json().catch(() => null);
      stopWaiting();
      showMessage(messageFor(r.status, body), body && body.examples);
      return;
    }
    // EventSource cannot POST, so read the server-sent events from the response body
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const data = buffer.slice(0, cut).split("\n").find((l) => l.startsWith("data: "));
        buffer = buffer.slice(cut + 2);
        if (data) handle(JSON.parse(data.slice(6)), nodes, question);
      }
    }
  } catch {
    showMessage("Could not reach the server. Please try again.", null, true);
  } finally {
    busy = false;
    stopWaiting();
    $("ask-btn").disabled = false;
  }
}

async function copyAnswer() {
  const plain = [$("asked").textContent, $("answer").innerText, location.origin].join("\n\n");
  try {
    await navigator.clipboard.writeText(plain);
    $("copy").textContent = "Copied";
  } catch {
    $("copy").textContent = "Copy failed";
  }
}

async function sendFeedback(rating) {
  if (!requestId) return;
  const r = await fetch("/feedback", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ request_id: requestId, rating }),
  });
  if (r.ok) {
    document.querySelectorAll("#feedback button").forEach((b) => { b.disabled = true; });
    show("feedback-done");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("ask-form").addEventListener("submit", (ev) => { ev.preventDefault(); ask($("question").value); });
  $("question").addEventListener("input", updateCount);
  $("question").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); ask($("question").value); }
  });
  $("retry").addEventListener("click", () => ask($("question").value));
  $("copy").addEventListener("click", copyAnswer);
  document.addEventListener("keydown", (ev) => { // "/" jumps to the question box, as on many search pages
    if (ev.key !== "/" || ev.metaKey || ev.ctrlKey || ev.target.closest("input, textarea, select")) return;
    ev.preventDefault();
    $("question").focus();
  });
  $("feedback").addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-rating]");
    if (b) sendFeedback(b.dataset.rating);
  });
  $("result").addEventListener("click", (ev) => {
    const cite = ev.target.closest("[data-cite]");
    const bar = ev.target.closest("[data-figure]");
    if (cite) { ev.preventDefault(); jumpTo("sources", `cite-${cite.dataset.cite}`); }
    if (bar) jumpTo("figures", `figure-${bar.dataset.figure}`);
  });
  $("tabs").addEventListener("click", (ev) => {
    if (ev.target.role === "tab") selectTab(ev.target.id.slice(4));
  });
  $("tabs").addEventListener("keydown", (ev) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
    if (!step) return;
    const open = TABS.filter((t) => !$(`tab-${t}`).hidden);
    const next = open[(open.indexOf(ev.target.id.slice(4)) + step + open.length) % open.length];
    selectTab(next);
    $(`tab-${next}`).focus();
  });
  document.addEventListener("pointerover", showTip);
  document.addEventListener("focusin", showTip);
  document.addEventListener("scroll", hideTip, { passive: true });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") hideTip(); });
  loadCompanies();
});
