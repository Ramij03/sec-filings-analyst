"use strict";
// All text from the server (answers, filing snippets, URLs) is untrusted: it goes in via textContent only.

const $ = (id) => document.getElementById(id);
const SEC_URL = /^https:\/\/www\.sec\.gov\//;
const MARKERS = /\[([FC]\d+(?:\s*,\s*[FC]\d+)*)\]/g;
const MAX_CHARS = 500;
const STEPS = {
  plan: "Understood the question",
  fetch_metrics: "Looked up reported figures (XBRL)",
  retrieve_text: "Searched the filing text",
  generate: "Drafted an answer",
  verify: "Checked every number and citation",
  respond: "Done",
};

let requestId = null;
let busy = false;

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
    $("coverage").textContent = d.companies.map((c) => `${c.ticker} (FY${Math.min(...c.years)}–${Math.max(...c.years)})`).join(", ");
    renderExamples(d.examples);
  } catch {
    $("coverage").textContent = "the ingested companies";
  }
}

function renderExamples(list) {
  $("examples").replaceChildren(...list.map((q) => {
    const b = el("button", { type: "button", class: "chip" }, q);
    b.addEventListener("click", () => { $("question").value = q; updateCount(); ask(q); });
    return b;
  }));
}

function reset() {
  requestId = null;
  $("progress").replaceChildren();
  show("status", false);
  show("message", false);
  show("result", false);
}

function showMessage(text, examples) {
  $("message").textContent = text;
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

function addStep(e) {
  show("status");
  $("progress").append(el("li", {}, STEPS[e.node] || e.node, " ",
    el("span", { class: "detail" }, stepDetail(e)), el("span", { class: "ms" }, `${e.ms} ms`)));
}

function pretty(metric) { return metric.replaceAll("_", " "); }

function formatValue(value, unit) {
  const n = Number(value);
  if (!Number.isFinite(n)) return `${value} ${unit}`;
  return `${n.toLocaleString("en-US", { maximumFractionDigits: 4 })} ${unit}`;
}

function withMarkers(text) {
  // "[F1, C2]" markers become links to the matching source entry
  const out = [];
  let last = 0;
  for (const m of text.matchAll(MARKERS)) {
    out.push(text.slice(last, m.index));
    const ids = m[1].split(",").map((s) => s.trim());
    ids.forEach((id, i) => {
      out.push(el("a", { href: `#cite-${id}`, class: "marker" }, `[${id}]`));
      if (i < ids.length - 1) out.push(" ");
    });
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

function inline(text) {
  // **bold** spans; everything else stays text
  return text.split(/(\*\*[^*]+\*\*)/g).flatMap((part) =>
    /^\*\*[^*]+\*\*$/.test(part) ? [el("strong", {}, ...withMarkers(part.slice(2, -2)))] : withMarkers(part));
}

function renderAnswerText(text) {
  // the model writes light Markdown: paragraphs, "*" / "-" bullets and **bold**, built as DOM nodes, never parsed as HTML
  const box = $("answer");
  box.replaceChildren();
  let list = null;
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[*-]\s+(.*)$/);
    if (bullet) {
      if (!list) { list = el("ul"); box.append(list); }
      list.append(el("li", {}, ...inline(bullet[1])));
    } else {
      list = null;
      if (line.trim()) box.append(el("p", {}, ...inline(line)));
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

function renderCitations(citations) {
  $("citations").replaceChildren(...citations.map((c) => {
    const source = c.kind === "fact" ? "Reported figure (XBRL)" : `Filing text${c.section ? `, Item ${c.section}` : ""}`;
    const snippet = c.snippet.length > 420 ? `${c.snippet.slice(0, 420)}…` : c.snippet;
    const head = el("div", { class: "cite-head" }, el("span", { class: "cite-id" }, `[${c.id}]`),
      el("span", { class: "muted" }, source));
    if (SEC_URL.test(c.filing_url)) {
      head.append(el("a", { href: c.filing_url, target: "_blank", rel: "noopener noreferrer" }, "Open filing ↗"));
    }
    return el("li", { id: `cite-${c.id}` }, head, el("p", { class: "snippet" }, snippet));
  }));
  show("citations-wrap", citations.length > 0);
}

function renderFigures(rows) {
  $("figures").tBodies[0].replaceChildren(...rows.map((f) => el("tr", {},
    el("td", {}, f.id), el("td", {}, f.ticker), el("td", {}, pretty(f.metric)), el("td", {}, `FY${f.fiscal_year}`),
    el("td", { class: "num" }, formatValue(f.value, f.unit)))));
  show("figures-wrap", rows.length > 0);
}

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
    const sections = [...new Set(search.chunks.map((c) => `${c.ticker} FY${c.fiscal_year} Item ${c.section}`))];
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
  $("reasoning-body").replaceChildren(...rows);
}

function renderAnswer(e, nodes) {
  const a = e.answer;
  requestId = e.request_id;
  const [label, cls] = badgeFor(a);
  $("badge").textContent = label;
  $("badge").className = `badge ${cls}`;
  $("meta").textContent = [e.cached ? "cached answer" : `${(a.latency_ms / 1000).toFixed(1)} s`,
    a.models.join(", ")].filter(Boolean).join(" · ");
  renderAnswerText(a.text);
  renderFigures(a.metrics_table || []);
  renderCitations(a.citations || []);
  renderReasoning(a, nodes, e.cached);
  document.querySelectorAll("#feedback button").forEach((b) => { b.disabled = false; });
  show("feedback-done", false);
  show("result");
}

function messageFor(status, body) {
  if (body && typeof body.detail === "string") return body.detail;
  if (status === 422) return `Please enter a question of up to ${MAX_CHARS} characters.`;
  return "Something went wrong. Please try again.";
}

function handle(e, nodes) {
  if (e.type === "node") { nodes.push(e); addStep(e); }
  else if (e.type === "answer") renderAnswer(e, nodes);
  else if (e.type === "error") showMessage(e.detail);
}

async function ask(question) {
  question = question.trim();
  if (busy || !question) return;
  busy = true;
  reset();
  $("ask-btn").disabled = true;
  $("ask-btn").textContent = "Answering…";
  const nodes = [];
  try {
    const r = await fetch("/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }),
    });
    if (!r.ok) {
      const body = await r.json().catch(() => null);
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
        if (data) handle(JSON.parse(data.slice(6)), nodes);
      }
    }
  } catch {
    showMessage("Could not reach the server. Please try again.");
  } finally {
    busy = false;
    $("ask-btn").disabled = false;
    $("ask-btn").textContent = "Ask";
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
  $("feedback").addEventListener("click", (ev) => {
    const b = ev.target.closest("button[data-rating]");
    if (b) sendFeedback(b.dataset.rating);
  });
  loadCompanies();
});
