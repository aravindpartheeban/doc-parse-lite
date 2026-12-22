const $ = (s) => document.querySelector(s);
const state = { doc: null, page: 1, mode: null, results: {}, busy: false, tab: "preview", engine: "loading" };

const MODES = [["auto", "Auto", "Use trustworthy PDF text per region; OCR the rest"]];  // until /api/health answers
const CLASS_COLORS = {
  "Title": "#1c1b19", "Section-header": "#0f6e5c", "Text": "#4f6bd8", "List-item": "#7c5cc4",
  "Table": "#c2410c", "Picture": "#a16207", "Caption": "#0e7490", "Formula": "#be185d",
  "Footnote": "#6b7280", "Page-header": "#6b7280", "Page-footer": "#6b7280", "Chart": "#b45309",
};
// PP-DocLayoutV4 labels grouped into display kinds (rendering + colours).
const KIND = {
  table: "Table", doc_title: "Title", paragraph_title: "Section-header", figure_title: "Caption",
  vision_footnote: "Caption", chart: "Chart", image: "Picture", header_image: "Picture", footer_image: "Picture",
  seal: "Picture", display_formula: "Formula", inline_formula: "Formula", formula_number: "Formula",
  header: "Page-header", footer: "Page-footer", number: "Page-footer", footnote: "Footnote", aside_text: "Footnote",
  text: "Text", content: "Text", abstract: "Text", reference: "List-item", reference_content: "List-item",
  algorithm: "Text", vertical_text: "Text",
};
const kind = (cls) => KIND[cls] || cls;
const color = (cls) => CLASS_COLORS[kind(cls)] || "#57534e";
// chart_type from the optional chart classifier: {label, confidence}; below 0.8 it is shown as uncertain
const chartType = (b) => b.chart_type
  ? { text: `${b.chart_type.label.replace(/_/g, " ")} ${Math.round(b.chart_type.confidence * 100)}%`,
      low: b.chart_type.confidence < 0.8 }
  : null;

/* ---------- utils ---------- */
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function inline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\n/g, "<br>");
}
const ALLOWED = new Set(["TABLE", "THEAD", "TBODY", "TR", "TH", "TD", "B", "I", "STRONG", "EM", "SUP", "SUB", "BR", "U"]);
function sanitizeTable(html) {
  const doc = new DOMParser().parseFromString(`<div>${html}</div>`, "text/html");
  const walk = (node) => {
    [...node.children].forEach((el) => {
      if (!ALLOWED.has(el.tagName)) { el.replaceWith(document.createTextNode(el.textContent)); return; }
      [...el.attributes].forEach((a) => { if (!["colspan", "rowspan"].includes(a.name)) el.removeAttribute(a.name); });
      walk(el);
    });
  };
  const root = doc.body.firstChild;
  walk(root);
  return root.innerHTML;
}
function renderBlock(b) {
  const c = (b.content ?? b.text ?? "").trim();
  switch (kind(b.class)) {
    case "Title": return `<h2>${inline(c.replace(/^#+\s*/, ""))}</h2>`;
    case "Section-header": return `<h3>${inline(c.replace(/^#+\s*/, ""))}</h3>`;
    case "Table": return c.startsWith("<") ? `<div class="tbl-wrap">${sanitizeTable(c)}</div>` : `<pre class="formula">${esc(c)}</pre>`;
    case "Formula": return `<span class="formula">${esc(c)}</span>`;
    case "Caption": return `<p><em>${inline(c)}</em></p>`;
    case "Picture": case "Chart":
      if (!c) return `<p class="figure">${esc(b.class)}</p>`;
      // chart text comes as blank-line separated parts: plain text, or an HTML table (legend / data labels)
      return c.split(/\n{2,}/).map((p) => p.startsWith("<table") ? `<div class="tbl-wrap">${sanitizeTable(p)}</div>`
                                                                 : `<p class="figure">${inline(p)}</p>`).join("");
    default: return `<p>${inline(c)}</p>`;
  }
}
function toast(msg, error = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (error ? " error" : "");
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), error ? 6000 : 2200);
}
const fmt = (s) => (s >= 60 ? `${Math.floor(s / 60)}m ${Math.round(s % 60)}s` : `${s.toFixed(1)}s`);

/* ---------- engine status ---------- */
async function pollHealth() {
  try {
    const h = await (await fetch("/api/health")).json();
    state.engine = h.status;
    const el = $("#engine");
    el.dataset.state = h.status;
    $("#engineText").textContent = h.status === "ready" ? "Ready" : h.status === "error" ? "Engine error" : "Loading";
    const tip = h.status === "error" ? h.error : h.engine;
    if (tip) {
      el.dataset.tooltip = tip;
      el.setAttribute("aria-label", `${$("#engineText").textContent}: ${tip}`);
    } else {
      delete el.dataset.tooltip;
      el.removeAttribute("aria-label");
    }
    if (!state.modesFromServer) { state.modesFromServer = true; renderModes(h.modes); }
    state.batch = !!h.batch;
    $("#batchEntry").hidden = !state.batch;
    syncButtons();
    if (!$("#batch").hidden) renderBatch();
    if (h.status === "loading") setTimeout(pollHealth, 1500);
  } catch { setTimeout(pollHealth, 3000); }
}

function renderModes(modes = MODES) {
  state.mode = batch.mode = modes[0][0];
  const html = modes.map(([m, label, title], i) =>
    `<button role="radio" aria-checked="${i === 0}" data-mode="${m}" title="${esc(title)}">${label}</button>`).join("");
  $("#mode").innerHTML = $("#batchMode").innerHTML = html;
}

/* ---------- upload ---------- */
async function upload(file) {
  const fd = new FormData();
  fd.append("file", file);
  const drop = $("#drop");
  drop.querySelector("h1").textContent = `Reading ${file.name}…`;
  try {
    const r = await fetch("/api/documents", { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    openDoc(await r.json());
  } catch (e) {
    toast(e.message, true);
  } finally {
    drop.querySelector("h1").textContent = "Drop a PDF or image";
  }
}
function openDoc(doc) {
  Object.assign(state, { doc, page: 1, results: {} });
  $("#empty").hidden = true;
  $("#workspace").hidden = false;
  $("#newDoc").hidden = false;
  $("#docName").textContent = doc.name;
  $("#pageCount").textContent = doc.pages;
  $("#exportBtn").href = `/api/documents/${doc.id}/export.md`;
  $("#parseAll").hidden = doc.pages < 2;
  $("#thumbs").innerHTML = Array.from({ length: doc.pages }, (_, i) => `
    <button class="thumb" data-page="${i + 1}" aria-label="Page ${i + 1}">
      <img src="${pageUrl(i + 1)}" loading="lazy" alt="">
      <span class="thumb-label">${i + 1}<span class="badge-done"></span></span>
    </button>`).join("");
  applyPanelSizes();
  showPage(1);
}
const pageUrl = (n) => `/api/documents/${state.doc.id}/pages/${n}.png`;

/* ---------- page view ---------- */
function showPage(n) {
  if (!state.doc) return;
  state.page = Math.min(Math.max(1, n), state.doc.pages);
  $("#pageNo").textContent = state.page;
  $("#pageImg").src = pageUrl(state.page);
  document.querySelectorAll(".thumb").forEach((t) => t.setAttribute("aria-current", String(+t.dataset.page === state.page)));
  document.querySelector(`.thumb[data-page="${state.page}"]`)?.scrollIntoView({ block: "nearest" });
  renderResult();
  syncButtons();
}
function renderResult() {
  const res = state.results[state.page];
  const [w, h] = state.doc.sizes[state.page - 1];
  const overlay = $("#overlay");
  $("#exportBtn").hidden = Object.keys(state.results).length === 0;
  if (!res) {
    overlay.innerHTML = "";
    $("#preview").innerHTML = $("#mdOut").textContent = $("#jsonOut").textContent = "";
    $("#stats").innerHTML = "";
    setTab(state.tab);
    return;
  }
  overlay.innerHTML = res.blocks.map((b, i) => {
    const [x0, y0, x1, y1] = b.bbox_pixels;
    const st = `left:${(x0 / w) * 100}%;top:${(y0 / h) * 100}%;width:${((x1 - x0) / w) * 100}%;height:${((y1 - y0) / h) * 100}%;--c:${color(b.class)}`;
    const ct = chartType(b);
    return `<div class="box" data-i="${i}" style="${st}"><span class="box-tag">${esc(b.class)}${ct ? ` · ${esc(ct.text)}` : ""}</span></div>`;
  }).join("");
  $("#preview").innerHTML = res.blocks.map((b, i) => {
    const ct = chartType(b);
    return `
    <div class="blk" data-i="${i}" style="--c:${color(b.class)}">
      <div class="blk-tags">
        <span class="blk-tag" title="${esc(b.class)}">${esc(b.class)}</span>
        ${ct ? `<span class="blk-type${ct.low ? " low" : ""}" title="Chart type (classifier${ct.low ? ", low confidence" : ""})">${esc(ct.text)}</span>` : ""}
      </div>
      <div class="blk-body">${renderBlock(b)}</div>
    </div>`;
  }).join("") || `<p class="muted" style="padding:8px">No blocks detected.</p>`;
  $("#mdOut").textContent = res.markdown;
  $("#jsonOut").textContent = JSON.stringify(res.blocks, null, 2);
  const t = res.timings || {};
  $("#stats").innerHTML = [
    `<span class="chip"><b>${fmt(res.seconds)}</b> total</span>`,
    `<span class="chip"><b>${res.blocks.length}</b> blocks</span>`,
    res.counts ? `<span class="chip"><b>${res.counts.lines}</b> text lines</span>` : "",
    res.counts && res.counts.text ? `<span class="chip"><b>${res.counts.text}</b> regions from PDF text</span>` : "",
    ...Object.entries(t).map(([k, v]) => `<span class="chip">${{ det: "detect", rec: "recognise" }[k] || k} ${fmt(v)}</span>`),
    ...(res.warnings || []).map((w) => `<span class="chip warn" title="${esc(JSON.stringify(w))}">warning</span>`),
  ].join("");
  setTab(state.tab);
}
function hot(i, on) {
  document.querySelectorAll(`[data-i="${i}"]`).forEach((el) => el.classList.toggle("hot", on));
}
function setTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  const res = state.results[state.page];
  document.querySelectorAll(".pane").forEach((p) => (p.hidden = p.dataset.pane !== tab || !res));
  $("#placeholder").hidden = !!res;
  $("#copyBtn").disabled = !res;
}
function syncButtons() {
  const can = state.engine === "ready" && !state.busy && state.doc;
  $("#parseBtn").disabled = !can;
  $("#parseAll").disabled = !can;
  $("#parseBtn").textContent = state.results[state.page] ? "Re-parse" : "Parse page";
  $("#prev").disabled = !state.doc || state.page <= 1;
  $("#next").disabled = !state.doc || state.page >= state.doc.pages;
  document.querySelectorAll(".segmented button").forEach((b) => (b.disabled = state.busy));
}

/* ---------- parsing ---------- */
function setProgress(text, meta = "", frac = null) {
  $("#progress").hidden = false;
  $("#progressText").textContent = text;
  $("#progressMeta").textContent = meta;
  const bar = $("#progress .bar");
  bar.classList.toggle("indeterminate", frac === null);
  $("#barFill").style.width = frac === null ? "" : `${Math.round(frac * 100)}%`;
}
function parsePage(n, prefix = "") {
  return new Promise((resolve, reject) => {
    const thumb = document.querySelector(`.thumb[data-page="${n}"]`);
    thumb?.setAttribute("data-busy", "true");
    const start = performance.now();
    let stage = "layout";
    const tick = setInterval(() => setProgress(`${prefix}${stage[0].toUpperCase()}${stage.slice(1)}`,
      fmt((performance.now() - start) / 1000)), 250);
    const es = new EventSource(`/api/documents/${state.doc.id}/pages/${n}/parse?mode=${state.mode}`);
    const finish = () => { clearInterval(tick); es.close(); thumb?.removeAttribute("data-busy"); };
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data);
      if (ev.type === "stage") {
        stage = ev.stage;
      } else if (ev.type === "done") {
        finish();
        state.results[n] = ev.result;
        thumb?.setAttribute("data-done", "true");
        if (n === state.page) renderResult();
        resolve(ev.result);
      } else if (ev.type === "error") {
        finish();
        reject(new Error(ev.message));
      }
    };
    es.onerror = () => { finish(); reject(new Error("Connection to the server was lost")); };
  });
}
async function run(pages) {
  if (state.busy) return;
  state.busy = true;
  syncButtons();
  let failed = 0;
  for (const [idx, n] of pages.entries()) {
    if (pages.length > 1) showPage(n);
    try {
      await parsePage(n, pages.length > 1 ? `Page ${n} (${idx + 1}/${pages.length}) · ` : "");
    } catch (e) {
      failed++;
      toast(`Page ${n}: ${e.message}`, true);
    }
  }
  state.busy = false;
  $("#progress").hidden = true;
  syncButtons();
  renderResult();
  if (pages.length > 1 && !failed) toast(`Parsed ${pages.length} pages`);
}

/* ---------- batch (servers that report `batch` in /api/health) ---------- */
const batch = { items: [], job: null, mode: null, uploading: false };
const SUPPORTED = /\.(pdf|png|jpe?g|tiff?|webp|bmp)$/i;
const running = () => batch.uploading || (batch.job && ["queued", "running"].includes(batch.job.status));

function openBatch(items) {
  items = items.filter((it) => SUPPORTED.test(it.file.name));
  if (!items.length) return toast("No PDFs or images in the selection", true);
  Object.assign(batch, { items, job: null });
  $("#empty").hidden = true;
  $("#batch").hidden = false;
  $("#newDoc").hidden = false;
  $("#docName").textContent = `Batch · ${items.length} file${items.length > 1 ? "s" : ""}`;
  renderBatch();
}
// files picked from a folder carry "folder/sub/a.pdf": drop the top folder so output mirrors its contents
const fromInput = (files) => [...files].map((f) => ({ file: f, rel: f.webkitRelativePath ? f.webkitRelativePath.split("/").slice(1).join("/") : f.name }));

async function droppedItems(dt) {
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.some((e) => e.isDirectory)) return fromInput(dt.files);
  const out = [];
  const walk = async (e, prefix) => {
    if (e.isFile) {
      const f = await new Promise((res, rej) => e.file(res, rej));
      out.push({ file: f, rel: prefix + f.name });
      return;
    }
    const reader = e.createReader();
    for (let chunk; (chunk = await new Promise((res, rej) => reader.readEntries(res, rej))).length;) {
      for (const c of chunk) await walk(c, prefix === null ? "" : prefix + e.name + "/");
    }
  };
  for (const e of entries) await walk(e, e.isDirectory ? null : "");
  return out;
}

function renderBatch() {
  const job = batch.job;
  const rows = job ? job.files : batch.items.map((it) => ({ name: it.rel, status: "ready", pages: 0, done: 0 }));
  const label = { ready: "Ready", queued: "Queued", parsing: "Parsing", done: "Done", failed: "Failed", cancelled: "Cancelled" };
  $("#batchList").innerHTML = rows.map((r) => {
    const meta = r.status === "parsing" ? `page ${Math.min(r.done + 1, r.pages)}/${r.pages}`
      : r.status === "done" ? `${r.pages} page${r.pages > 1 ? "s" : ""} · ${fmt(r.seconds)}` : "";
    return `<li><span class="name" title="${esc(r.name)}">${esc(r.name)}</span><span class="meta">${meta}</span>
      <span class="status" data-s="${r.status}">${label[r.status] || r.status}</span>
      ${r.error ? `<span class="err">${esc(r.error)}</span>` : ""}</li>`;
  }).join("");
  const finished = rows.filter((r) => ["done", "failed", "cancelled"].includes(r.status)).length;
  const frac = rows.reduce((s, r) => s + (["done", "failed", "cancelled"].includes(r.status) ? 1 : r.pages ? r.done / r.pages : 0), 0) / rows.length;
  $("#batchBar").style.width = `${Math.round(frac * 100)}%`;
  const failed = rows.filter((r) => r.status === "failed").length;
  $("#batchSummary").textContent = !job ? `${rows.length} file${rows.length > 1 ? "s" : ""}`
    : `${finished}/${rows.length} files${failed ? ` · ${failed} failed` : ""}`;
  const busy = running();
  $("#batchStart").hidden = !!job;
  $("#batchStart").disabled = busy || state.engine !== "ready";
  $("#batchStart").textContent = batch.uploading ? "Uploading…" : state.engine !== "ready" ? "Loading models…" : `Convert ${rows.length} file${rows.length > 1 ? "s" : ""}`;
  $("#batchCancel").hidden = !job || !busy;
  $("#batchZip").hidden = !job || busy || !rows.some((r) => r.status === "done");
  if (job) $("#batchZip").href = `/api/batch/${job.id}/download.zip`;
  $("#batchOut").disabled = !!job || busy;
  document.querySelectorAll("#batchMode button").forEach((b) => (b.disabled = !!job || busy));
  $("#batchWhere").textContent = job ? (busy ? "Saving to " : "Saved to ") + job.out : "";
  $("#batchWhere").title = job ? job.out : "";
}

async function startBatch() {
  if (running()) return;
  const fd = new FormData();
  batch.items.forEach((it) => fd.append("files", it.file, it.rel));
  fd.append("mode", batch.mode);
  fd.append("out_dir", $("#batchOut").value);
  batch.uploading = true;
  renderBatch();
  try {
    const r = await fetch("/api/batch", { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    batch.job = await r.json();
  } catch (e) {
    toast(e.message, true);
  } finally {
    batch.uploading = false;
    renderBatch();
  }
  if (batch.job) pollBatch();
}

async function pollBatch() {
  try {
    batch.job = await (await fetch(`/api/batch/${batch.job.id}`)).json();
  } catch { /* transient; retry */ }
  renderBatch();
  if (running()) return setTimeout(pollBatch, 700);
  const failed = batch.job.files.filter((f) => f.status === "failed").length;
  toast(batch.job.status === "cancelled" ? "Batch cancelled" : failed ? `Finished with ${failed} failed file(s)` : "All files converted", failed > 0);
}

$("#batchFiles").addEventListener("change", (e) => { openBatch(fromInput(e.target.files)); e.target.value = ""; });
$("#batchFolder").addEventListener("change", (e) => { openBatch(fromInput(e.target.files)); e.target.value = ""; });
$("#batchStart").addEventListener("click", startBatch);
$("#batchCancel").addEventListener("click", () => batch.job && fetch(`/api/batch/${batch.job.id}/cancel`, { method: "POST" }));
$("#batchMode").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || b.disabled) return;
  batch.mode = b.dataset.mode;
  document.querySelectorAll("#batchMode button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
});

/* ---------- events ---------- */
const input = $("#fileInput");
input.addEventListener("change", () => input.files[0] && upload(input.files[0]));
const drop = $("#drop");
["dragenter", "dragover"].forEach((e) => document.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => document.addEventListener(e, (ev) => { ev.preventDefault(); if (e === "drop" || !ev.relatedTarget) drop.classList.remove("over"); }));
document.addEventListener("drop", async (ev) => {
  if (state.busy || running() || $("#empty").hidden) return;
  const dt = ev.dataTransfer;
  if (!dt?.files?.length) return;
  const isDir = [...dt.items].some((i) => i.webkitGetAsEntry?.()?.isDirectory);
  if (state.batch && (dt.files.length > 1 || isDir)) openBatch(await droppedItems(dt));
  else upload(dt.files[0]);
});
$("#newDoc").addEventListener("click", () => {
  if (state.busy || running()) return toast("Wait for the current parse to finish");
  state.doc = null;
  input.value = "";
  $("#workspace").hidden = true;
  $("#batch").hidden = true;
  $("#empty").hidden = false;
  $("#newDoc").hidden = $("#exportBtn").hidden = true;
  $("#docName").textContent = "";
});
$("#thumbs").addEventListener("click", (e) => {
  const t = e.target.closest(".thumb");
  if (t) showPage(+t.dataset.page);
});
$("#prev").addEventListener("click", () => showPage(state.page - 1));
$("#next").addEventListener("click", () => showPage(state.page + 1));
$("#parseBtn").addEventListener("click", () => run([state.page]));
$("#parseAll").addEventListener("click", () => {
  const todo = Array.from({ length: state.doc.pages }, (_, i) => i + 1).filter((n) => !state.results[n]);
  run(todo.length ? todo : Array.from({ length: state.doc.pages }, (_, i) => i + 1));
});
$("#mode").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || state.busy) return;
  state.mode = b.dataset.mode;
  document.querySelectorAll("#mode button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
});
$("#showBoxes").addEventListener("change", (e) => $("#overlay").classList.toggle("off", !e.target.checked));
document.querySelector(".tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) setTab(b.dataset.tab);
});
$("#copyBtn").addEventListener("click", async () => {
  const res = state.results[state.page];
  if (!res) return;
  await navigator.clipboard.writeText(state.tab === "json" ? JSON.stringify(res.blocks, null, 2) : res.markdown);
  toast(state.tab === "json" ? "JSON copied" : "Markdown copied");
});
for (const sel of ["#overlay", "#preview"]) {
  const el = $(sel);
  el.addEventListener("mouseover", (e) => { const t = e.target.closest("[data-i]"); if (t) hot(t.dataset.i, true); });
  el.addEventListener("mouseout", (e) => { const t = e.target.closest("[data-i]"); if (t) hot(t.dataset.i, false); });
}
$("#overlay").addEventListener("click", (e) => {
  const t = e.target.closest(".box");
  if (!t) return;
  setTab("preview");
  document.querySelector(`.blk[data-i="${t.dataset.i}"]`)?.scrollIntoView({ block: "center", behavior: "smooth" });
});
document.addEventListener("keydown", (e) => {
  if (!state.doc || e.target.matches("input, .resizer")) return;
  if (e.key === "ArrowLeft") showPage(state.page - 1);
  else if (e.key === "ArrowRight") showPage(state.page + 1);
  else if (e.key === "Enter" && !$("#parseBtn").disabled) run([state.page]);
});

/* ---------- resizable panels ---------- */
const LAYOUT_KEY = "doc-parse-lite.panel-sizes";
const PANEL_LIMITS = {
  thumbsMin: 72,
  thumbsCollapseAt: 44,
  thumbsMax: 360,
  viewerMin: 240,
  resultsMin: 260,
  defaultThumbs: 132,
  defaultResultsFrac: 0.42,
};
const panelSizes = (() => {
  try {
    const saved = JSON.parse(localStorage.getItem(LAYOUT_KEY) || "{}");
    return {
      thumbs: Number.isFinite(saved.thumbs) ? saved.thumbs : null,
      results: Number.isFinite(saved.results) ? saved.results : null,
      thumbsCollapsed: Boolean(saved.thumbsCollapsed),
    };
  } catch {
    return { thumbs: null, results: null, thumbsCollapsed: false };
  }
})();
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
function savePanelSizes() {
  try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(panelSizes)); } catch { /* ignore */ }
}
function setThumbsCollapsed(collapsed) {
  panelSizes.thumbsCollapsed = Boolean(collapsed);
  applyPanelSizes();
  savePanelSizes();
}
function applyPanelSizes() {
  const ws = $("#workspace");
  if (!ws || ws.hidden) return null;
  const collapsed = Boolean(panelSizes.thumbsCollapsed);
  ws.dataset.thumbsCollapsed = String(collapsed);
  const toggleBtn = $("#toggleThumbs");
  if (toggleBtn) {
    toggleBtn.setAttribute("aria-expanded", String(!collapsed));
    toggleBtn.title = collapsed ? "Show page preview" : "Hide page preview";
  }
  const total = ws.clientWidth;
  if (total <= 0) return null;
  const sep = collapsed ? 1 : 2; // 1px separators
  const maxThumbs = Math.max(PANEL_LIMITS.thumbsMin, Math.min(PANEL_LIMITS.thumbsMax, total - 2 - PANEL_LIMITS.viewerMin - PANEL_LIMITS.resultsMin));
  const thumbsW = collapsed ? 0 : Math.round(clamp(panelSizes.thumbs ?? PANEL_LIMITS.defaultThumbs, PANEL_LIMITS.thumbsMin, maxThumbs));
  const maxResults = Math.max(PANEL_LIMITS.resultsMin, total - sep - thumbsW - PANEL_LIMITS.viewerMin);
  const rawResults = panelSizes.results ?? (total * PANEL_LIMITS.defaultResultsFrac);
  const resultsW = Math.round(clamp(rawResults, PANEL_LIMITS.resultsMin, maxResults));
  if (!collapsed) ws.style.setProperty("--thumbs-w", `${thumbsW}px`);
  ws.style.setProperty("--results-w", `${resultsW}px`);
  const rThumbs = $("#resizerThumbs");
  const rResults = $("#resizerResults");
  if (rThumbs) {
    rThumbs.setAttribute("aria-valuemin", String(PANEL_LIMITS.thumbsMin));
    rThumbs.setAttribute("aria-valuemax", String(Math.round(maxThumbs)));
    rThumbs.setAttribute("aria-valuenow", String(thumbsW));
  }
  if (rResults) {
    rResults.setAttribute("aria-valuemin", String(PANEL_LIMITS.resultsMin));
    rResults.setAttribute("aria-valuemax", String(Math.round(maxResults)));
    rResults.setAttribute("aria-valuenow", String(resultsW));
  }
  return { thumbsW, resultsW };
}
function bindResizer(id, side) {
  const handle = $(id);
  if (!handle) return;
  handle.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || $("#workspace").hidden) return;
    e.preventDefault();
    const startX = e.clientX;
    const startThumbs = $("#thumbs").getBoundingClientRect().width;
    const startResults = $(".results").getBoundingClientRect().width;
    handle.classList.add("dragging");
    document.body.classList.add("resizing");
    handle.setPointerCapture(e.pointerId);
    const onMove = (ev) => {
      const dx = ev.clientX - startX;
      if (side === "thumbs") {
        const nextW = startThumbs + dx;
        if (nextW < PANEL_LIMITS.thumbsCollapseAt) {
          panelSizes.thumbs = startThumbs; // remember prior width for restoring
          panelSizes.thumbsCollapsed = true;
          applyPanelSizes();
          return;
        }
        panelSizes.thumbsCollapsed = false;
        panelSizes.thumbs = nextW;
      } else {
        panelSizes.results = startResults - dx;
      }
      const applied = applyPanelSizes();
      if (applied) {
        panelSizes[side] = side === "thumbs" ? applied.thumbsW : applied.resultsW;
      }
    };
    const onUp = () => {
      handle.classList.remove("dragging");
      document.body.classList.remove("resizing");
      handle.removeEventListener("pointermove", onMove);
      handle.removeEventListener("pointerup", onUp);
      handle.removeEventListener("pointercancel", onUp);
      savePanelSizes();
    };
    handle.addEventListener("pointermove", onMove);
    handle.addEventListener("pointerup", onUp);
    handle.addEventListener("pointercancel", onUp);
  });
  handle.addEventListener("dblclick", () => {
    if (side === "thumbs") panelSizes.thumbsCollapsed = false;
    panelSizes[side] = null;
    applyPanelSizes();
    savePanelSizes();
  });
  handle.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 48 : 16;
    if (e.key === "Home") {
      e.preventDefault();
      if (side === "thumbs") panelSizes.thumbsCollapsed = false;
      panelSizes[side] = null;
      applyPanelSizes();
      savePanelSizes();
      return;
    }
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const dir = e.key === "ArrowRight" ? 1 : -1;
    if (side === "thumbs") {
      panelSizes.thumbs = (panelSizes.thumbs ?? $("#thumbs").getBoundingClientRect().width) + dir * step;
    } else {
      panelSizes.results = (panelSizes.results ?? $(".results").getBoundingClientRect().width) - dir * step;
    }
    const applied = applyPanelSizes();
    if (applied) {
      panelSizes[side] = side === "thumbs" ? applied.thumbsW : applied.resultsW;
    }
    savePanelSizes();
  });
}
$("#toggleThumbs")?.addEventListener("click", () => setThumbsCollapsed(!panelSizes.thumbsCollapsed));
bindResizer("#resizerThumbs", "thumbs");
bindResizer("#resizerResults", "results");
window.addEventListener("resize", () => applyPanelSizes());

renderModes();
pollHealth();
