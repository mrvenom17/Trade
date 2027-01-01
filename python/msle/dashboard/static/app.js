"use strict";
// MSLE Mission Control front end: plain JS, Lightweight Charts v5 (addSeries / createSeriesMarkers), Plotly.
const LWC = window.LightweightCharts;
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const isNum = (x) => x !== null && x !== undefined && x !== "" && !Number.isNaN(Number(x));
const fmt = (x, d = 2) => isNum(x) ? Number(x).toFixed(d) : "—";
const pct = (x, d = 2) => isNum(x) ? `${Number(x).toFixed(d)}%` : "—";
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const tz = (zone) => new Intl.DateTimeFormat("en-GB", { timeZone: zone, hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
const ET_CLOCK = tz("America/New_York"), IST_CLOCK = tz("Asia/Kolkata");
const etParts = new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false });
const etFmt = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false });
const et = (t) => etFmt.format(new Date(t * 1000)).replace(",", "");
const C = { good: "#10b981", bad: "#ef4444", warn: "#f59e0b", text: "#e2e8f0", muted: "#8b97ab", line: "rgba(148,163,184,0.12)" };
const SERIES = ["#6d8cff", "#10b981", "#f59e0b", "#ef4444", "#a78bfa", "#22d3ee"];
const PCFG = { displayModeBar: false, responsive: true };
function layout(extra = {}) {
  const ax = { gridcolor: C.line, zerolinecolor: "rgba(148,163,184,0.25)", automargin: true, tickfont: { family: "JetBrains Mono", size: 10 } };
  return { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { family: "Inter", color: C.text, size: 11 },
    margin: { l: 56, r: 18, t: 34, b: 48 }, legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { size: 11 } },
    hoverlabel: { bgcolor: "#101622", bordercolor: "#334155", font: { family: "JetBrains Mono", size: 11 } },
    transition: REDUCED ? undefined : { duration: 350, easing: "cubic-in-out" },
    ...extra, xaxis: { ...ax, ...(extra.xaxis || {}) }, yaxis: { ...ax, ...(extra.yaxis || {}) } };
}
function h(tag, attrs = {}, ...kids) {           // DOM builder: text is always textContent, never HTML
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v; else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== false && v !== null && v !== undefined) el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) el.append(c.nodeType ? c : document.createTextNode(String(c)));
  return el;
}
function toast(msg, kind = "") {
  const el = h("div", { class: kind }, msg);
  $("#toast").append(el);
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 260); }, kind === "err" ? 9000 : 4500);
}
async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts, body: opts.body ? JSON.stringify(opts.body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail || j));
  return j;
}
// cols: [header, cell(row), "num" | "txt"?]
function table(cols, rows) {
  return h("table", {}, h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c[2] || "" }, c[0])))),
    h("tbody", {}, rows.map((r) => h("tr", {}, cols.map((c) => h("td", { class: c[2] || "" }, c[1](r) ?? "—"))))));
}

// ---- strategy names ------------------------------------------------------------------------------------
const RULES = [
  { id: "xau_ny_mom", short: "#1 XAU Mom", symbol: "XAUUSD" }, { id: "nas100_open_mom", short: "#2 NAS100", symbol: "USATECHIDXUSD" },
  { id: "usdjpy_brk_long", short: "#3 JPY Brk", symbol: "USDJPY" }, { id: "eurusd_fade_short", short: "#4 EUR Fade", symbol: "EURUSD" },
  { id: "wti_sma_short", short: "#5 WTI SMA", symbol: "LIGHTCMDUSD" }, { id: "xau_ny_typ_mom", short: "#6 XAU Typ", symbol: "XAUUSD" },
  { id: "usdjpy_lon_trend_mom", short: "#7 JPY Trend", symbol: "USDJPY" },
  { id: "nas100_follow_usdjpy", short: "#8 NAS←JPY", symbol: "USATECHIDXUSD + USDJPY" }];
const isBench = (s) => s.key.includes("bench");
const DEFAULT_ON = ["xau_ny_mom", "eurusd_fade_short"];                  // the #1 + #4 book; newer READY rules start off
const defaultOn = (s) => DEFAULT_ON.some((id) => s.key.endsWith(id));
function shortLabel(s) {
  const r = RULES.find((x) => s.key.includes(x.id));
  if (r) return isBench(s) ? `${r.short.split(" ").slice(0, 2).join(" ")} Bench` : r.short;
  const pre = { nas100_noise_area: "NA", nas100_ib_ivb: "IB", usdjpy_gotobi: "Goto", pairs_trading: "Pair", topdown_structure_gp: "TD" }[(s.source || "").replace("_screen", "")] || s.symbol.slice(0, 3);
  return `${pre} ${s.label.replace(/\(.*?\)/g, "").replace(/^noise area /i, "").trim()}`;     // full, so variants stay distinct
}
const SYM = { USATECHIDXUSD: "NAS100" };
const LEG = { XAUUSD: "XAU", EURUSD: "EUR", USDJPY: "JPY", GBPUSD: "GBP", XAGUSD: "XAG", USATECHIDXUSD: "NAS100", USA500IDXUSD: "SPX500" };
// research verdicts (README, 2026-12-27), by key suffix
const VERDICT = [["nas100_noise_area__band_vwap_l_s", "LEAD", "lead"], ["ivb_a_long_buy_stop_stop_opp_1r", "RUNNER-UP", "runner"],
  ["ivb_a_long_buy_stop_stop_opp_2r", "RUNNER-UP", "runner"], ["ib25_limit", "RETIRED", "retired"]];
const verdict = (s) => VERDICT.find(([k]) => s.key.includes(k));
const GROUPS = [["five_market_atr", "Five-market ATR rules", null], ["nas100_noise_area", "NAS100 Noise-Area", true],
  ["nas100_ib_ivb", "NAS100 IB / IVB variants", false], ["pairs_trading", "Pairs trading", false],
  ["topdown_structure_gp", "Top-down structure GP", false]];
// one-click books (equal 0.25% risk): A baseline, B lead, backup with hard stops
const BOOKS = { A: ["xau_ny_mom", "eurusd_fade_short"], B: ["xau_ny_mom", "eurusd_fade_short", "nas100_noise_area__band_vwap_l_s"],
  K: ["xau_ny_mom", "eurusd_fade_short", "nas100_open_mom"] };

// ---- animated numbers -------------------------------------------------------------------------------------
function roll(el, to, render) {
  const from = Number(el.dataset.v ?? to);
  el.dataset.v = to;
  if (REDUCED || !isNum(to) || !isNum(from) || from === to) { el.textContent = render(to); return; }
  const t0 = performance.now(), dur = 420;
  const step = (now) => {
    const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 3);
    el.textContent = render(from + (to - from) * e);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
// specs: [{label, value, render, health, gate}]
function kpis(container, specs) {
  const box = $(container);
  if (box.children.length !== specs.length) box.replaceChildren(...specs.map(() => h("div", { class: "stat" }, h("b", {}, "—"), h("span", {}, ""))));
  specs.forEach((s, i) => {
    const card = box.children[i];
    card.className = `stat ${s.health || "neutral"}${s.gate ? " gate" : ""}`;
    card.querySelector("span").textContent = s.label;
    const b = card.querySelector("b");
    if (typeof s.value === "string" || !isNum(s.value)) { b.textContent = typeof s.value === "string" ? s.value : "—"; delete b.dataset.v; }
    else roll(b, Number(s.value), s.render);
  });
}
const health = (v, good, warn, higherIsBetter = true) => !isNum(v) ? "neutral"
  : higherIsBetter ? (v >= good ? "good" : v >= warn ? "warn" : "bad") : (v <= good ? "good" : v <= warn ? "warn" : "bad");

// ---- header: tabs, clocks, session ------------------------------------------------------------------------
function moveInk() {
  const b = $("nav button.active"), ink = $("#nav-ink");
  ink.style.width = `${b.offsetWidth - 20}px`;
  ink.style.transform = `translateX(${b.offsetLeft + 10}px)`;
}
$$("nav button").forEach((b) => b.addEventListener("click", () => {
  $$("nav button").forEach((x) => x.classList.toggle("active", x === b));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${b.dataset.tab}`));
  moveInk();
  requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
  if (b.dataset.tab === "data") loadIngest();
  if (b.dataset.tab === "live") loadConfig();
  if (b.dataset.tab === "cc") { loadCC(); loadCopilot(); }
  if (b.dataset.tab === "mc" && S.result) renderMC();
}));
window.addEventListener("resize", moveInk);
document.fonts?.ready.then(moveInk);
function session(now = new Date()) {
  const p = Object.fromEntries(etParts.formatToParts(now).map((x) => [x.type, x.value]));
  const m = (Number(p.hour) % 24) * 60 + Number(p.minute), d = p.weekday;
  if (d === "Sat" || (d === "Fri" && m >= 17 * 60) || (d === "Sun" && m < 17 * 60)) return ["CLOSED", "WEEKEND / CLOSED"];
  if (m >= 17 * 60 || m < 3 * 60) return ["ASIA", "ASIA"];
  if (m < 9 * 60 + 30) return ["LONDON", "LONDON"];
  return ["NY", "NY OPEN"];
}
function countdown(s) {
  if (s <= 0) return "now";
  const d = Math.floor(s / 86400), hh = Math.floor((s % 86400) / 3600), mm = Math.floor((s % 3600) / 60), ss = Math.floor(s % 60);
  const p2 = (x) => String(x).padStart(2, "0");
  return d ? `${d}d ${hh}h ${p2(mm)}m` : `${p2(hh)}:${p2(mm)}:${p2(ss)}`;
}
function tick() {
  const now = new Date();
  $("#clock-et").textContent = ET_CLOCK.format(now);
  $("#clock-ist").textContent = IST_CLOCK.format(now);
  const [cls, label] = session(now);
  $("#session-pill").className = `pill session ${cls}`;
  $("#session-pill").textContent = label;
  $$("[data-until]").forEach((el) => { const s = (Number(el.dataset.until) - now.getTime()) / 1000; el.textContent = countdown(s); el.classList.toggle("soon", s < 3600); });
}
setInterval(tick, 1000);
tick();

// ---- 1 lab -------------------------------------------------------------------------------------------------
const S = { strategies: [], trades: {}, result: null, tf: 5, sel: null, filter: "all", key: null };
function stratRow(s, checked) {
  const bench = isBench(s), rule = RULES.some((r) => s.key.includes(r.id)), v = verdict(s);
  const tag = bench ? ["BENCH", "bench"] : v ? v.slice(1) : rule ? ["READY", "ready"] : null;
  return h("label", { class: "strat", title: `${s.key}\n${s.label}` },
    h("input", { type: "checkbox", class: "switch", value: s.key, checked }),
    h("div", {}, h("div", { class: "name" }, h("span", {}, shortLabel(s)), tag ? h("span", { class: `tag ${tag[1]}` }, tag[0]) : ""),
      h("small", {}, `${SYM[s.symbol] || s.symbol} · ${s.trades} trades · ${fmt(s.net_R, 3)}R`)));
}
const srcOf = (s) => (s.source || "").replace("_screen", "");
const ruleNo = (s) => { const i = RULES.findIndex((r) => s.key.includes(r.id)); return i < 0 ? 99 : i; };
async function loadStrategies() {
  S.strategies = await api("/api/strategies");
  const main = S.strategies.filter((s) => !isBench(s)), bench = S.strategies.filter(isBench);
  const known = GROUPS.map((g) => g[0]), others = [...new Set(main.map(srcOf).filter((x) => !known.includes(x)))];
  const groups = [...GROUPS, ...others.map((x) => [x, x.replace(/_/g, " "), false])].map(([src, title, open]) =>
    [title, open, main.filter((s) => srcOf(s) === src).sort((a, b) => ruleNo(a) - ruleNo(b) || a.key.localeCompare(b.key))])
    .filter(([, , ss]) => ss.length);
  $("#strategy-list").replaceChildren(...(main.length ? groups.map(([title, open, ss]) => open === null
    ? h("div", {}, h("h3", {}, title), ...ss.map((s) => stratRow(s, defaultOn(s))))
    : h("details", { class: "drawer", open: open || ss.some(defaultOn) || null },
      h("summary", {}, title, h("small", {}, `${ss.length}`)), ...ss.map((s) => stratRow(s, defaultOn(s)))))
    : [h("p", { class: "muted" }, "No trade artifacts yet: run a screen (e.g. research/five_market_atr_screen.py).")]));
  $("#bench-list").replaceChildren(...bench.map((s) => stratRow(s, false)));
  $("#bench-drawer").hidden = !bench.length;
  $("#bench-count").textContent = bench.length ? `${bench.length} · off by default` : "";
  const waiting = RULES.filter((r) => !S.strategies.some((s) => s.key.includes(r.id)))
    .concat((BT.reg?.pairs || []).filter((p) => p.status !== "READY").map((p) => ({ short: `Pair ${p.pair.split("/").map((x) => LEG[x] || x).join("/")}`, symbol: p.pair, why: p.why })));
  $("#waiting-list").replaceChildren(...(waiting.length ? [h("h3", {}, "Waiting for data"), ...waiting.map((r) => h("div", { class: "strat waiting", title: r.why || "" },
    h("input", { type: "checkbox", class: "switch", disabled: true }),
    h("div", {}, h("div", { class: "name" }, r.short, h("span", { class: "tag waiting" }, "WAITING DATA")), h("small", {}, `${r.symbol.replace("USATECHIDXUSD", "NAS100")} · needs BID+ASK 2020–24`))))] : []));
  renderWeights(true);
  fillInspectorSelect();
}
const chosen = () => $$("#tab-lab .strat input.switch:checked").map((x) => x.value);
function setRiskFill() { const r = $("#risk"); r.style.setProperty("--p", `${((r.value - r.min) / (r.max - r.min)) * 100}%`); }
$("#risk").addEventListener("input", (e) => { $("#risk-val").textContent = `${Number(e.target.value).toFixed(2)}%`; setRiskFill(); renderWeights(true); syncRisk(Number(e.target.value)); });
setRiskFill();
$("#tab-lab").addEventListener("change", (e) => {
  if (e.target.classList.contains("switch")) { $$("#book-seg button").forEach((b) => b.classList.remove("active")); renderWeights(); fillInspectorSelect(); }
});
$$("#book-seg button").forEach((b) => b.addEventListener("click", () => {
  const want = BOOKS[b.dataset.book], have = $$("#tab-lab .strat input.switch:not(:disabled)");
  const missing = want.filter((id) => !have.some((x) => x.value.endsWith(id)));
  if (missing.length) return toast(`Book needs ${missing.join(", ")}: no trade file yet.`, "err");
  have.forEach((x) => { x.checked = want.some((id) => x.value.endsWith(id)); });
  $("#risk").value = "0.25"; $("#risk-val").textContent = "0.25%"; setRiskFill();
  $$("#book-seg button").forEach((x) => x.classList.toggle("active", x === b));
  renderWeights(true); fillInspectorSelect(); $("#run").click();
}));
let COST = "1";
$$("#cost-seg button").forEach((b) => b.addEventListener("click", () => {
  $$("#cost-seg button").forEach((x) => x.classList.toggle("active", x === b));
  COST = b.dataset.cost;
  $("#cost-custom-row").hidden = COST !== "custom";
}));
const costMult = () => COST === "custom" ? Number($("#cost-custom").value) : Number(COST);
async function getTrades(key) {
  if (!S.trades[key]) S.trades[key] = await api(`/api/trades/${encodeURIComponent(key)}`);
  return S.trades[key];
}
function busy(on, btn, bar) {
  btn.disabled = on; btn.classList.toggle("busy", on); $(bar).classList.toggle("on", on);
  $("#stats").classList.toggle("skeleton", on); $("#mc-stats").classList.toggle("skeleton", on);
}
async function runPortfolio(risk, statusEl, btn, bar) {
  if (!Object.keys(risk).length) return toast("Pick at least one strategy.", "err");
  busy(true, btn, bar);
  const t0 = performance.now(), secs = () => ((performance.now() - t0) / 1000).toFixed(1);
  statusEl.textContent = "queued…";
  try {
    const { job } = await api("/api/portfolio", { method: "POST", body: { risk, cost_mult: costMult(),
      start: $("#win-start").value || null, end: $("#win-end").value || null, mc_iters: 10000, ruin_pct: gate().ruin } });
    for (;;) {
      await new Promise((r) => setTimeout(r, 300));
      const j = await api(`/api/jobs/${job}`);
      statusEl.textContent = `job ${job} · ${j.status} · ${secs()} s`;
      if (j.status === "error") throw new Error(j.error);
      if (j.status === "done") { if (j.result.error) throw new Error(j.result.error); S.result = j.result; break; }
    }
    busy(false, btn, bar);
    await renderResult();
    const mc = S.result.mc || {};
    statusEl.textContent = `done in ${secs()} s · ${S.result.trades} trades · cost ${S.result.cost_mult}×`;
    toast(`Portfolio ready · ${S.result.trades} trades · Sharpe ${fmt(S.result.sharpe)} · MDD95 ${pct(mc.mdd95)} · ${gatePass() ? "PASS" : "FAIL"}`, "ok");
  } catch (e) { statusEl.textContent = ""; toast(e.message, "err"); }
  finally { busy(false, btn, bar); }
}
$("#run").addEventListener("click", () => {
  const r = Number($("#risk").value);
  runPortfolio(Object.fromEntries(chosen().map((k) => [k, r])), $("#job-status"), $("#run"), "#run-progress");
});
const gatePass = () => { const R = S.result, mc = R?.mc || {}; return !!R && mc.mdd95 <= gate().mdd && mc.ror <= 0.05 && mc.sharpe_p5 > 0 && R.trades >= 100; };
const labelOf = (key) => { const s = S.strategies.find((x) => x.key === key); return s ? shortLabel(s) : key; };

function lwcOpts() {
  return { autoSize: true, layout: { background: { color: "transparent" }, textColor: C.muted, fontFamily: "JetBrains Mono", fontSize: 11,
    panes: { separatorColor: "rgba(148,163,184,0.12)", separatorHoverColor: "rgba(99,102,241,0.3)" }, attributionLogo: false },
    grid: { vertLines: { color: "rgba(148,163,184,0.06)" }, horzLines: { color: "rgba(148,163,184,0.06)" } },
    crosshair: { horzLine: { labelBackgroundColor: "#334155" }, vertLine: { labelBackgroundColor: "#334155" } },
    rightPriceScale: { borderColor: C.line, minimumWidth: 78 },
    timeScale: { borderColor: C.line, timeVisible: true, rightOffset: 6, tickMarkFormatter: (t, type) => {
      const s = et(t);                                       // "YYYY-MM-DD HH:MM" in ET
      return type === 0 ? s.slice(0, 4) : type === 1 ? s.slice(0, 7) : type === 2 ? s.slice(5, 10) : s.slice(11, 16);
    } },
    localization: { timeFormatter: (t) => `${et(t)} ET` } };
}
let EQ = null;
function equityChart() {
  if (EQ) return EQ;
  const chart = LWC.createChart($("#equity-chart"), lwcOpts());
  const line = chart.addSeries(LWC.AreaSeries, { lineColor: "#6d8cff", topColor: "rgba(109,140,255,0.28)", bottomColor: "rgba(109,140,255,0.0)",
    lineWidth: 2, priceFormat: { type: "price", precision: 3, minMove: 0.001 } }, 0);
  const uw = chart.addSeries(LWC.AreaSeries, { lineColor: "#ef4444", topColor: "rgba(239,68,68,0.04)", bottomColor: "rgba(239,68,68,0.42)",
    lineWidth: 1, lastValueVisible: false, priceLineVisible: false,    // near-0 drawdown box would cover the 0.00% tick
    priceFormat: { type: "custom", minMove: 0.01, formatter: (v) => `${v.toFixed(2)}%` } }, 1);
  line.priceScale().applyOptions({ scaleMargins: { top: 0.12, bottom: 0.06 } });
  uw.priceScale().applyOptions({ scaleMargins: { top: 0.2, bottom: 0.14 } });
  chart.timeScale().applyOptions({ rightOffset: 20 });            // ~1.3 px/bar: room for the last date label
  chart.panes()[1]?.setHeight(110);
  EQ = { chart, line, uw };
  return EQ;
}
function renderResultKpis() {
  const R = S.result, mc = R.mc || {};
  kpis("#stats", [
    { label: "trades / yr", value: R.trades_per_year, render: (v) => fmt(v, 1) },
    { label: "total return", value: R.total_pct, render: (v) => pct(v, 1), health: R.total_pct > 0 ? "good" : "bad" },
    { label: "annual Sharpe", value: R.sharpe, render: (v) => fmt(v), health: health(R.sharpe, 1, 0) },
    { label: "continuous MDD", value: R.mdd_pct, render: (v) => pct(v), health: health(R.mdd_pct, 6, 8, false) },
    ...dayGauge(R.worst_day_pct),
    { label: `MC MDD95 · gate ${gate().mdd}%`, value: mc.mdd95, render: (v) => pct(v), health: health(mc.mdd95, gate().mdd * 0.9, gate().mdd, false) },
    { label: `risk of ruin · −${mc.ruin_pct ?? 8}%`, value: mc.ror, render: (v) => fmt(v, 4), health: health(mc.ror, 0.01, 0.05, false) },
    { label: "Sharpe p5", value: mc.sharpe_p5, render: (v) => fmt(v), health: mc.sharpe_p5 > 0 ? "good" : "bad" },
    { label: "promotion gate", value: gatePass() ? "PASS" : "FAIL", health: gatePass() ? "good" : "bad", gate: true }]);
}
async function renderResult() {
  const R = S.result;
  renderResultKpis();
  const E = equityChart();
  const t0 = R.equity[0]?.time;                         // 45 whitespace bars: room for the first date label at the left edge
  const lead = t0 ? Array.from({ length: 45 }, (_, i) => ({ time: t0 - (45 - i) * 86400 })) : [];
  E.line.setData([...lead, ...R.equity]);
  E.uw.setData([...lead, ...R.underwater]);
  E.chart.timeScale().fitContent();
  const M = R.monthly, mo = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const zmax = Math.max(1, ...M.pct.flat().filter(isNum).map(Math.abs));
  Plotly.react("heatmap", [{ type: "heatmap", z: M.pct, y: M.years.map(String), x: mo, zmin: -zmax, zmax, xgap: 2, ygap: 2,
    colorscale: [[0, "#ef4444"], [0.5, "#101622"], [1, "#10b981"]], colorbar: { thickness: 10, outlinewidth: 0, tickfont: { family: "JetBrains Mono", size: 10 } },
    hovertemplate: "%{y} %{x}: %{z:.2f}%<extra></extra>", text: M.pct.map((r) => r.map((v) => isNum(v) ? v.toFixed(1) : "")), texttemplate: "%{text}",
    textfont: { family: "JetBrains Mono", size: 10 } }],
  layout({ margin: { l: 48, r: 10, t: 10, b: 36 }, yaxis: { autorange: "reversed", type: "category" }, xaxis: { tickangle: 0 } }), PCFG);
  const per = Object.entries(R.per_strategy);
  const years = [...new Set(per.flatMap(([, p]) => Object.keys(p.years)))].sort();
  Plotly.react("years", per.map(([k, p], i) => ({ type: "bar", name: labelOf(k), x: years, y: years.map((y) => p.years[y] ?? null),
    marker: { color: SERIES[i % SERIES.length] }, hovertemplate: `${p.label}<br>%{x}: %{y:.3f}R<extra></extra>` })),
  layout({ barmode: "group", bargap: 0.25, xaxis: { type: "category" }, yaxis: { title: { text: "net R / trade", standoff: 8 } } }), PCFG);
  $("#split").replaceChildren(table([["strategy", ([k]) => labelOf(k), "txt"], ["trades", ([, p]) => p.trades, "num"], ["net R", ([, p]) => fmt(p.net_R, 3), "num"],
    ["t", ([, p]) => fmt(p.t), "num"], ["long n/R", ([, p]) => `${p.long.trades}/${fmt(p.long.net_R, 3)}`, "num"],
    ["short n/R", ([, p]) => `${p.short.trades}/${fmt(p.short.net_R, 3)}`, "num"]], per));
  await renderStress(Object.keys(R.risk));
  fillInspectorSelect();
  await loadTrades($("#trade-strategy").value, true);
  if ($("#tab-mc").classList.contains("active")) renderMC(); else renderMCStats();
}
async function renderStress(keys) {
  const ks = [0, 0.5, 1, 1.25, 1.5, 2, 2.5, 3];
  const traces = [];
  for (const [i, k] of keys.entries()) {
    const t = await getTrades(k);
    traces.push({ type: "scatter", mode: "lines+markers", name: labelOf(k), x: ks, line: { color: SERIES[i % SERIES.length], width: 2, shape: "spline" },
      marker: { size: 6 }, hovertemplate: `${t.meta.label}<br>%{x}× cost: %{y:.3f}R<extra></extra>`,
      y: ks.map((m) => t.rows.reduce((a, r) => a + r.r - (m - 1) * r.cost_r, 0) / t.rows.length) });
  }
  Plotly.react("stress", traces, layout({ xaxis: { title: { text: "cost multiple (1 = modelled)", standoff: 6 }, dtick: 0.5 },
    yaxis: { title: { text: "net R / trade", standoff: 8 } },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "#5b6679", dash: "dot" } },
      { type: "line", x0: 1, x1: 1, yref: "paper", y0: 0, y1: 1, line: { color: "rgba(99,102,241,.45)", dash: "dot" } }] }), PCFG);
}

// trade inspector
function fillInspectorSelect() {
  const keys = S.result ? Object.keys(S.result.risk) : chosen();
  const pool = S.strategies.filter((s) => keys.includes(s.key));
  const sel = $("#trade-strategy"), keep = sel.value;
  sel.replaceChildren(...(pool.length ? pool : S.strategies).map((s) => h("option", { value: s.key, title: s.label }, `${shortLabel(s)} · ${s.symbol}`)));
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}
const FILTERS = {
  all: (rows) => rows, wins: (rows) => rows.filter((x) => x.r.r > 0), stops: (rows) => rows.filter((x) => x.r.why === 1),
  top: (rows) => [...rows].sort((a, b) => b.r.r - a.r.r).slice(0, 5), worst: (rows) => [...rows].sort((a, b) => a.r.r - b.r.r).slice(0, 5) };
$$("#trade-filters button").forEach((b) => b.addEventListener("click", () => {
  $$("#trade-filters button").forEach((x) => x.classList.toggle("active", x === b));
  S.filter = b.dataset.f;
  loadTrades($("#trade-strategy").value, true);
}));
async function loadTrades(key, autoFirst = false) {
  if (!key) return;
  const t = await getTrades(key);
  S.key = key;
  const rows = FILTERS[S.filter](t.rows.map((r, i) => ({ r, i })));
  $("#filter-count").textContent = `${rows.length} of ${t.rows.length}`;
  const tb = $("#trade-table tbody");
  tb.replaceChildren(...rows.map(({ r, i }) => {
    const tr = h("tr", {},
      h("td", { class: "num" }, i + 1), h("td", {}, et(r.t_in)), h("td", { class: `txt ${r.side > 0 ? "good" : "bad"}` }, r.side > 0 ? "BUY" : "SELL"),
      h("td", { class: `num ${r.r > 0 ? "good" : "bad"}` }, fmt(r.r, 2)), h("td", { class: "txt" }, ["time", "stop", "target"][r.why] ?? r.why));
    tr.addEventListener("click", () => select(tr, t, r));
    return tr;
  }));
  if (autoFirst && tb.firstChild) tb.firstChild.click();
}
function select(tr, t, r) {
  $$("#trade-table tr.sel").forEach((x) => x.classList.remove("sel"));
  tr.classList.add("sel");
  const wrap = tr.closest(".table-wrap");
  if (tr.offsetTop < wrap.scrollTop || tr.offsetTop > wrap.scrollTop + wrap.clientHeight - 30) wrap.scrollTop = tr.offsetTop - 40;   // no page jump
  inspect(t, r);
}
$("#trade-strategy").addEventListener("change", (e) => loadTrades(e.target.value, true));
$$("#tf-seg button").forEach((b) => b.addEventListener("click", () => {
  $$("#tf-seg button").forEach((x) => x.classList.toggle("active", x === b));
  S.tf = Number(b.dataset.tf);
  if (S.sel) inspect(...S.sel);
}));
const dur = (s) => { const hh = Math.floor(s / 3600), mm = Math.round((s % 3600) / 60); return hh ? `${hh}h ${String(mm).padStart(2, "0")}m` : `${mm}m`; };
let CC = null;
async function inspect(t, r) {
  S.sel = [t, r];
  const leg = t.meta.symbol.split("/")[0];                                      // a pair: leg A's chart and fills
  const tf = S.tf, pad = tf === 5 ? 6 * 3600 : 18 * 3600, dp = leg === "EURUSD" ? 5 : leg === "USDJPY" ? 3 : 2;
  const start = r.t_in - pad, end = Math.min(r.t_out + pad / 2, 1735689600);
  const cell = (k, v, cls = "") => h("div", {}, h("span", {}, k), h("b", { class: cls }, v));
  $("#ribbon").replaceChildren(
    h("div", { class: "head" }, h("span", {}, `${labelOf(S.key)} · ${t.meta.symbol} · ${r.side > 0 ? "BUY" : "SELL"}`), h("span", { class: "mono" }, `${et(r.t_in)} → ${et(r.t_out)} ET`)),
    cell("entry", fmt(r.entry, dp)), cell("stop", isNum(r.stop) ? fmt(r.stop, dp) : "none", "bad"), cell(`exit · ${["time", "stop", "target"][r.why] ?? ""}`, fmt(r.exit, dp)),
    cell("net R", `${r.r > 0 ? "+" : ""}${fmt(r.r, 3)}`, r.r > 0 ? "good" : "bad"), cell("duration", dur(r.t_out - r.t_in)), cell("cost R", fmt(r.cost_r, 3)));
  let bars;
  try { bars = await api(`/api/candles?symbol=${leg}&start=${start}&end=${end}&tf=${tf}`); }
  catch (e) { return toast(e.message, "err"); }
  if (S.sel[1] !== r) return;                                               // a newer click won
  if (!CC) CC = { chart: LWC.createChart($("#candle-chart"), lwcOpts()) };
  if (CC.series) CC.chart.removeSeries(CC.series);
  const keep = [r.entry, r.stop, r.exit].filter(isNum);                     // keep entry / stop / exit on screen
  CC.series = CC.chart.addSeries(LWC.CandlestickSeries, { upColor: C.good, downColor: C.bad, borderVisible: false, wickUpColor: C.good, wickDownColor: C.bad,
    priceFormat: { type: "price", precision: dp, minMove: 10 ** -dp },
    autoscaleInfoProvider: (base) => {
      const a = base();
      if (a?.priceRange) { a.priceRange.minValue = Math.min(a.priceRange.minValue, ...keep); a.priceRange.maxValue = Math.max(a.priceRange.maxValue, ...keep); }
      return a;
    } });
  CC.series.priceScale().applyOptions({ scaleMargins: { top: 0.12, bottom: 0.1 } });
  CC.series.setData(bars);
  const snap = (x) => Math.floor(x / (tf * 60)) * tf * 60, long = r.side > 0;
  LWC.createSeriesMarkers(CC.series, [
    { time: snap(r.t_in), position: long ? "belowBar" : "aboveBar", color: "#6d8cff", shape: long ? "arrowUp" : "arrowDown", text: "entry" },
    { time: snap(r.t_out), position: long ? "aboveBar" : "belowBar", color: r.r > 0 ? C.good : C.bad, shape: "circle", text: `exit ${fmt(r.r, 2)}R` }].sort((a, b) => a.time - b.time));
  CC.series.createPriceLine({ price: r.entry, color: "#6d8cff", lineWidth: 1, lineStyle: LWC.LineStyle.Dotted, axisLabelVisible: true, title: "entry" });
  if (isNum(r.stop)) CC.series.createPriceLine({ price: r.stop, color: C.bad, lineWidth: 2, lineStyle: LWC.LineStyle.Dashed, axisLabelVisible: true, title: "stop" });
  CC.chart.timeScale().fitContent();
}


// ---- account rules + prop simulator (prop-firm agnostic: presets only fill the fields) -------------------------
const RS = { defaults: null, presets: {}, preset: "", values: {}, gates: { mdd: 6, ruin: 8 } };
const RV = () => RS.values;
const gate = () => RS.gates;
const F = {   // [key, label, kind]
  acct: [["starting_balance", "starting balance $", "num"], ["eval_phases", "evaluation phases", "sel:0,1,2"], ["phase1_target_pct", "phase 1 target %", "num"],
    ["phase2_target_pct", "phase 2 target %", "num"], ["min_trading_days", "min trading days", "int"], ["payout_buffer_pct", "payout buffer %", "num"],
    ["payout_min_profit_pct", "payout min profit %", "num"], ["profit_split_pct", "profit split %", "num"]],
  dd: [["daily_loss_pct", "daily loss %", "num"], ["daily_loss_base", "daily limit sized on", "sel:initial,day_start"], ["daily_reset_utc", "daily reset (UTC)", "time"], ["max_dd_pct", "max drawdown %", "num"],
    ["dd_mode", "drawdown mode", "dd"], ["trailing_lock_at_start", "trailing floor locks at start", "bool"], ["max_risk_per_asset_pct", "max open loss per asset %", "num"],
    ["per_asset_safety_cap_usd", "min-lot safety cap $", "num"], ["reopen_cooldown_min", "same asset + side chain (min)", "int"],
    ["consistency_best_day_pct", "best day ≤ % of profit", "num"], ["daily_profit_cap_usd", "daily profit cap $", "num"]],
  exec: [["risk_pct", "risk per trade %", "num"], ["cost_stress_mult", "cost stress ×", "num"], ["max_losses_per_day", "max losing trades / day", "int"],
    ["stop_after_first_win", "stop after first win", "bool"], ["dec_jan_risk_scale", "Dec / Jan risk ×", "num"], ["max_lot", "max lots / position", "num"]],
  gates: [["mdd", "MC MDD95 gate %", "gnum"], ["ruin", "risk-of-ruin level %", "gnum"]] };
const SYM_COLS = [["min_lot", "min lot"], ["lot_step", "step"], ["contract_size", "contract"], ["commission_per_lot", "comm $"]];
function ruleInput(k, kind, v) {
  if (kind === "bool") return h("input", { type: "checkbox", class: "switch", "data-r": k, checked: !!v });
  if (kind === "dd" || kind.startsWith("sel:")) {
    const opts = kind === "dd" ? RS.dd_modes : kind.slice(4).split(",");
    const sel = h("select", { "data-r": k }, ...opts.map((o) => h("option", { value: o }, String(o).replace(/_/g, " "))));
    sel.value = String(v ?? opts[0]); return sel;
  }
  if (kind === "time") return h("input", { type: "text", "data-r": k, value: v, pattern: "\\d{1,2}:\\d{2}", "aria-label": k });
  return h("input", { type: "number", step: "any", min: "0", "data-r": k, "data-kind": kind, value: v ?? 0, "aria-label": k });
}
function renderRules() {
  for (const [g, fields] of Object.entries(F)) {
    $(`#rules-card [data-group=${g}]`).replaceChildren(...fields.map(([k, label, kind]) =>
      h("label", {}, h("span", {}, label), ruleInput(k, kind, kind === "gnum" ? RS.gates[k] : RS.values[k]))));
  }
  const syms = RS.values.symbols || {};
  $("#sym-specs").replaceChildren(table([["symbol", ([s]) => SYM[s] || s, "txt"], ...SYM_COLS.map(([c, lab]) => [lab, ([s, v]) =>
    h("input", { type: "number", step: "any", min: "0", "data-sym": s, "data-c": c, value: v[c], "aria-label": `${s} ${c}` }), "num"])], Object.entries(syms)));
  $("#rules-badge").textContent = RS.preset || "Custom";
  $("#rules-badge").className = `tag ${RS.preset ? "ready" : "bench"}`;
  $("#preset").value = RS.preset;
  $("#rules-note").textContent = RS.preset ? (RS.presets[RS.preset]?.note || "") : "free edit";
  if ($("#risk")) syncRisk(null);
}
function readRules() {
  for (const i of $$("#rules-card [data-r]")) {
    const k = i.dataset.r;
    const v = i.type === "checkbox" ? i.checked : i.tagName === "SELECT" ? (k === "eval_phases" ? Number(i.value) : i.value)
      : i.type === "number" ? (i.dataset.kind === "int" ? Math.round(Number(i.value)) : Number(i.value)) : i.value;
    if (i.dataset.kind === "gnum") RS.gates[k] = Number(i.value); else RS.values[k] = v;
  }
  for (const i of $$("#sym-specs input")) RS.values.symbols[i.dataset.sym][i.dataset.c] = Number(i.value);
}
function saveRules() { try { localStorage.setItem("msle.rules", JSON.stringify({ preset: RS.preset, values: RS.values, gates: RS.gates })); } catch { /* private mode */ } }
function applyPreset(name) {
  const p = RS.presets[name] || {};
  const v = structuredClone(RS.defaults);
  for (const [k, x] of Object.entries(p)) if (k !== "note") v[k] = x;
  v.risk_pct = RS.values.risk_pct ?? v.risk_pct;                       // the risk slider is yours, not the firm's
  RS.values = v; RS.preset = name;
  const dd = Number(v.max_dd_pct) || 0;
  RS.gates = { mdd: dd ? +(dd / 2).toFixed(2) : 6, ruin: dd || 8 };     // gate at half the firm's max DD, ruin at it
  renderRules(); saveRules(); rulesChanged();
}
function rulesChanged() {                                             // every gauge that shows a rule
  if (S.result) { renderMCStats(); if ($("#tab-mc").classList.contains("active")) renderMC(); refreshStatsLabels(); }
  if (LIVE) renderLive(LIVE);
}
function refreshStatsLabels() { if (S.result) renderResultKpis(); }
function dayGauge(worst) {
  const d = Number(RV().daily_loss_pct) || 0;
  return [{ label: d ? `worst day · vs ${d}% daily` : "worst day · no daily limit", value: worst, render: (v) => pct(v),
    health: d ? health(-worst, d / 2, d, false) : "neutral" }];
}
function syncRisk(v) {
  const inp = $('#rules-card [data-r="risk_pct"]');
  if (v === null) { const r = Number(RS.values.risk_pct); if (r >= 0.1 && r <= 0.5 && $("#risk")) { $("#risk").value = r; $("#risk-val").textContent = `${r.toFixed(2)}%`; setRiskFill(); } return; }
  RS.values.risk_pct = v; if (inp) inp.value = v; saveRules();
}
async function initRules() {
  try {
    const d = await api("/api/prop/presets");
    RS.defaults = d.defaults; RS.presets = d.presets; RS.dd_modes = d.dd_modes;
    $("#preset").replaceChildren(h("option", { value: "" }, "Custom / Free Edit"), ...Object.keys(d.presets).map((n) => h("option", { value: n }, n)));
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem("msle.rules") || "null"); } catch { saved = null; }
    if (saved?.values && Object.keys(saved.values).every((k) => k in d.defaults)) {
      RS.values = { ...structuredClone(d.defaults), ...saved.values, symbols: { ...d.defaults.symbols, ...saved.values.symbols } };
      RS.preset = saved.preset || ""; RS.gates = saved.gates || RS.gates; renderRules(); rulesChanged();
    } else applyPreset("Personal / No Prop Limits");
  } catch (e) {
    $("#rules-note").textContent = `prop simulator unavailable (${e.message}): restart the dashboard to load the new endpoints`;
    RS.values = { daily_loss_pct: 4, max_dd_pct: 12, dd_mode: "static", symbols: {} };
  }
}
$("#preset").addEventListener("change", (e) => { if (e.target.value) applyPreset(e.target.value); else { RS.preset = ""; renderRules(); saveRules(); rulesChanged(); } });
$("#rules-card").addEventListener("change", (e) => {
  if (!e.target.matches("[data-r], #sym-specs input")) return;
  readRules();
  if (e.target.dataset.r !== "risk_pct") RS.preset = "";             // any rule edit -> Custom
  else syncRisk(null);
  e.target.classList.add("changed");
  $("#rules-badge").textContent = RS.preset || "Custom"; $("#rules-badge").className = `tag ${RS.preset ? "ready" : "bench"}`;
  $("#preset").value = RS.preset; $("#rules-note").textContent = RS.preset ? (RS.presets[RS.preset]?.note || "") : "free edit";
  saveRules(); rulesChanged();
});
async function poll(job, statusEl, t0) {
  for (;;) {
    await new Promise((r) => setTimeout(r, 400));
    const j = await api(`/api/jobs/${job}`);
    statusEl.textContent = `job ${job} · ${j.status} · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    if (j.status === "error") throw new Error(j.error);
    if (j.status === "done") return j.result;
  }
}
$("#prop-run").addEventListener("click", async () => {
  const keys = chosen();
  if (!keys.length) return toast("Switch on at least one strategy at the left.", "err");
  readRules();
  const btn = $("#prop-run"), st = $("#prop-status"), t0 = performance.now();
  btn.disabled = true; btn.classList.add("busy"); $("#prop-progress").classList.add("on"); $("#prop-stats").classList.add("skeleton");
  try {
    const { job } = await api("/api/prop/sim", { method: "POST", body: { keys, rules: RS.values, start: $("#win-start").value || null, end: $("#win-end").value || null } });
    const r = await poll(job, st, t0);
    renderProp(r);
    st.textContent = `done in ${((performance.now() - t0) / 1000).toFixed(1)} s · ${r.starts} starts ${r.first_start} → ${r.last_start} · ${keys.length} strategies`;
    toast(`Prop sim · ${RS.preset || "custom"} · payout-eligible ${pct(r["payout_%"], 0)} of starts`, "ok");
  } catch (e) { st.textContent = ""; toast(`Prop sim: ${e.message}`, "err"); }
  finally { btn.disabled = false; btn.classList.remove("busy"); $("#prop-progress").classList.remove("on"); $("#prop-stats").classList.remove("skeleton"); }
});
function renderProp(r) {
  const L = r.limits, usd0 = (v) => isNum(v) ? `$${Math.round(v).toLocaleString()}` : "—", ph = r.rules.eval_phases;
  const specs = [];
  for (let k = 1; k <= ph; k++) specs.push({ label: `phase ${k} passed · ${L["phase_targets_%"][k - 1]}% target`, value: r[`phase${k}_pass_%`], render: (v) => pct(v, 0), health: health(r[`phase${k}_pass_%`], 60, 30) });
  specs.push({ label: L.payout_target_$ ? `payout-eligible · +${usd0(L.payout_target_$)}${r.rules.consistency_best_day_pct ? `, best day ≤ ${r.rules.consistency_best_day_pct}%` : ""}` : "payout-eligible (no target set)",
    value: r["payout_%"], render: (v) => pct(v, 0), health: health(r["payout_%"], 60, 30) });
  specs.push({ label: L.daily_loss_$ ? `daily-loss breach · ${usd0(L.daily_loss_$)}` : "daily-loss breach · off", value: r["breach_daily_%"], render: (v) => pct(v, 1), health: health(r["breach_daily_%"], 2, 10, false) });
  specs.push({ label: L.max_dd_$ ? `max-DD breach · ${usd0(L.max_dd_$)} ${r.rules.dd_mode.replace(/_/g, " ")}` : "max-DD breach · off", value: r["breach_dd_%"], render: (v) => pct(v, 1), health: health(r["breach_dd_%"], 2, 10, false) });
  specs.push({ label: L.asset_cap_$ ? `per-asset breach · ${usd0(L.asset_cap_$)}` : "per-asset breach · off", value: r["breach_asset_%"], render: (v) => pct(v, 1), health: health(r["breach_asset_%"], 2, 10, false) });
  specs.push({ label: ph ? "median days to pass phase 1" : "median days to payout", value: ph ? r.days_to_pass_med : r.days_to_payout_med, render: (v) => fmt(v, 0), health: "neutral" });
  specs.push({ label: `expected payout · ${r.rules.profit_split_pct}% split`, value: r["expected_payout_$"], render: (v) => usd(v), health: "neutral" });
  specs.push({ label: "never-stopped account return", value: r["full_return_%"], render: (v) => pct(v, 1), health: r["full_return_%"] > 0 ? "good" : "bad" });
  specs.push({ label: L.daily_loss_$ ? `worst day $ · limit ${usd0(L.daily_loss_$)}` : "worst day $", value: r["max_day_loss_$"], render: (v) => usd(v), health: L.daily_loss_$ ? health(r["max_day_loss_$"], L.daily_loss_$ * 0.6, L.daily_loss_$, false) : "neutral" });
  kpis("#prop-stats", specs);
  $("#prop-out").hidden = false;
  const c = r.curve || [], S0 = r.rules.starting_balance;
  const shapes = [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: S0, y1: S0, line: { color: "#5b6679", dash: "dot" } }];
  if (L.max_dd_$ && r.rules.dd_mode === "static") shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: S0 - L.max_dd_$, y1: S0 - L.max_dd_$, line: { color: C.bad, dash: "dash" } });
  Plotly.react("prop-curve", [{ x: c.map((p) => new Date(p.time * 1000)), y: c.map((p) => p.value), mode: "lines", line: { color: "#6d8cff", width: 2 },
    name: "balance", hovertemplate: "%{x|%Y-%m-%d}: $%{y:,.2f}<extra></extra>" }],
  layout({ margin: { l: 64, r: 14, t: 26, b: 40 }, title: { text: "never-stopped account · closed balance", font: { size: 11, color: C.muted }, x: 0 },
    yaxis: { tickprefix: "$" }, shapes }), PCFG);
  const rows = [["starts", `${r.starts} · ${r.first_start} → ${r.last_start}`], ["open at data end", pct(r["open_%"], 1)],
    ["breaches by asset", Object.entries(r.breach_by_asset || {}).map(([a, n]) => `${a} ${n}`).join(", ") || "none"],
    ["median days to payout", fmt(r.days_to_payout_med, 0)], ["median payout $ (at eligibility)", usd(r["payout_$_med"])],
    ["median best day $ (payouts)", usd(r["best_day_$_med"])], ["trades / yr (full run)", fmt(r.trades_per_yr, 1)], ["net R (full run)", fmt(r.full_net_R, 1)],
    ["full run: days a per-asset cap was hit", r.full_asset_cap_days], ["full run: daily-loss breach days", r.full_daily_breach_days],
    ["full run: max-DD breach days", r.full_dd_breach_days], ["full run: profit-cap days", r.full_capped_days],
    ...Object.keys(r).filter((k) => k.startsWith("open_loss_")).map((k) => [`worst open loss ${k.slice(10, -2)}${L.asset_cap_$ ? ` · cap ${usd0(L.asset_cap_$)}` : ""}`, usd(r[k])])];
  $("#prop-detail").replaceChildren(table([["", (x) => x[0], "txt"], ["", (x) => x[1], "num"]], rows));
}
$("#rules-to-profile").addEventListener("click", async () => {
  readRules();
  const v = RS.values, cur = await api("/api/config/account_profile").catch(() => null);
  if (!cur) return toast("Could not read the account profile.", "err");
  const doc = { ...cur, name: RS.preset || "Custom rules", balance: v.starting_balance, daily_loss_pct: v.daily_loss_pct, daily_reset_utc: v.daily_reset_utc,
    trailing_dd_pct: v.max_dd_pct, trailing_lock_at_start: v.trailing_lock_at_start, max_risk_per_asset_pct: v.max_risk_per_asset_pct,
    per_asset_safety_usd: v.per_asset_safety_cap_usd, asset_reopen_cooldown_min: v.reopen_cooldown_min, consistency_best_day_pct: v.consistency_best_day_pct,
    payout_buffer_pct: v.payout_buffer_pct, payout_min_profit_pct: v.payout_min_profit_pct, max_lot_per_position: v.max_lot,
    daily_loss_base: v.daily_loss_base || "initial", daily_profit_cap_usd: Number(v.daily_profit_cap_usd) || 0 };
  await saveConfig("account_profile", doc);                            // validated server-side; refused values are shown
  loadCopilot();
});

// ---- strategy backtest lab (pairs + top-down GP; async jobs, 2020-2024 only) ----------------------------------
const BT = { kind: "pairs", reg: null, vals: { pairs: null, topdown: null } };
const BT_MAIN = { pairs: ["timeframe", "lookback_bars", "entry_z", "exit_z", "stop_z", "use_adf", "adf_pvalue_max", "max_hold_bars", "flat_et", "weekend_flat"],
  topdown: ["pip_mode", "pip_size", "sl_min_pips", "sl_max_pips", "fib_min", "fib_max", "allow_fast_fib", "entry_mode", "use_volume_filter", "risk_free_at_1r",
    "defensive_be", "be_trigger_r", "tp_r_normal", "tp_r_dec_jan", "dec_jan_risk_scale", "max_losses_per_day", "stop_after_first_win"] };
const BT_INT = new Set(["lookback_bars", "max_hold_bars", "swing_lookback", "ltf_swing_lookback", "h1_swing_lookback", "box_confirm_closes",
  "setup_expiry_bars", "pending_expiry_bars", "tap_expiry_bars", "max_losses_per_day", "sweep_tf"]);
const BT_SEL = { timeframe: () => BT.reg.timeframes, entry_mode: () => ["pending_stop", "5m_close"], pip_mode: () => ["fixed", "atr_pct"],
  sl_anchor: () => ["structure", "gp"], sweep_tf: () => [15, 30] };
async function loadBacktestRegistry() {
  try { BT.reg = await api("/api/backtest/registry"); }
  catch (e) { $("#bt-target-note").textContent = `unavailable (${e.message}): restart the dashboard to load the new endpoints`; $("#bt-run").disabled = true; return; }
  BT.vals = { pairs: structuredClone(BT.reg.pairs_defaults), topdown: structuredClone(BT.reg.topdown_defaults) };
  renderBT();
  if (S.strategies.length) loadStrategies().catch(() => {});        // pairs WAITING entries in the sidebar
}
function btField(k, v) {
  const d = (BT.kind === "pairs" ? BT.reg.pairs_defaults : BT.reg.topdown_defaults)[k];
  let el;
  if (BT_SEL[k]) { el = h("select", { "data-p": k }, ...BT_SEL[k]().map((o) => h("option", { value: o }, String(o)))); el.value = String(v); }
  else if (typeof d === "boolean") el = h("input", { type: "checkbox", class: "switch", "data-p": k, checked: !!v });
  else if (typeof d === "number") el = h("input", { type: "number", step: BT_INT.has(k) ? "1" : "any", "data-p": k, "data-int": BT_INT.has(k) ? "1" : "", value: v });
  else el = h("input", { type: "text", "data-p": k, value: v ?? "", placeholder: "off" });
  return h("label", { title: k }, h("span", {}, k.replace(/_/g, " ")), el);
}
function renderBT() {
  if (!BT.reg) return;
  const v = BT.vals[BT.kind], main = BT_MAIN[BT.kind];
  $("#bt-form").replaceChildren(...main.map((k) => btField(k, v[k])));
  $("#bt-more-form").replaceChildren(...Object.keys(v).filter((k) => !main.includes(k)).map((k) => btField(k, v[k])));
  $("#bt-more").hidden = !Object.keys(v).some((k) => !main.includes(k));
  const sel = $("#bt-target"), keep = sel.value;
  const opts = BT.kind === "pairs" ? BT.reg.pairs.map((p) => h("option", { value: p.pair, disabled: p.status !== "READY" || null },
    `${p.pair.replace("USATECHIDXUSD", "NAS100")}${p.status === "READY" ? "" : " · WAITING DATA"}`)) : BT.reg.topdown_symbols.map((s) => h("option", { value: s }, SYM[s] || s));
  sel.replaceChildren(...opts);
  if ([...sel.options].some((o) => o.value === keep && !o.disabled)) sel.value = keep;
  $("#bt-target-note").textContent = BT.kind === "pairs" ? `${BT.reg.pairs.filter((p) => p.status === "READY").length} of ${BT.reg.pairs.length} pairs have BID+ASK 2020–24 on disk`
    : "XAUUSD history is bid-only: ask = bid + 0.25 (modelled spread)";
}
function readBT() {
  const v = BT.vals[BT.kind];
  for (const i of $$("#bt-card [data-p]")) {
    const k = i.dataset.p, d = (BT.kind === "pairs" ? BT.reg.pairs_defaults : BT.reg.topdown_defaults)[k];
    v[k] = i.type === "checkbox" ? i.checked : typeof d === "number" ? (i.dataset.int ? Math.round(Number(i.value)) : Number(i.value))
      : k === "sweep_tf" ? Number(i.value) : (i.value === "" ? null : i.value);
  }
  return v;
}
$$("#bt-seg button").forEach((b) => b.addEventListener("click", () => {
  if (BT.reg) readBT();
  $$("#bt-seg button").forEach((x) => x.classList.toggle("active", x === b));
  BT.kind = b.dataset.bt; renderBT();
}));
$("#bt-reset").addEventListener("click", () => { if (!BT.reg) return; BT.vals[BT.kind] = structuredClone(BT.kind === "pairs" ? BT.reg.pairs_defaults : BT.reg.topdown_defaults); renderBT(); });
$("#bt-run").addEventListener("click", async () => {
  if (!BT.reg) return;
  const params = readBT(), target = $("#bt-target").value, btn = $("#bt-run"), st = $("#bt-status"), t0 = performance.now();
  if (!target) return toast("No target with data on disk.", "err");
  btn.disabled = true; btn.classList.add("busy"); $("#bt-progress").classList.add("on");
  try {
    const { job } = await api("/api/backtest", { method: "POST", body: { strategy: BT.kind, target, params } });
    const r = await poll(job, st, t0);
    renderBTResult(r);
    st.textContent = `done in ${((performance.now() - t0) / 1000).toFixed(1)} s · ${r.key || ""}`;
    if (r.file) {
      const keep = chosen();
      delete S.trades[r.key];
      await loadStrategies();
      $$("#tab-lab .strat input.switch:not(:disabled)").forEach((x) => { x.checked = keep.includes(x.value); });
      renderWeights(true); fillInspectorSelect();
      toast(`Exported ${r.key} · ${r.stats.trades} trades · switch it on at the left to add it to a book`, "ok");
    } else toast(r.status === "READY" ? `${r.stats?.trades ?? 0} trades: too few to export (≥ 3)` : `${r.status}: ${r.why || ""}`, "err");
  } catch (e) { st.textContent = ""; toast(`Backtest: ${e.message}`, "err"); }
  finally { btn.disabled = false; btn.classList.remove("busy"); $("#bt-progress").classList.remove("on"); }
});
function renderBTResult(r) {
  $("#bt-out").hidden = false;
  const st = r.stats || {};
  const show = (k, v) => typeof v === "number" ? (Number.isInteger(v) ? v : fmt(v, /^(win|p|p_ctrl|adf|exit_|partial|be_share)/.test(k) ? 3 : 3)) : String(v ?? "—");
  $("#bt-stats").replaceChildren(h("h3", {}, `${r.pair || r.symbol || ""} · ${r.status}`), table([["stat", (x) => x[0], "txt"], ["value", (x) => show(...x), "num"]],
    Object.entries(st).filter(([, v]) => v !== null && !(typeof v === "number" && Number.isNaN(v)))));
  const fun = r.funnel ? Object.entries(r.funnel) : [["bars", r.bars], ["ADF gate pass share", r.adf_pass_share]];
  $("#bt-funnel").replaceChildren(h("h3", {}, r.funnel ? "setup funnel · where setups die" : "pair diagnostics"),
    table([["stage", (x) => x[0].replace(/_/g, " "), "txt"], ["count", (x) => show(x[0], x[1]), "num"]], fun));
}

// ---- 2 monte carlo ----------------------------------------------------------------------------------------
function renderWeights(resetToGlobal = false) {
  const r = Number($("#risk").value);
  const keep = resetToGlobal ? {} : Object.fromEntries($$("#weights input").map((x) => [x.dataset.key, x.value]));
  const keys = chosen();
  $("#weights").replaceChildren(...(keys.length ? keys.map((k) => {
    const s = S.strategies.find((x) => x.key === k);
    return h("label", { class: "strat", title: s.label }, h("div", {}, h("div", { class: "name" }, shortLabel(s)), h("small", {}, `${SYM[s.symbol] || s.symbol} · ${s.trades} trades`)),
      h("input", { type: "number", min: "0.10", max: "0.50", step: "0.05", value: keep[k] ?? r.toFixed(2), "data-key": k }));
  }) : [h("p", { class: "muted" }, "Switch on strategies in the Research Lab.")]));
}
$("#resim").addEventListener("click", () => runPortfolio(Object.fromEntries($$("#weights input").map((x) => [x.dataset.key, Number(x.value)])),
  $("#mc-status"), $("#resim"), "#resim-progress"));
function renderMCStats() {
  const mc = S.result?.mc;
  if (!mc || mc.error) return;
  kpis("#mc-stats", [
    { label: "MDD p50", value: mc.mdd50, render: (v) => pct(v), health: health(mc.mdd50, 4, 6, false) },
    { label: `MDD p95 · gate ${gate().mdd}%`, value: mc.mdd95, render: (v) => pct(v), health: health(mc.mdd95, gate().mdd * 0.9, gate().mdd, false) },
    { label: `risk of ruin · −${mc.ruin_pct ?? 8}%`, value: mc.ror, render: (v) => fmt(v, 4), health: health(mc.ror, 0.01, 0.05, false) },
    { label: "Sharpe p5", value: mc.sharpe_p5, render: (v) => fmt(v), health: mc.sharpe_p5 > 0 ? "good" : "bad" },
    { label: "Sharpe p50", value: mc.sharpe_p50, render: (v) => fmt(v), health: health(mc.sharpe_p50, 1, 0) },
    { label: "final p50", value: mc.final_p50_pct, render: (v) => pct(v, 1), health: mc.final_p50_pct > 0 ? "good" : "bad" }]);
}
// vertical marker with a boxed label pill, nudged right of its line; row stacks pills downward to avoid collisions
function vline(x, color, label, row, left = false) {
  return { shape: { type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color, dash: "dash", width: 1.5 } },
    ann: { x, xref: "x", yref: "paper", y: 1 - row * 0.13, text: label, showarrow: false, xanchor: left ? "right" : "left", yanchor: "top", xshift: left ? -5 : 5,
      font: { color, family: "JetBrains Mono", size: 10.5 }, bgcolor: "rgba(9,13,20,0.92)", bordercolor: color, borderwidth: 1, borderpad: 3 } };
}
function renderMC() {
  const R = S.result, mc = R?.mc;
  if (!mc || mc.error) return;
  renderMCStats();
  $("#fan-sub").textContent = `${mc.iters.toLocaleString()} day-level block-bootstrap paths · block ${mc.block} days · ${mc.days} trading days · ${mc.trades} trades`;
  const x = mc.step, b = mc.bands;
  const paths = (mc.paths || []).map((y, i) => ({ x, y, mode: "lines", line: { color: "#cbd5e1", width: 1 }, opacity: 0.12,
    hoverinfo: "skip", showlegend: i === 0, name: "sample paths", legendgroup: "paths" }));
  const band = (lo, hi, c) => [{ x, y: b[hi], line: { width: 0 }, showlegend: false, hoverinfo: "skip", mode: "lines" },
    { x, y: b[lo], fill: "tonexty", fillcolor: c, line: { width: 0 }, mode: "lines", name: `${lo}–${hi}`, hovertemplate: `${lo}: %{y:.3f}<extra></extra>` }];
  Plotly.react("fan", [...paths, ...band("p5", "p95", "rgba(99,102,241,0.14)"), ...band("p25", "p75", "rgba(99,102,241,0.32)"),
    { x, y: b.p50, mode: "lines", line: { color: "#6d8cff", width: 2.5 }, name: "median", hovertemplate: "median: %{y:.3f}<extra></extra>" }],
  layout({ xaxis: { title: { text: "trading day", standoff: 6 } }, yaxis: { title: { text: "equity (start = 1)", standoff: 8 } },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 1, y1: 1, line: { color: "#5b6679", dash: "dot" } }] }), PCFG);
  const G = gate(), V = RV(), ddp = Number(V.max_dd_pct) || 0, ru = mc.ruin_pct ?? 8;
  const hi = Math.max(Math.ceil(Math.max(...mc.mdd, G.mdd, ru, ddp) + 1), 6);
  const lines = [vline(mc.mdd95, C.text, `p95 ${mc.mdd95.toFixed(2)}%`, 0), vline(G.mdd, C.warn, `${G.mdd}% gate`, 1)];
  if (ru !== ddp) lines.push(vline(ru, C.bad, `${ru}% ruin`, 2));
  if (ddp > 0) lines.push(vline(ddp, "#a78bfa", `${ddp}% max DD · ${RS.preset || "custom"}`, 0, true));
  Plotly.react("mdd-hist", [{ type: "histogram", x: mc.mdd, xbins: { start: 0, end: hi, size: hi / 90 }, marker: { color: "rgba(109,140,255,0.85)", line: { width: 0 } },
    hovertemplate: "MDD %{x:.2f}%: %{y} paths<extra></extra>" }],
  layout({ bargap: 0.04, xaxis: { title: { text: "max drawdown %", standoff: 6 }, range: [0, hi] }, yaxis: { title: { text: "paths", standoff: 8 } },
    margin: { l: 56, r: 18, t: 16, b: 48 }, shapes: lines.map((l) => l.shape), annotations: lines.map((l) => l.ann) }), PCFG);
  const sl = [vline(mc.sharpe_p5, C.warn, `p5 ${mc.sharpe_p5.toFixed(2)}`, 0), vline(0, C.bad, "0", 1), vline(mc.sharpe_p50, C.text, `p50 ${mc.sharpe_p50.toFixed(2)}`, 1)];
  Plotly.react("sharpe-hist", [{ type: "histogram", x: mc.sharpe, nbinsx: 90, marker: { color: "rgba(16,185,129,0.8)", line: { width: 0 } },
    hovertemplate: "Sharpe %{x:.2f}: %{y} paths<extra></extra>" }],
  layout({ bargap: 0.04, xaxis: { title: { text: "annualised Sharpe", standoff: 6 } }, yaxis: { title: { text: "paths", standoff: 8 } },
    margin: { l: 56, r: 18, t: 16, b: 48 }, shapes: sl.map((l) => l.shape), annotations: sl.map((l) => l.ann) }), PCFG);
  const CR = R.correlation, labs = CR.keys.map(labelOf), full = CR.labels;
  const hover = (i, j, extra) => `${full[i]}<br>× ${full[j]}<br>${extra}`;
  Plotly.react("corr", [{ type: "heatmap", z: CR.corr, x: labs, y: labs, zmin: -1, zmax: 1, xgap: 3, ygap: 3,
    colorscale: [[0, "#ef4444"], [0.5, "#101622"], [1, "#10b981"]], colorbar: { thickness: 10, outlinewidth: 0 },
    text: CR.corr.map((r) => r.map((v) => isNum(v) ? v.toFixed(3) : "")), texttemplate: "%{text}", textfont: { family: "JetBrains Mono", size: 12 },
    customdata: CR.corr.map((r, i) => r.map((v, j) => hover(i, j, `corr ${fmt(v, 3)}`))), hovertemplate: "%{customdata}<extra></extra>" }],
  layout({ margin: { l: 90, r: 10, t: 10, b: 60 }, yaxis: { autorange: "reversed" } }), PCFG);
  const share = CR.same_usd_share;
  Plotly.react("usd", [{ type: "heatmap", z: share.map((r) => r.map((v) => (isNum(v) ? v : null))), x: labs, y: labs, zmin: 0, zmax: 1, xgap: 3, ygap: 3,
    colorscale: [[0, "#101622"], [1, "#f59e0b"]], colorbar: { thickness: 10, outlinewidth: 0, tickformat: ".0%" },
    text: CR.overlap.map((r, i) => r.map((n, j) => i === j ? "" : `${n}` + (isNum(share[i][j]) ? ` · ${(share[i][j] * 100).toFixed(0)}%` : ""))),
    texttemplate: "%{text}", textfont: { family: "JetBrains Mono", size: 11 },
    customdata: CR.overlap.map((r, i) => r.map((n, j) => hover(i, j, `${n} overlapping positions` + (isNum(share[i][j])
      ? `<br>${(share[i][j] * 100).toFixed(0)}% on the same side` : "")))), hovertemplate: "%{customdata}<extra></extra>" }],
  layout({ margin: { l: 90, r: 10, t: 10, b: 60 }, yaxis: { autorange: "reversed" } }), PCFG);
}

// ---- 3 live -------------------------------------------------------------------------------------------------
let LIVE = null;
function connectLive() {
  const ws = new WebSocket(`ws://${location.host}/ws/live`);
  ws.onmessage = (e) => { LIVE = JSON.parse(e.data); renderLive(LIVE); };
  ws.onclose = () => { setPill("OFFLINE", "DASHBOARD OFFLINE"); setTimeout(connectLive, 2000); };
}
function setPill(cls, text) { const p = $("#engine-pill"); p.className = `pill status ${cls}`; p.querySelector("b").textContent = text; }
function limit(label, used, cap, headroomMoney) {
  const share = isNum(used) ? Math.max(0, used) / cap : 0;
  const lvl = share > 0.75 ? "bad" : share > 0.5 ? "warn" : "";
  return h("div", { class: "limit" },
    h("div", { class: "top" }, h("span", {}, label), h("span", { class: `badge ${lvl}` }, isNum(used) ? `${fmt(Math.max(0, used))}% / ${cap}%` : `— / ${cap}%`)),
    h("div", { class: "track" }, h("div", { class: `fill ${lvl}`, style: `width:${Math.min(100, share * 100)}%` })),
    h("div", { class: "foot" }, isNum(used) ? `headroom ${fmt(cap - Math.max(0, used))}%${isNum(headroomMoney) ? ` · ${Math.round(headroomMoney).toLocaleString()} account ccy` : ""}`
      : "no engine snapshot yet"));
}
function renderLive(L) {
  const status = L.status === "RUNNING" ? "LIVE" : L.status;
  setPill(status, status);
  $("#live-status").textContent = status;
  $("#live-status").className = `big ${status === "STOPPED" ? "muted" : "good"}`;
  $("#hb").textContent = L.heartbeat_age_s === null ? "no heartbeat" : `heartbeat ${fmt(L.heartbeat_age_s, 1)} s`;
  const s = L.snapshot || {};
  const money = (v) => isNum(v) ? Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : "—";
  const kv = (pairs) => pairs.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v ?? "—")]);
  $("#live-meta").replaceChildren(...kv([["broker / pid", `${L.broker ?? "—"} / ${L.engine_pid ?? "—"}`], ["gatekeeper", s.state], ["strategy", s.strategy],
    ["equity", money(s.equity)], ["balance", money(s.balance)], ["last tick", s.tick ? `${s.tick.bid} / ${s.tick.ask}` : "—"],
    ["snapshot", L.snapshot_stale ? "stale (engine stopped)" : "live"]]));
  const lim = L.limits || {}, V = RV(), fpD = Number(V.daily_loss_pct) || 0, fpS = Number(V.max_dd_pct) || 0;
  const base = s.baseline, init = s.initial_balance, eqv = s.equity;
  $("#limits-src").textContent = `${RS.preset || "custom rules"} · from the rules panel`;
  $("#limit-bars").replaceChildren(
    fpD ? limit("daily loss", lim.daily_used_pct, fpD, isNum(base) && isNum(eqv) ? eqv - base * (1 - fpD / 100) : null)
      : h("div", { class: "muted small" }, "daily loss limit: off"),
    fpS ? limit(`loss from initial balance · max DD ${V.dd_mode.replace(/_/g, " ")}`, lim.static_used_pct, fpS, isNum(init) && isNum(eqv) ? eqv - init * (1 - fpS / 100) : null)
      : h("div", { class: "muted small" }, "max drawdown limit: off"),
    h("div", { class: "muted small" }, `gatekeeper floors · daily ${fmt(lim.gk_daily_floor)} · overall ${fmt(lim.gk_overall_floor)}`));
  const k = L.locks;
  $("#locks").replaceChildren(...kv([["kill", k.kill_reason ? h("span", { class: "bad" }, k.kill_reason) : h("span", { class: "good" }, "none")],
    ["daily lock", k.daily_locked_today ? h("span", { class: "bad" }, `locked (${k.daily_lock})`) : h("span", { class: "good" }, "none")],
    ["loss streak", `${k.consec ?? 0} / ${s.max_consec ?? 3}`], ["entries", k.paused ? h("span", { class: "warn" }, `PAUSED · ${k.paused}`) : h("span", { class: "good" }, "allowed")]]));
  renderNewsStatus(L.news || {});
  const pos = s.positions || [];
  $("#positions").replaceChildren(pos.length ? table([["ticket", (p) => p.ticket, "num"], ["side", (p) => p.side, "txt"], ["lots", (p) => p.volume, "num"],
    ["open", (p) => p.price_open, "num"], ["SL", (p) => p.sl, "num"], ["TP", (p) => p.tp, "num"], ["P&L", (p) => fmt(p.profit), "num"]], pos) : h("p", { class: "muted" }, "flat"));
  const log = $("#log"), top = String(L.log[0]?.id ?? "none");
  if (log.dataset.top !== top) {
    log.dataset.top = top;
    log.replaceChildren(...(L.log.length ? L.log.map((e) => h("div", {}, `${e.ts.slice(0, 19).replace("T", " ")}  `, h("span", { class: "k" }, e.kind), `  ${e.data}`))
      : [h("div", { class: "muted" }, "journal is empty")]));
  }
}
// ---- co-pilot (alert only: you execute in MT5; the backend never places an order) ------------------------------
const CP = { seen: new Set(), alerts: false, native: localStorage.getItem("msle.native") === "1", last: null };
const usd = (v) => isNum(v) ? `$${Number(v).toFixed(2)}` : "—";
const hm = (s) => { if (!isNum(s)) return "—"; s = Math.max(0, s); const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60); return `${hh}h ${String(mm).padStart(2, "0")}m`; };
const RULE_NAME = { xau_ny_mom: "#1 XAU Mom", eurusd_fade_short: "#4 EUR Fade", noise_area: "NA band+VWAP L/S", nas100_open_mom: "#2 NAS100",
  usdjpy_lon_trend_mom: "#7 JPY Trend", gotobi_postfix_short: "Gotobi 20-pip" };
const BOOK1 = ["eurusd_fade_short", "nas100_open_mom", "usdjpy_lon_trend_mom", "gotobi_postfix_short"];
const zf = (zone, o = {}) => new Intl.DateTimeFormat("en-GB", { timeZone: zone, weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false, ...o });
const IST_F = zf("Asia/Kolkata"), ET_F = zf("America/New_York"), UTC_F = zf("UTC");
const ist = (t) => `${IST_F.format(new Date(t * 1000))} IST`, etz = (t) => `${ET_F.format(new Date(t * 1000))} ET`, utcz = (t) => `${UTC_F.format(new Date(t * 1000))} UTC`;
const secs = (iso) => Date.parse(iso) / 1000;
const CMD = { profile: null, strats: null, news: null, digits: {} };
const digitsOf = (sym) => CMD.digits[sym] ?? 5;
const price = (v, sym) => isNum(v) ? Number(v).toFixed(digitsOf(sym)) : "—";
function meter(label, used, cap, detail) {
  const share = isNum(used) && cap ? Math.max(0, used) / cap : 0, lvl = share > 0.85 ? "bad" : share > 0.6 ? "warn" : "";
  return h("div", { class: "meter" }, h("div", { class: "top" }, h("span", {}, label), h("span", { class: "mono" }, detail)),
    h("div", { class: "track" }, h("div", { class: `fill ${lvl}`, style: `width:${Math.min(100, share * 100)}%` })));
}
function beep(times = 1) {
  try {
    const a = new (window.AudioContext || window.webkitAudioContext)();
    for (let i = 0; i < times; i++) {
      const o = a.createOscillator(), g = a.createGain(), t0 = a.currentTime + i * 0.28;
      o.connect(g); g.connect(a.destination); o.frequency.value = times > 1 ? 660 : 880; g.gain.setValueAtTime(0.18, t0);
      g.gain.exponentialRampToValueAtTime(0.001, t0 + 0.25); o.start(t0); o.stop(t0 + 0.25);
    }
  } catch { /* no audio */ }
}
function notify(key, title, body, urgent = false) {          // once per key: toast + chime + macOS banner
  if (CP.seen.has(key)) return;
  CP.seen.add(key);
  toast(`${title} · ${body}`, urgent ? "err" : "ok");
  if (CP.alerts) beep(urgent ? 3 : 1);
  if (CP.native) api("/api/notify", { method: "POST", body: { title, body } }).catch(() => {});
  else if (CP.alerts && "Notification" in window && Notification.permission === "granted") new Notification(title, { body });
}
$("#cp-alerts").addEventListener("click", async () => {
  CP.alerts = !CP.alerts;
  if (CP.alerts && "Notification" in window && Notification.permission === "default") await Notification.requestPermission();
  $("#cp-alerts").classList.toggle("on", CP.alerts);
  $("#cp-alerts").textContent = CP.alerts ? "Sound on" : "Enable sound";
  if (CP.alerts) beep();
});
function nativeLabel() { $("#cp-native").classList.toggle("on", CP.native); $("#cp-native").textContent = `macOS notifications: ${CP.native ? "on" : "off"}`; }
$("#cp-native").addEventListener("click", async () => {
  CP.native = !CP.native;
  localStorage.setItem("msle.native", CP.native ? "1" : "0");
  nativeLabel();
  if (CP.native) {
    const r = await api("/api/notify", { method: "POST", body: { title: "MSLE Co-Pilot", body: "macOS notifications are on" } }).catch((e) => ({ ok: false, detail: e.message }));
    if (!r.ok) toast(`macOS notification failed: ${r.detail || "unknown"}`, "err");
  }
});
nativeLabel();
async function copy(text, btn) {
  try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; btn.classList.add("done"); }
  catch { toast(`Copy failed: select it by hand: ${text}`, "err"); }
  setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1200);
}
function copyRow(label, value, note) {
  const v = String(value), empty = v === "—";
  return h("div", { class: "cp-row" }, h("span", { class: "lab" }, label), h("b", { class: "mono" }, v),
    h("button", { class: "copy", disabled: empty, "aria-label": `copy ${label}`, onclick: (e) => copy(v, e.currentTarget) }, "Copy"),
    note ? h("small", { class: "muted note" }, note) : null);
}
function dialog(title, fields, okText = "Confirm") {          // native <dialog>; resolves to {k: value} or null
  const dlg = $("#dlg");
  $("#dlg-title").textContent = title;
  $("#dlg-ok").textContent = okText;
  $("#dlg-body").replaceChildren(...fields.map((f) => h("label", {}, h("span", { class: "lab" }, f.label),
    h("input", { name: f.k, type: f.type || "number", step: f.step || "any", value: f.value ?? "", placeholder: f.placeholder || "", required: !!f.required }))));
  dlg.showModal();
  dlg.querySelector("input")?.focus();
  return new Promise((res) => dlg.addEventListener("close", () => {
    if (dlg.returnValue !== "ok") return res(null);
    res(Object.fromEntries(fields.map((f) => { const v = dlg.querySelector(`[name=${f.k}]`).value; return [f.k, f.type === "text" ? v : v === "" ? null : Number(v)]; })));
  }, { once: true }));
}
async function cpPost(path, body, ok) {
  try { const r = await api(path, { method: "POST", body }); toast(`${ok}${isNum(r.pnl) ? ` · P&L ${usd(r.pnl)}${isNum(r.r) ? ` (${fmt(r.r)} R)` : ""}` : ""}`, "ok"); loadCopilot(); }
  catch (e) { toast(`Refused: ${e.message}`, "err"); }
}
async function placeTicket(t) {
  const v = await dialog(`Mark placed · ${t.side > 0 ? "BUY" : "SELL"} ${t.symbol}`, [
    { k: "lots", label: "lots filled", value: fmt(t.lots), step: "0.01", required: true },
    { k: "entry", label: "actual MT5 fill price", value: price(t.entry, t.symbol), required: true },
    { k: "stop", label: "stop loss placed", value: price(t.stop, t.symbol), required: true },
    { k: "spread_pts", label: "live spread (points)", value: isNum(t.spread_pts) ? Math.round(t.spread_pts) : "" },
    { k: "note", label: "note", type: "text", value: "" }], "Accept & Mark Placed");
  if (v) cpPost("/api/copilot/fill", { ticket_id: t.id, ...v, spread_pts: v.spread_pts ?? null }, "Position logged");
}
async function skipTicket(t) {
  const v = await dialog(`Skip / missed · ${RULE_NAME[t.strategy] || t.strategy}`, [{ k: "reason", label: "reason", type: "text", value: "skipped / missed" }], "Skip ticket");
  if (v) cpPost("/api/copilot/skip", { ticket_id: t.id, reason: v.reason || "skipped / missed" }, "Ticket skipped");
}
async function closePosition(f) {
  const v = await dialog(`Close position · ${f.side > 0 ? "BUY" : "SELL"} ${f.symbol} ${fmt(f.lots)}`, [
    { k: "exit", label: "actual MT5 exit price", value: "", required: true },
    { k: "pnl_usd", label: "realized $ P&L from MT5 (blank = computed)", value: "", placeholder: "e.g. -12.40" },
    { k: "note", label: "note", type: "text", value: "" }], "Close Position");
  if (v) cpPost("/api/copilot/close", { ticket_id: f.ticket_id, exit: v.exit, pnl_usd: v.pnl_usd, note: v.note }, "Close logged");
}
function ticketCard(t) {
  const buy = t.side > 0, exit = t.action === "exit", pend = t.status === "pending";
  const head = h("div", { class: "t-head" },
    h("b", { class: buy ? "side-buy" : "side-sell" }, `${exit ? "CLOSE · " : t.action === "flip" ? "FLIP · " : ""}${buy ? "BUY" : "SELL"} ${t.symbol}`),
    h("span", { class: "muted" }, RULE_NAME[t.strategy] || t.strategy),
    h("span", { class: `tag ${pend ? (t.approved ? "ready" : "retired") : "bench"}` }, pend ? (t.approved ? "APPROVED" : "BLOCKED") : t.status.toUpperCase()));
  const act = h("div", { class: "t-act" });
  if (exit) {
    return h("div", { class: `ticket ${t.status} approved` }, head,
      h("div", { class: "cp-rows" }, copyRow("Symbol", t.symbol), copyRow("Close price now", price(t.entry, t.symbol)),
        h("div", { class: "cp-row" }, h("span", { class: "lab" }, "Act by"), h("b", { class: "mono" }, ist(t.act_by_utc)))),
      h("p", { class: "muted small" }, "Close it in MT5, then press Close Position under Open positions."));
  }
  const tp = t.tp_suggest, hard = (t.checks || []).filter((c) => c.hard && !c.ok);
  const live = CP.last?.feed !== "replay";                   // countdowns run on the wall clock: live only
  const rows = h("div", { class: "cp-rows" },
    copyRow("Symbol", t.symbol), copyRow("Side", buy ? "BUY" : "SELL"), copyRow("Lot size", fmt(t.lots)),
    copyRow("Stop loss (hard)", price(t.stop, t.symbol)),
    copyRow("Take profit (suggested)", tp?.price ? price(tp.price, t.symbol) : "—", tp?.note || "daily profit cap off"),
    h("div", { class: "cp-row" }, h("span", { class: "lab" }, "Scheduled exit"), h("b", { class: "mono" }, isNum(t.exit_utc) ? ist(t.exit_utc) : "—"),
      isNum(t.exit_utc) && live ? h("span", { class: "cd", "data-until": t.exit_utc * 1000 }, "…") : null,
      h("small", { class: "muted note" }, isNum(t.exit_utc) ? `${etz(t.exit_utc)} · time exit: close it by hand` : "")));
  const info = h("div", { class: "muted small t-info mono" }, `signal entry ${price(t.entry, t.symbol)} · risk ${usd(t.risk_usd)} (target ${usd(t.target_usd)}) · act by ${ist(t.act_by_utc)} `,
    pend && live ? h("span", { class: "cd", "data-until": t.act_by_utc * 1000 }, "…") : null);
  const warn = [t.news_in_window ? h("div", { class: "alert blocked" }, `⚠ RED-FOLDER NEWS IN THE TRADE WINDOW: ${t.news_in_window}`) : null,
    ...hard.map((c) => h("div", { class: "alert blocked" }, `✗ ${c.name}: ${c.detail}`))];
  const checks = h("details", { class: "drawer" }, h("summary", {}, `All ${(t.checks || []).length} rule checks`), h("div", { class: "checks" },
    ...(t.checks || []).map((c) => h("div", { class: c.ok ? "ok" : c.hard ? "no" : "warn" }, c.name, " ", h("small", {}, c.detail)))));
  if (pend) act.append(h("button", { class: "primary", onclick: () => placeTicket(t) }, "Accept & Mark Placed"),
    h("button", { onclick: () => skipTicket(t) }, "Skip / Missed"));
  const sh = t.shadow, p100 = (x) => isNum(x) ? `${Math.round(x * 100)}%` : "—";
  const badge = sh ? h("div", { class: "shadow-badge", title: "Shadow meta-labeler: logged for research only; never changes lots, stops, checks or approval" },
    isNum(sh.p_win_logreg) ? `Shadow ML [log-only]: p_win=${p100(sh.p_win_logreg)} · E[R]=${sh.expected_r >= 0 ? "+" : ""}${Number(sh.expected_r).toFixed(2)}`
      : `Shadow ML [log-only]: ${sh.note || "not scored"}`) : null;
  return h("div", { class: `ticket ${t.status} ${t.approved ? "approved" : "blocked"}` }, head, ...warn, rows, info, badge, checks, act);
}
function renderFeed(fs) {
  if (!fs) return;
  const p = $("#feed-pill"), cls = fs.mode === "REPLAY" ? "MOCK" : fs.level === "good" ? "LIVE" : fs.level === "bad" ? "OFFLINE" : "WARN";
  p.className = `pill status ${cls}`;
  const last = fs.last_bar_utc ? `${fs.last_bar_utc.slice(11, 16)} UTC` : "no data";
  p.querySelector("b").textContent = fs.mode === "REPLAY" ? `REPLAY · ${fs.last_bar_utc.slice(0, 16).replace("T", " ")}`
    : `LIVE · ${fs.source === "mt5" ? "MT5" : "MT5 export"} · ${last}${fs.stale ? " · STALE" : fs.level === "warn" ? " · closed" : ""}`;
  p.title = `${fs.detail}${fs.folder ? `\n${fs.folder}` : ""}`;
}
function renderFlatten(d) {
  const A = d.account, P = d.profile, box = $("#flatten"), open = Object.keys(d.open || {}).length;
  box.hidden = !A.profit_cap_hit;
  if (!A.profit_cap_hit) return;
  box.className = `flatten ${open ? "" : "done"}`;
  box.textContent = open ? `FLATTEN ALL POSITIONS · daily profit cap ${usd(P.daily_profit_cap_usd)} reached (today ${A.day_pnl >= 0 ? "+" : ""}${usd(A.day_pnl)}) · close all ${open} in MT5 now · no new entries until ${ist(secs(A.reset_utc))}`
    : `Daily profit cap ${usd(P.daily_profit_cap_usd)} reached · done for today · next session after ${ist(secs(A.reset_utc))}`;
  if (open) notify(`cap:${A.reset_utc}`, "FLATTEN ALL POSITIONS", `daily profit cap ${usd(P.daily_profit_cap_usd)} reached: close everything in MT5`, true);
}
function renderCopilot(d) {
  CP.last = d;
  const A = d.account, P = d.profile, now = secs(d.now_utc);
  renderFeed(d.feed_status);
  renderFlatten(d);
  renderWatch(d.watch);
  $("#cp-profile").textContent = `${P.name} · ${A.source === "mt5" ? "MT5 account" : "manual ledger"}`;
  $("#cp-feed").textContent = d.feed === "replay" ? `REPLAY FEED · ${d.now_utc.slice(0, 16).replace("T", " ")} UTC` : `${d.feed === "mt5" ? "MT5" : "MT5 EXPORT"} FEED (read-only)`;
  $("#cp-feed").className = `pill ${d.feed === "replay" ? "status MOCK" : "status LIVE"}`;
  $("#cp-replay").hidden = d.feed !== "replay";
  if (d.replay_utc && document.activeElement !== $("#cp-time")) $("#cp-time").value = d.replay_utc.slice(0, 16);
  const nx = d.news?.next;
  kpis("#cp-stats", [
    { label: "equity", value: A.equity, render: (v) => usd(v), health: "neutral" },
    { label: `today closed · profit cap ${P.daily_profit_cap_usd ? usd(P.daily_profit_cap_usd) : "off"}`, value: A.today_profit, render: (v) => `${v >= 0 ? "+" : ""}${usd(v)}`,
      health: A.profit_cap_hit ? "bad" : A.today_profit >= 0 ? "good" : "warn" },
    { label: `daily floor (${P.daily_loss_base.replace("_", " ")}) · reset ${ist(secs(A.reset_utc))}`, value: A.daily_floor, render: (v) => usd(v), health: health(A.daily_room, 40, 20) },
    { label: `trailing floor · ${P.trailing_dd_pct}% of HWM ${usd(A.hwm)}`, value: A.trail_floor, render: (v) => usd(v), health: health(A.trail_room, 60, 30) },
    { label: `payout progress · target ${usd(A.payout_target)}`, value: (A.payout_progress ?? 0) * 100, render: (v) => pct(v, 0), health: A.payout_eligible ? "good" : "neutral" },
    { label: `best day / total · rule ≤ ${P.consistency_best_day_pct}%`, value: isNum(A.best_day_share) ? A.best_day_share * 100 : "—", render: (v) => pct(v, 1),
      health: !isNum(A.best_day_share) ? "neutral" : A.best_day_share * 100 <= P.consistency_best_day_pct ? "good" : "warn" },
    { label: d.news?.replay ? "news · replay has no historical calendar" : nx ? `next news blackout · ${nx.name}` : "news calendar",
      value: d.news?.replay ? "n/a" : d.news?.blocked ? "BLACKOUT" : nx ? hm(nx.in_s - P.news_blackout_min * 60) : "none", render: (v) => v,
      health: d.news?.blocked ? "bad" : d.news?.replay ? "warn" : "neutral" }]);
  $("#cp-error").replaceChildren(...(P.pause_new_tickets ? [h("div", { class: "alert blocked" }, "⏸ NEW TICKETS PAUSED (master switch, Account & risk profile): every new entry is refused")] : []),
    ...(d.errors || []).map((e) => h("div", { class: "alert" }, e)));
  $("#cp-cap").textContent = `cap ${usd(A.per_asset_cap)} per asset · ${P.asset_reopen_cooldown_min}-min same asset + side window`;
  const open = Object.values(d.open || {});
  const syms = [...new Set(open.map((f) => f.symbol).concat(d.tickets.map((t) => t.symbol)))];
  $("#cp-assets").replaceChildren(...(syms.length ? syms.map((sy) => {
    const a = A.per_asset[sy] || { open_risk_usd: 0, floating_usd: 0 }, loss = Math.max(a.open_risk_usd, -a.floating_usd);
    return meter(sy, loss, A.per_asset_cap, `${usd(loss)} / ${usd(A.per_asset_cap)}`);
  }) : [h("p", { class: "muted" }, "no open risk")]));
  $("#cp-open").replaceChildren(open.length ? h("div", { class: "positions" }, ...open.map((f) => h("div", { class: "pos" },
    h("div", {}, h("b", { class: f.side > 0 ? "side-buy" : "side-sell" }, `${f.side > 0 ? "BUY" : "SELL"} ${f.symbol} ${fmt(f.lots)}`),
      h("span", { class: "muted small" }, ` ${RULE_NAME[f.strategy] || f.strategy}`),
      h("div", { class: "mono small" }, `@ ${price(f.entry, f.symbol)} · SL ${isNum(f.stop) ? price(f.stop, f.symbol) : "none"}${isNum(f.spread_pts) ? ` · spread ${f.spread_pts} pts` : ""}`),
      isNum(f.exit_utc) ? h("div", { class: "small" }, `exit ${ist(f.exit_utc)} `, d.feed !== "replay" ? h("span", { class: "cd", "data-until": f.exit_utc * 1000 }, "…") : null) : null),
    h("button", { onclick: () => closePosition(f) }, "Close Position")))) : h("p", { class: "muted" }, "flat · nothing logged open"));
  $("#cp-now").textContent = `${d.tickets.length} due now · enabled rules only`;
  $("#cp-tickets").replaceChildren(...(d.tickets.length ? d.tickets.map(ticketCard)
    : [h("p", { class: "muted" }, "No signal due right now. Tickets appear here (chime + macOS banner, once enabled) when an enabled rule triggers.")]));
  tick();
  for (const t of d.tickets) if (t.status === "pending" && t.approved)
    notify(`t:${t.id}`, `APPROVED · ${t.side > 0 ? "BUY" : "SELL"} ${t.symbol}`, `${RULE_NAME[t.strategy] || t.strategy} · ${fmt(t.lots)} lot · SL ${price(t.stop, t.symbol)} · act by ${ist(t.act_by_utc)}`);
  for (const f of open) if (isNum(f.exit_utc) && now >= f.exit_utc - 300 && now < f.exit_utc + 900)
    notify(`x:${f.ticket_id}`, `EXIT IN 5 MIN · ${f.symbol}`, `${RULE_NAME[f.strategy] || f.strategy} scheduled exit ${ist(f.exit_utc)}: close it in MT5`, true);
}
async function loadCopilot() {
  try { renderCopilot(await api("/api/copilot")); }
  catch (e) { $("#cp-error").replaceChildren(h("div", { class: "alert blocked" }, `Co-pilot: ${e.message}`)); }
}
$("#cp-go").addEventListener("click", async () => {
  const v = $("#cp-time").value;
  if (!v) return toast("Pick a replay time (UTC, before 2025).", "err");
  try { await api("/api/copilot/replay", { method: "POST", body: { utc: `${v}:00Z` } }); loadCopilot(); }
  catch (e) { toast(`Refused: ${e.message}`, "err"); }
});
$("#cp-reset").addEventListener("click", async () => {
  if (!confirm("Clear the fills and closes logged in REPLAY mode? (The live journal is not touched.)")) return;
  await api("/api/copilot/replay", { method: "POST", body: { reset_ledger: true } }); loadCopilot();
});
setInterval(loadCopilot, 5000);                              // always: alerts must fire on any tab

// ---- watchers ----------------------------------------------------------------------------------------------
function renderWatch(w) {
  if (!w) return;
  const j = w.jpy7, share = Math.min(1, Math.max(0, -j.cum_r / -j.threshold_r));
  $("#jpy7").replaceChildren(h("div", { class: "meter" }, h("div", { class: "top" }, h("span", {}, `#7 JPY Trend · live cumulative R · pause at ${j.threshold_r}R`),
    h("span", { class: `mono ${j.breached ? "bad" : j.cum_r < 0 ? "warn" : "good"}` }, `${j.cum_r >= 0 ? "+" : ""}${fmt(j.cum_r)} R · ${j.trades} trades`)),
  h("div", { class: "track" }, h("div", { class: `fill ${share > 0.75 ? "bad" : share > 0.4 ? "warn" : ""}`, style: `width:${share * 100}%` }))),
  j.enabled === false ? h("p", { class: "muted small" }, "#7 is OFF in config/strategies.json.")
    : j.breached ? h("div", { class: "alert blocked" }, `#7 reached ${fmt(j.cum_r)} R (≤ ${j.threshold_r}R rule). `, h("button", { class: "danger", onclick: pauseJpy7 }, "Pause #7 now"))
      : h("p", { class: "muted small" }, "README rule: switch #7 off if its live net R reaches −8R. Counts logged live closes only (not replay)."));
  const s = w.shadow;
  $("#shadow-count").replaceChildren(meter(`Shadow ML [log-only] · resolved 2027 trades (gate P1)`, s.resolved, s.goal, `${s.resolved} / ${s.goal}`),
    h("p", { class: "muted small" }, `${s.logged} pre-trade records · Gotobi resolved ${s.gotobi_resolved} (log-only, not counted) · never changes a ticket`));
}
async function pauseJpy7() {
  if (!confirm("Switch #7 JPY Trend OFF in config/strategies.json? (No new #7 tickets; an open #7 position stays yours to manage.)")) return;
  const doc = await api("/api/config/strategies");
  doc.strategies.usdjpy_lon_trend_mom.enabled = false;
  try { await api("/api/config/strategies/apply", { method: "PUT", body: { doc, reason: "#7 -8R live rule (Command Center)" } }); toast("#7 JPY Trend switched off", "ok"); loadCC(); loadCopilot(); }
  catch (e) { toast(`Refused: ${e.message}`, "err"); }
}
$("#shadow-run").addEventListener("click", async () => {
  const btn = $("#shadow-run"), out = $("#shadow-out");
  btn.disabled = true;
  try {
    const { job } = await api("/api/shadow/report", { method: "POST" });
    const r = await poll(job, $("#shadow-status"), performance.now());
    out.hidden = false; out.textContent = r.output || "(no output)";
    $("#shadow-status").textContent = `exit code ${r.rc}`;
  } catch (e) { toast(e.message, "err"); }
  btn.disabled = false;
});

// ---- command center panels (validated · atomic · hot: the next co-pilot pass reads them) -------------------------
const ACCT = [["balance", "Balance $"], ["daily_loss_pct", "Daily loss %"], ["daily_loss_base", "Daily loss base", ["day_start", "initial"]],
  ["daily_reset_utc", "Daily reset (UTC, HH:MM)", "time"], ["trailing_dd_pct", "Trailing DD %"], ["dd_mode", "DD mode", ["trailing_closed_intraday"]],
  ["max_risk_per_asset_pct", "Max risk per asset %"], ["per_asset_safety_usd", "Per-asset safety cap $"], ["asset_reopen_cooldown_min", "Re-open cooldown (min)"],
  ["consistency_best_day_pct", "Consistency best day %"], ["daily_profit_cap_usd", "Daily profit cap $ (0 = off)"], ["execution_mode", "Execution mode", "lock"]];
function inp(k, v, kind) {
  if (kind === "lock") return h("span", { class: "locked mono", title: "the only allowed mode: nothing here can place an order" }, `🔒 ${v}`);
  if (Array.isArray(kind)) return h("select", { "data-k": k }, kind.map((o) => h("option", { value: o, selected: o === v }, o.replace(/_/g, " "))));
  if (typeof v === "boolean") return h("input", { type: "checkbox", class: "switch", "data-k": k, checked: v });
  if (typeof v === "number") return h("input", { type: "number", step: "any", "data-k": k, "data-num": "1", value: v });
  return h("input", { type: "text", "data-k": k, value: v ?? "", ...(kind === "time" ? { pattern: "^([01]\\d|2[0-3]):[0-5]\\d$" } : {}) });
}
function readInputs(box, base) {
  const out = structuredClone(base);
  for (const i of box.querySelectorAll("[data-k]")) out[i.dataset.k] = i.type === "checkbox" ? i.checked : i.dataset.num ? Number(i.value) : i.value;
  return out;
}
function dirty(card, on) { card.querySelector(".dirty").hidden = !on; }
for (const id of ["#acct-card", "#strat-card"]) $(id).addEventListener("input", () => dirty($(id), true));
$("#news-settings").addEventListener("input", () => { $("#news-card h3 .dirty").hidden = false; });
async function apply(name, doc, reason) {
  const r = await api(`/api/config/${name}/apply`, { method: "PUT", body: { doc, reason } });
  return r;
}
function renderAccount(p) {
  const main = new Set(ACCT.map((a) => a[0]).concat(["pause_new_tickets"]));
  $("#acct-form").replaceChildren(...ACCT.map(([k, label, kind]) => h("label", {}, h("span", { class: "lab" }, label), inp(k, p[k], kind))));
  $("#acct-more").replaceChildren(...Object.entries(p).filter(([k]) => !main.has(k)).map(([k, v]) => h("label", {}, h("span", { class: "lab" }, k.replace(/_/g, " ")), inp(k, v))));
  $("#pause-switch").checked = p.pause_new_tickets;
  $("#master").classList.toggle("on", p.pause_new_tickets);
  $("#pause-label").textContent = p.pause_new_tickets ? "NEW TICKETS PAUSED" : "New tickets allowed";
}
function symbolsOf(doc) {
  const by = {};
  for (const s of Object.values(doc.strategies)) by[s.symbol] ||= s;
  return Object.entries(by).sort();
}
function renderBroker(doc) {
  const rows = symbolsOf(doc);
  const cell = (sym, k, v, step) => h("input", { type: "number", step, "data-sym": sym, "data-b": k, value: v, "aria-label": `${sym} ${k}` });
  $("#broker-table").replaceChildren(table([["symbol", (r) => r[0], "txt"], ["contract", (r) => cell(r[0], "contract_size", r[1].contract_size, "any")],
    ["min lot", (r) => cell(r[0], "min_lot", r[1].min_lot, "0.01")], ["lot step", (r) => cell(r[0], "lot_step", r[1].lot_step, "0.01")],
    ["digits", (r) => cell(r[0], "digits", Math.round(-Math.log10(r[1].point)), "1")]], rows));
}
function readBroker(doc) {
  const out = structuredClone(doc);
  for (const i of $$("#broker-table [data-b]")) for (const s of Object.values(out.strategies)) if (s.symbol === i.dataset.sym) {
    if (i.dataset.b === "digits") s.point = Number((10 ** -Number(i.value)).toPrecision(6)); else s[i.dataset.b] = Number(i.value);
  }
  return out;
}
function renderStrats(doc) {
  const rows = Object.entries(doc.strategies).sort((a, b) => (BOOK1.includes(b[0]) - BOOK1.includes(a[0])) || a[0].localeCompare(b[0]));
  const stop = (k, s) => k === "gotobi_postfix_short" ? h("span", { class: "locked", title: "GOTOBI_STOP_PIPS in msle.strategies.atr_rules: the visible broker stop the research tested" }, "🔒 20 pips hard")
    : k === "noise_area" ? `${s.catastrophe_stop_r}R catastr.` : `${s.stop_atr_mult}× ATR`;
  const spread = (k, s) => s.max_spread_pips !== null && s.max_spread_pips !== undefined
    ? h("span", { class: "unit" }, h("input", { type: "number", step: "0.1", "data-s": k, "data-k": "max_spread_pips", value: s.max_spread_pips, "aria-label": `${k} max spread pips` }), "pips")
    : h("span", { class: "unit" }, h("input", { type: "number", step: "1", "data-s": k, "data-k": "max_spread_pts", value: s.max_spread_pts, "aria-label": `${k} max spread points` }), "pts");
  $("#strat-table").replaceChildren(table([
    ["on", ([k, s]) => h("input", { type: "checkbox", class: "switch", "data-s": k, "data-k": "enabled", checked: s.enabled, "aria-label": `${k} enabled` })],
    ["rule", ([k, s]) => h("span", {}, h("b", {}, RULE_NAME[k] || k), " ", BOOK1.includes(k) ? h("span", { class: "tag ready" }, "BOOK 1")
      : s.enabled ? h("span", { class: "tag waiting", title: "enabled, but not part of the Book 1 live config" }, "NOT BOOK 1") : null), "txt"],
    ["symbol", ([k, s]) => h("input", { type: "text", "data-s": k, "data-k": "symbol", value: s.symbol, class: "sym", "aria-label": `${k} symbol` })],
    ["risk %", ([k, s]) => h("input", { type: "number", step: "0.05", min: "0.05", max: "1", "data-s": k, "data-k": "risk_pct", value: s.risk_pct, "aria-label": `${k} risk` })],
    ["max spread", ([k, s]) => spread(k, s)], ["stop", ([k, s]) => stop(k, s), "txt"]], rows));
}
function readStrats(doc) {
  const out = structuredClone(doc);
  for (const i of $$("#strat-table [data-s]")) out.strategies[i.dataset.s][i.dataset.k] = i.type === "checkbox" ? i.checked : i.type === "number" ? Number(i.value) : i.value.trim();
  return out;
}
function renderNewsPanel(n) {
  const st = n.status, m = st.meta || {}, cal = n.calendar, now = Date.now();
  const when = (iso) => iso ? h("span", {}, `${utcz(secs(iso))} · ${ist(secs(iso))} `, h("span", { class: "cd", "data-until": Date.parse(iso) }, "…")) : "—";
  const ago = (iso) => iso ? `${utcz(secs(iso))} · ${ist(secs(iso))}` : "never";
  $("#news-kv").replaceChildren(...[["covered week", m.week || cal.week || "—"], ["last sync", ago(m.last_success_utc)],
    ["next auto-sync", when(st.next_auto_utc)], ["cooldown", st.cooldown_s > 0 ? h("span", { class: "cd", "data-until": now + st.cooldown_s * 1000 }, "…") : "none (a sync is allowed now)"],
    ["red-folder (FF)", `${m.ff_events ?? "—"} events · merged total ${cal.events.length}`], ["valid through", ago(cal.valid_through)],
    ["warnings", (cal.warnings || []).length ? h("span", { class: "warn" }, cal.warnings.map((w) => w.text || w).join(" · ")) : "none"]]
    .flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
  const bef = (cal.minutes_before ?? 5) * 60e3, aft = (cal.minutes_after ?? 5) * 60e3;
  const up = cal.events.map((e) => ({ ...e, t: Date.parse(e.utc) })).filter((e) => e.t + aft > now).sort((a, b) => a.t - b.t).slice(0, 12);
  $("#news-blocks").replaceChildren(up.length ? table([["ET", (e) => etz(e.t / 1000), "txt"], ["IST", (e) => ist(e.t / 1000), "txt"],
    ["event", (e) => h("span", { class: "ev-name", title: e.name }, e.name), "txt"], ["blocks", (e) => (e.symbols || ["*"]).map((s) => s === "*" ? "all" : s).join(", "), "txt"],
    ["src", (e) => e.source === "manual" ? "manual" : "FF", "txt"],
    ["in", (e) => e.t - bef <= now ? h("span", { class: "tag retired" }, "ACTIVE") : h("span", { class: "cd", "data-until": e.t - bef }, "…")]], up)
    : h("p", { class: "muted" }, "No upcoming blocks in the cached calendar."));
  const s = n.settings, curs = [...new Set(["USD", "EUR", "JPY", ...s.currencies])];
  $("#news-settings").replaceChildren(h("label", {}, h("span", { class: "lab" }, "blackout before (min)"), h("input", { type: "number", min: "0", max: "120", step: "1", id: "ns-pre", value: s.pre_minutes })),
    h("label", {}, h("span", { class: "lab" }, "blackout after (min)"), h("input", { type: "number", min: "0", max: "120", step: "1", id: "ns-post", value: s.post_minutes })),
    h("label", {}, h("span", { class: "lab" }, "tracked currencies"), h("span", { class: "row" }, ...curs.map((c) => h("label", { class: "chk" },
      h("input", { type: "checkbox", "data-cur": c, checked: s.currencies.includes(c) }), c)))));
  const man = n.manual.events || [];
  $("#manual-list").replaceChildren(man.length ? table([["ET", (e) => etz(secs(e.utc)), "txt"], ["IST", (e) => ist(secs(e.utc)), "txt"],
    ["event", (e) => h("span", { class: "ev-name", title: e.name }, e.name), "txt"], ["blocks", (e) => (e.symbols || ["*"]).map((x) => x === "*" ? "all" : x).join(", "), "txt"],
    ["", (e) => h("button", { class: "danger small-btn", onclick: () => delManual(e) }, "Delete")]], man) : h("p", { class: "muted" }, "none"));
}
function zonedToUtc(d, t, zone) {                            // wall time in `zone` -> ISO UTC ...Z
  const [Y, M, D] = d.split("-").map(Number), [hh, mm] = t.split(":").map(Number), want = Date.UTC(Y, M - 1, D, hh, mm);
  const f = new Intl.DateTimeFormat("en-US", { timeZone: zone, hourCycle: "h23", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
  let u = want;
  for (let i = 0; i < 3; i++) {
    const p = Object.fromEntries(f.formatToParts(new Date(u)).map((x) => [x.type, x.value]));
    u += want - Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour, +p.minute);
  }
  return new Date(u).toISOString().replace(".000Z", "Z");
}
async function saveManual(events, msg) {
  try {
    const r = await apply("news_manual", { ...CMD.news.manual, events }, "Command Center: manual news");
    toast(r.remerge_error ? `Saved, but the re-merge failed: ${r.remerge_error}` : `${msg} · calendar re-merged (${r.remerged?.events ?? "?"} events), no network fetch`, r.remerge_error ? "err" : "ok");
    loadCC(); loadCopilot();
  } catch (e) { toast(`Refused: ${e.message}`, "err"); }
}
function delManual(e) {
  if (!confirm(`Delete the manual block "${e.name}" (${e.utc})?`)) return;
  saveManual(CMD.news.manual.events.filter((x) => x !== e), "Manual block deleted");
}
$("#man-add").addEventListener("click", () => {
  const d = $("#man-date").value, t = $("#man-time").value, name = $("#man-name").value.trim();
  if (!d || !t || !name) return toast("Date, time and a name are required.", "err");
  const ev = { utc: zonedToUtc(d, t, $("#man-tz").value), name, symbols: [$("#man-sym").value] };
  saveManual([...(CMD.news.manual.events || []), ev].sort((a, b) => a.utc.localeCompare(b.utc)), `Manual block added (${ev.utc})`);
});
$("#news-settings-save").addEventListener("click", async () => {
  const s = { ...CMD.news.settings, pre_minutes: Number($("#ns-pre").value), post_minutes: Number($("#ns-post").value),
    currencies: $$("#news-settings [data-cur]").filter((x) => x.checked).map((x) => x.dataset.cur) };
  try {
    const r = await apply("news_sync", s, "Command Center: news settings");
    toast(r.remerge_error ? `Saved, re-merge failed: ${r.remerge_error}` : `News settings saved · calendar re-merged (a newly added currency appears after the next sync)`, r.remerge_error ? "err" : "ok");
    $("#news-card h3 .dirty").hidden = true; loadCC(); loadCopilot();
  } catch (e) { toast(`Refused: ${e.message}`, "err"); }
});
$("#btn-news-sync").addEventListener("click", async () => {
  try { const r = await api("/api/news/sync", { method: "POST" }); toast(r.message, "ok"); loadCC(); loadCopilot(); }
  catch (e) { toast(e.message, "err"); }
});
$("#pause-switch").addEventListener("change", async (e) => {
  const on = e.target.checked;
  if (!confirm(on ? "PAUSE every new ticket now? (saved to disk; open positions stay yours in MT5)" : "Allow new tickets again?")) { e.target.checked = !on; return; }
  try {
    const cur = await api("/api/config/account_profile");
    await apply("account_profile", { ...cur, pause_new_tickets: on }, on ? "Command Center: PAUSE new tickets" : "Command Center: resume new tickets");
    toast(on ? "New tickets PAUSED (persisted)" : "New tickets allowed", on ? "err" : "ok");
    loadCC(); loadCopilot();
  } catch (err) { e.target.checked = !on; toast(`Refused: ${err.message}`, "err"); }
});
$("#acct-save").addEventListener("click", async () => {
  try {
    const prof = readInputs($("#acct-card"), CMD.profile), msgs = [];
    prof.pause_new_tickets = CMD.profile.pause_new_tickets;              // only the master switch changes it
    const r1 = await apply("account_profile", prof, "Command Center: account & risk");
    msgs.push(r1.changed ? "account profile saved" : "account profile unchanged");
    const s = readBroker(CMD.strats);
    if (JSON.stringify(s) !== JSON.stringify(CMD.strats)) { await apply("strategies", s, "Command Center: broker symbols"); msgs.push("broker symbols saved"); }
    toast(`${msgs.join(" · ")} · live now`, "ok"); dirty($("#acct-card"), false); loadCC(); loadCopilot();
  } catch (e) { toast(`Refused: ${e.message}`, "err"); }
});
$("#strat-save").addEventListener("click", async () => {
  try {
    const r = await apply("strategies", readStrats(CMD.strats), "Command Center: strategies");
    toast(r.changed ? "Strategies saved · the next scan uses them" : "Strategies unchanged", "ok"); dirty($("#strat-card"), false); loadCC(); loadCopilot();
  } catch (e) { toast(`Refused: ${e.message}`, "err"); }
});
async function loadCC() {
  try {
    const [p, s, n] = await Promise.all([api("/api/config/account_profile"), api("/api/config/strategies"), api("/api/news")]);
    CMD.profile = p; CMD.strats = s; CMD.news = n;
    for (const x of Object.values(s.strategies)) CMD.digits[x.symbol] = Math.round(-Math.log10(x.point));
    if ($("#acct-card .dirty").hidden) { renderAccount(p); renderBroker(s); }
    else renderAccount({ ...readInputs($("#acct-card"), p), pause_new_tickets: p.pause_new_tickets });
    if ($("#strat-card .dirty").hidden) renderStrats(s);
    const keepSettings = !$("#news-card h3 .dirty").hidden && $("#ns-pre");
    const pre = keepSettings && [$("#ns-pre").value, $("#ns-post").value, $$("#news-settings [data-cur]").map((x) => x.checked)];
    renderNewsPanel(n);
    if (pre) { $("#ns-pre").value = pre[0]; $("#ns-post").value = pre[1]; $$("#news-settings [data-cur]").forEach((x, i) => { x.checked = pre[2][i]; }); }
    const syms = [...new Set(Object.values(s.strategies).map((x) => x.symbol))].sort();
    if ($("#man-sym").options.length !== syms.length + 1) $("#man-sym").replaceChildren(h("option", { value: "*" }, "all symbols"), ...syms.map((x) => h("option", { value: x }, x)));
    tick();
  } catch (e) { toast(`Command Center: ${e.message}`, "err"); }
}
setInterval(() => { if ($("#tab-cc").classList.contains("active")) loadCC(); }, 30000);

function renderNewsSync(n) {
  const m = n.sync?.meta || {}, cd = n.sync?.cooldown_s || 0;
  const last = m.last_success_utc ? `last sync ${m.last_success_utc.slice(0, 16).replace("T", " ")} UTC · FF week ${m.week} · ${m.ff_events} red-folder events` : "never synced";
  const err = m.last_result === "error" ? ` · last attempt failed: ${m.last_error}` : "";
  $("#news-sync").textContent = `${last}${err}${cd > 0 ? ` · next request in ${Math.ceil(cd / 60)} min` : ""}`;
}
function renderNewsStatus(n) {
  renderNewsSync(n);
  const box = $("#news-alert"), key = JSON.stringify([n.error, n.blocked, n.valid_until, n.warnings]);
  if (box.dataset.k === key) return;                       // keep the pulse animation running between 1 s pushes
  box.dataset.k = key;
  if (n.error) return box.replaceChildren(h("div", { class: "alert blocked" }, n.error));
  const expired = n.blocked && n.blocked.startsWith("news calendar expired");
  const through = (n.valid_through || n.valid_until || "").slice(0, 16).replace("T", " ");
  box.replaceChildren(expired ? h("div", { class: "alert blocked" }, `⚠ Calendar expired (valid through ${through} UTC): every new entry is refused until the ForexFactory sync succeeds.`)
    : n.blocked ? h("div", { class: "alert blocked" }, n.blocked) : h("div", { class: "alert ok" }, `Clear · calendar valid through ${through} UTC`),
    ...(n.warnings || []).map((w) => h("div", { class: "alert" }, `⚠ ${w}`)));
}
async function control(path, body, okMsg) {
  try { const r = await api(path, { method: "POST", body }); toast(r.message || `${okMsg} · ${r.via ?? ""}`, "ok"); }
  catch (e) { toast(e.message, "err"); }
}
const ask = (q) => { const v = prompt(q); return v && v.trim().length >= 3 ? v.trim() : null; };
$("#btn-pause").addEventListener("click", () => { const r = ask("Pause new entries (open positions keep SL/TP). Reason:"); if (r) control("/api/control/pause", { paused: true, reason: r }, "Entries paused"); });
$("#btn-resume").addEventListener("click", () => { const r = ask("Resume new entries. Reason:"); if (r) control("/api/control/pause", { paused: false, reason: r }, "Entries resumed"); });
$("#btn-kill").addEventListener("click", () => {
  const c = prompt("KILL closes every position and blocks all trading until a manual reset with the engine stopped.\nType KILL to confirm:");
  if (c !== "KILL") return toast("Kill not confirmed.");
  const r = ask("Kill reason:"); if (r) control("/api/control/kill", { confirm: "KILL", reason: r }, "Killed");
});
for (const [id, what] of [["#btn-reset-kill", "kill"], ["#btn-reset-lock", "daily-lock"]]) {
  $(id).addEventListener("click", () => {
    if (prompt(`Reset ${what}? Same as python -m msle.cli reset-${what}: refused while the engine heartbeat is fresh.\nType reset to confirm:`) !== "reset") return toast("Reset not confirmed.");
    const r = ask("Reason (journaled):"); if (r) control("/api/control/reset", { what, confirm: "reset", reason: r }, "Reset");
  });
}
// engine config (risk limits) + change history
async function loadConfig() {
  try {
    const [risk, audit] = await Promise.all([api("/api/config/risk_limits"), api("/api/config_audit")]);
    $$("#risk-form input").forEach((i) => { i.value = risk[i.name]; });
    $("#audit").replaceChildren(...(audit.length ? audit.map((a) => h("div", {}, `${a.ts}  ${a.file}  ${a.user}${a.reason ? `  (${a.reason})` : ""}\n${a.diff}`))
      : [h("div", { class: "muted" }, "no changes yet")]));
  } catch (e) { toast(e.message, "err"); }
}
async function saveConfig(name, doc) {
  try {
    const reason = prompt("Reason for this change (audit log):") ?? "";
    const r = await api(`/api/config/${name}`, { method: "PUT", body: { doc, reason } });
    toast(r.changed ? `Saved ${name}\n${r.diff}` : `${name}: no change`, "ok");
    loadConfig(); loadCC();
  } catch (e) { toast(`Refused: ${e.message}`, "err"); }
}
$("#save-risk").addEventListener("click", () => saveConfig("risk_limits", Object.fromEntries($$("#risk-form input").map((i) => [i.name, Number(i.value)]))));

// ---- 4 data ---------------------------------------------------------------------------------------------------
const REFRESH_S = 5;
let nextRefresh = REFRESH_S;
async function loadIngest() {
  nextRefresh = REFRESH_S;
  try {
    const d = await api("/api/ingest");
    const inv = d.inventory, open = inv.filter((r) => !r.sealed);
    const bySym = {};
    open.forEach((r) => (bySym[r.symbol] ||= new Set()).add(r.year));
    const ready = Object.values(bySym).filter((ys) => [2020, 2021, 2022, 2023, 2024].every((y) => ys.has(y))).length;
    kpis("#data-strip", [
      { label: "symbols ready · 2020–2024", value: ready, render: (v) => String(Math.round(v)), health: ready ? "good" : "warn" },
      { label: "active downloads", value: d.logs.filter((l) => l.active).length, render: (v) => String(Math.round(v)), health: "neutral" },
      { label: "total M1 bars · open years", value: open.reduce((a, r) => a + (r.rows || 0), 0), render: (v) => Math.round(v).toLocaleString(), health: "neutral" },
      { label: "sealed holdout files", value: inv.filter((r) => r.sealed).length, render: (v) => String(Math.round(v)), health: "bad" }]);
    $("#ingest").replaceChildren(table([["log", (l) => h("span", { title: l.log }, l.log.replace(/^ingest_?|\.log$/g, "") || "ingest"), "txt"], ["symbol", (l) => l.symbol ?? "—", "txt"],
      ["status", (l) => l.finished ? h("span", { class: "badge done" }, "finished") : l.active ? h("span", { class: "badge dl" }, "downloading") : h("span", { class: "badge idle" }, "idle"), "txt"],
      ["progress", (l) => {
        const tot = l.files_expected, p = tot ? Math.min(1, l.ok / tot) : (l.finished ? 1 : 0);
        return h("div", { class: "dlbar" }, h("div", { class: "track" }, h("div", { class: `fill ${l.active ? "active" : l.finished ? "done" : ""}`, style: `width:${p * 100}%` })),
          h("small", { class: "muted" }, tot ? `${(p * 100).toFixed(1)}% — ${l.ok.toLocaleString()} / ${tot.toLocaleString()} files` : l.finished ? "complete" : "—"));
      }],
      ["days", (l) => l.days_total ? `${l.days_done} / ${l.days_total}` : "—", "num"], ["current date", (l) => l.current_date ?? "—"],
      ["ok latency", (l) => isNum(l.recent_ok_latency_s) ? `${fmt(l.recent_ok_latency_s, 1)} s` : "—", "num"],
      ["retries · 503 / 429", (l) => `${l.retries} · ${l.http_503} / ${l.http_429}`, "num"], ["files/min", (l) => fmt(l.files_per_min, 1), "num"],
      ["ETA", (l) => isNum(l.eta_h) ? `${fmt(l.eta_h, 1)} h` : (l.active ? "measuring…" : "—"), "num"],
      ["last write", (l) => `${fmt(l.last_write_age_s / 60, 1)} min`, "num"]], d.logs));
    $("#raw").replaceChildren(table([["symbol", (r) => r[0], "txt"], ["cached .bi5", (r) => r[1].toLocaleString(), "num"]], Object.entries(d.raw_cached)));
    $("#inventory").replaceChildren(table([["symbol", (r) => r.symbol, "txt"], ["year", (r) => r.year, "num"],
      ["kind", (r) => r.sealed ? h("span", { class: "badge sealed" }, "SEALED") : h("span", { class: `badge ${r.kind === "BID+ASK" ? "ba" : "bo"}` }, r.kind), "txt"],
      ["rows", (r) => r.sealed ? "not opened" : r.rows.toLocaleString(), "num"], ["size MB", (r) => fmt(r.size_mb, 1), "num"], ["file", (r) => r.file, "txt"]], inv));
  } catch (e) { toast(e.message, "err"); }
}
setInterval(() => {
  if (!$("#tab-data").classList.contains("active")) return;
  nextRefresh -= 1;
  const r = $("#refresh");
  r.querySelector("span").textContent = `next refresh in ${Math.max(0, nextRefresh)}s`;
  r.querySelector("i").style.setProperty("--r", Math.max(0, nextRefresh) / REFRESH_S);
  if (nextRefresh <= 0) loadIngest();
}, 1000);

// ---- boot ------------------------------------------------------------------------------------------------------
$$(".tab").forEach((t) => [...t.querySelectorAll(".card, .kpis")].forEach((c, i) => {
  c.classList.add("reveal"); c.style.setProperty("--i", i);
  c.addEventListener("animationend", (e) => { if (e.target === c) c.classList.remove("reveal"); }, { once: true });   // let :hover transform work afterwards
}));
initRules();
kpis("#stats", ["trades / yr", "total return", "annual Sharpe", "continuous MDD", dayGauge(0)[0].label, `MC MDD95 · gate ${gate().mdd}%`, `risk of ruin · −${gate().ruin}%`, "Sharpe p5", "promotion gate"]
  .map((label) => ({ label, value: "—" })));
loadBacktestRegistry();
$("#stats").classList.add("skeleton");
moveInk();
connectLive();
loadCC();
loadCopilot();
loadStrategies().then(() => { if (chosen().length) $("#run").click(); else $("#stats").classList.remove("skeleton"); })
  .catch((e) => toast(e.message, "err"));
