"""Build the interactive results explorer: one self-contained HTML file.

The sweep data is inlined, so the page works from a file:// path and from
GitHub Pages with no server, no build step and no third-party script.

  python scripts/make_explorer.py
  python scripts/make_explorer.py --data admin/hackathons/explorer_data.json \
                                  --out  public/index.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CLASSES = ["AnnualCrop", "Forest", "Herbaceous", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

# Blue vs grey: the two recovery methods differ in both hue and lightness, each series is
# direct-labelled, and the lines differ in dash pattern, so identity never rests on colour
# alone. The dark palette is chosen against the dark surface, not flipped from the light one.
TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>edge-ai-toolkit — compression results explorer</title>
<style>
  :root {
    --bg:      #f5f6f7;
    --surface: #ffffff;
    --ink:     #15171a;
    --muted:   #646a71;
    --faint:   #8b9199;
    --line:    #e3e5e9;
    --grid:    #eaecef;
    --panel:   #eff0f3;
    --ours:    #0072b2;
    --base:    #767676;
    --shadow:  0 1px 2px rgba(16,18,22,.05), 0 8px 24px -12px rgba(16,18,22,.16);
    --thumb:   0 1px 3px rgba(16,18,22,.25);
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg:      #0e1013;
      --surface: #15181c;
      --ink:     #e8eaec;
      --muted:   #99a0a8;
      --faint:   #79808a;
      --line:    #252a30;
      --grid:    #21252a;
      --panel:   #1d2126;
      --ours:    #56a9e8;
      --base:    #8f959d;
      --shadow:  0 1px 2px rgba(0,0,0,.5), 0 10px 28px -14px rgba(0,0,0,.8);
      --thumb:   0 1px 3px rgba(0,0,0,.6);
    }
  }
  * { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    margin: 0; padding: 40px 24px 64px; background: var(--bg); color: var(--ink);
    font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto,
          "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1080px; margin: 0 auto; }

  /* ---- header ---------------------------------------------------------- */
  h1 { margin: 0; font-size: 30px; font-weight: 660; letter-spacing: -.025em; line-height: 1.18; }
  h1 .thin { color: var(--muted); font-weight: 420; letter-spacing: -.015em; }
  .lede { margin: 12px 0 0; max-width: 70ch; color: var(--muted); font-size: 15px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 20px 0 4px; }
  .badge { font-size: 12.5px; font-weight: 520; padding: 4px 11px; border-radius: 999px;
           border: 1px solid var(--line); background: var(--surface); color: var(--muted);
           font-variant-numeric: tabular-nums; white-space: nowrap; }
  .badge.mark { border-color: var(--ours); color: var(--ours); font-weight: 600; }

  /* ---- toolbar --------------------------------------------------------- */
  .toolbar { position: sticky; top: 12px; z-index: 20; display: flex; flex-wrap: wrap;
             gap: 14px 28px; align-items: center; margin: 26px 0 0;
             background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
             padding: 13px 18px; box-shadow: var(--shadow); }
  .ctl { display: flex; align-items: center; gap: 11px; }
  .ctl > label { font-size: 11.5px; font-weight: 600; letter-spacing: .07em;
                 text-transform: uppercase; color: var(--faint); }
  .readout { font-size: 13.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .readout b { font-weight: 640; color: var(--ink); }

  .seg { display: inline-flex; gap: 3px; padding: 3px; background: var(--panel);
         border-radius: 10px; }
  .seg button { border: 0; background: transparent; color: var(--muted); font: inherit;
                font-size: 13px; font-weight: 560; padding: 5px 13px; border-radius: 7px;
                cursor: pointer; transition: color .12s, background .12s; }
  .seg button:hover { color: var(--ink); }
  .seg button[aria-pressed="true"] { background: var(--surface); color: var(--ink);
                                     box-shadow: var(--thumb); }

  input[type=range] { -webkit-appearance: none; appearance: none; width: 208px; height: 20px;
                      background: transparent; cursor: pointer; }
  input[type=range]::-webkit-slider-runnable-track { height: 5px; border-radius: 3px;
                                                     background: var(--panel); }
  input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 16px; height: 16px;
      margin-top: -5.5px; border-radius: 50%; background: var(--surface);
      border: 2px solid var(--ours); box-shadow: var(--thumb); }
  input[type=range]::-moz-range-track { height: 5px; border-radius: 3px; background: var(--panel); }
  input[type=range]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%;
      background: var(--surface); border: 2px solid var(--ours); box-shadow: var(--thumb); }

  select { -webkit-appearance: none; appearance: none; font: inherit; font-size: 13px;
           padding: 6px 30px 6px 11px; border: 1px solid var(--line); border-radius: 8px;
           background-color: var(--surface); color: var(--ink); cursor: pointer;
           background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'><path d='M1 1l4 4 4-4' fill='none' stroke='%23878d95' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/></svg>");
           background-repeat: no-repeat; background-position: right 10px center; }
  select:hover { border-color: var(--faint); }
  :focus-visible { outline: 2px solid var(--ours); outline-offset: 2px; border-radius: 6px; }

  .notice { margin: 14px 0 0; font-size: 13px; color: var(--muted);
            border-left: 2px solid var(--ours); padding-left: 11px; }
  .notice[hidden] { display: none; }

  /* ---- sections -------------------------------------------------------- */
  .sec { margin: 30px 0 0; }
  h2 { margin: 0 0 4px; font-size: 15.5px; font-weight: 640; letter-spacing: -.01em; }
  .hint { margin: 0 0 16px; font-size: 13px; color: var(--muted); max-width: 78ch; }
  .hint .inline { display: inline-flex; align-items: center; gap: 7px; margin-left: 6px;
                  vertical-align: middle; }
  .card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
          padding: 20px 22px 18px; box-shadow: var(--shadow); }

  /* six tiles: 6 / 3 / 2 columns, never a ragged last row with a bare gap showing */
  .stats { display: grid; grid-template-columns: repeat(6, 1fr); gap: 1px;
           background: var(--line); border: 1px solid var(--line); border-radius: 14px;
           overflow: hidden; box-shadow: var(--shadow); }
  @media (max-width: 1040px) { .stats { grid-template-columns: repeat(3, 1fr); } }
  @media (max-width: 560px)  { .stats { grid-template-columns: repeat(2, 1fr); } }
  .stat { background: var(--surface); padding: 15px 17px 16px; }
  .stat .k { font-size: 11px; font-weight: 600; letter-spacing: .07em; text-transform: uppercase;
             color: var(--faint); }
  .stat .v { font-size: 25px; font-weight: 650; letter-spacing: -.025em; margin-top: 7px;
             font-variant-numeric: tabular-nums; }
  .stat .d { font-size: 12.5px; color: var(--muted); margin-top: 3px;
             font-variant-numeric: tabular-nums; }

  /* ---- plots ----------------------------------------------------------- */
  .plot { position: relative; }
  svg { display: block; width: 100%; height: auto; overflow: visible; }
  .ax { stroke: var(--line); stroke-width: 1; }
  .gl { stroke: var(--grid); stroke-width: 1; stroke-dasharray: 3 4; }
  .tk { fill: var(--faint); font-size: 12px; }
  .axlab { fill: var(--muted); font-size: 12.5px; }
  .serieslab { font-size: 13px; font-weight: 620; }
  .dot { cursor: pointer; }
  .tip { position: absolute; pointer-events: none; z-index: 5; transform: translate(-50%, -100%);
         background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
         padding: 8px 12px; font-size: 12.5px; line-height: 1.5; white-space: nowrap;
         box-shadow: var(--shadow); font-variant-numeric: tabular-nums; }
  .tip[hidden] { display: none; }
  .tip b { font-weight: 640; }
  .tip .mu { color: var(--muted); }

  /* ---- table ----------------------------------------------------------- */
  .tablewrap { overflow-x: auto; margin: 0 -22px -18px; padding: 0 22px 2px; }
  table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
  th, td { text-align: right; padding: 8px 10px; border-bottom: 1px solid var(--line);
           font-variant-numeric: tabular-nums; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; padding-left: 0; }
  th:last-child, td:last-child { padding-right: 0; }
  th { color: var(--faint); font-weight: 600; font-size: 11px; letter-spacing: .07em;
       text-transform: uppercase; position: sticky; top: 0; background: var(--surface); }
  tbody tr:hover td { background: var(--panel); }
  tbody tr:last-child td { border-bottom: 0; }

  /* ---- footer ---------------------------------------------------------- */
  .foot { margin-top: 36px; padding-top: 24px; border-top: 1px solid var(--line);
          display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
          gap: 22px 34px; }
  .foot h3 { margin: 0 0 7px; font-size: 11px; font-weight: 600; letter-spacing: .07em;
             text-transform: uppercase; color: var(--faint); }
  .foot p { margin: 0; font-size: 12.5px; line-height: 1.6; color: var(--muted); }
  .foot code { font-size: 12px; background: var(--panel); padding: 1px 5px; border-radius: 4px; }
  a { color: var(--ours); text-underline-offset: 2px; }

  @media (max-width: 760px) {
    body { padding: 28px 16px 48px; }
    h1 { font-size: 24px; }
    .toolbar { position: static; }
    input[type=range] { width: 100%; }
    .ctl { width: 100%; }
  }
</style>
</head>
<body>
<div class="wrap">

  <header>
    <h1>edge-ai-toolkit <span class="thin">— compression results explorer</span></h1>
    <p class="lede">
      EuroSAT 10-class land cover, MobileNetV2. Every point is a measured run, not an
      interpolation. Move the slider to pick a pruning ratio and read what it costs.
    </p>
    <div class="badges">
      <span class="badge mark">8.94× faster on Qualcomm QCS6490</span>
      <span class="badge">14.07× smaller</span>
      <span class="badge">98.04% of baseline accuracy</span>
      <span class="badge">bit-exact on QNX 8.0</span>
    </div>
  </header>

  <div class="toolbar">
    <div class="ctl">
      <label for="prune">Pruning</label>
      <input type="range" id="prune" min="0" max="70" step="10" value="60">
      <span class="readout"><b id="pruneVal">60%</b> of channels removed</span>
    </div>
    <div class="ctl">
      <label>Precision</label>
      <span class="seg" id="prec">
        <button data-v="fp32" aria-pressed="false">FP32</button>
        <button data-v="int8" aria-pressed="true">INT8</button>
      </span>
    </div>
    <div class="ctl">
      <label>Recovery</label>
      <span class="seg" id="recov">
        <button data-v="hard" aria-pressed="false">Hard labels</button>
        <button data-v="kd" aria-pressed="true">Distilled</button>
      </span>
    </div>
  </div>
  <p class="notice" id="availability" hidden></p>

  <section class="sec">
    <h2>Selected configuration, against the uncompressed baseline</h2>
    <p class="hint" id="selLabel"></p>
    <div class="stats" id="tiles"></div>
  </section>

  <section class="sec">
    <div class="card">
      <h2>The trade-off curve</h2>
      <p class="hint">
        Accuracy against cost across the whole sweep. The filled marker is your current
        selection.
        <span class="inline">
          <label for="xmetric">Horizontal axis</label>
          <select id="xmetric">
            <option value="size_bytes">model size</option>
            <option value="latency_p50_ms">latency, x86 CPU</option>
            <option value="macs">MACs</option>
            <option value="energy_j">energy per inference</option>
            <option value="peak_rss_mb">peak RAM</option>
          </select>
        </span>
      </p>
      <div class="plot">
        <svg id="chart" viewBox="0 0 1000 440" role="img"
             aria-label="Accuracy against cost for every measured configuration"></svg>
        <div class="tip" id="tipChart" hidden></div>
      </div>
    </div>
  </section>

  <section class="sec">
    <div class="card">
      <h2>Where the accuracy went</h2>
      <p class="hint">
        Per-class recall for the selected configuration against the baseline. Aggregate
        accuracy hides which class pays.
      </p>
      <div class="plot">
        <svg id="perclass" viewBox="0 0 1000 300" role="img"
             aria-label="Per-class recall, selected configuration against baseline"></svg>
        <div class="tip" id="tipClass" hidden></div>
      </div>
    </div>
  </section>

  <section class="sec">
    <div class="card">
      <h2>Every measured run</h2>
      <p class="hint">The same data as a table, for reading exact values.</p>
      <div class="tablewrap"><table id="tbl"></table></div>
    </div>
  </section>

  <footer class="foot">
    <div>
      <h3>Measurement conditions</h3>
      <p>13th Gen Intel Core i7-13620H, 16&nbsp;GB, Windows&nbsp;11, CPU-only
      ONNX&nbsp;Runtime&nbsp;1.30.0, 4 intra-op threads, machine otherwise idle, on AC power,
      one measurement at a time, medians over repeated sessions. Energy is CodeCarbon in
      TDP-estimate mode. Sizes on this page are ONNX file sizes, so FP32 and INT8 are compared
      like with like.</p>
    </div>
    <div>
      <h3>On target hardware</h3>
      <p>The 60%-pruned INT8 configuration was separately profiled on a Dragonwing RB3 Gen&nbsp;2
      Vision Kit (Qualcomm QCS6490) through Qualcomm AI Hub: 27.97&nbsp;ms to 3.13&nbsp;ms,
      8.94&times; faster, peak memory 32.33&nbsp;MB to 19.45&nbsp;MB. Job IDs
      <code>jp3o60znp</code> and <code>jprxwv90p</code>.</p>
    </div>
    <div>
      <h3>On a real-time OS</h3>
      <p>The same INT8 file runs on QNX&nbsp;8.0 under ONNX&nbsp;Runtime&nbsp;1.23.2,
      cross-compiled from the official <code>qnx-ports</code> recipe, on a KVM-accelerated
      x86_64 machine on the same host CPU: 8.53&nbsp;ms to 2.15&nbsp;ms single-threaded,
      3.97&times; faster, resident data 53.0&nbsp;MB to 21.0&nbsp;MB (QNX counts code, data and
      stack separately), and every element of
      every output tensor bit-identical to the x86 result. The gain holds at the tail:
      the slowest run of a session, median across sessions, is 12.49&nbsp;ms against
      3.17&nbsp;ms, 3.94&times;.</p>
      <p>On the target the model is a resource manager at <code>/dev/edgeai</code>, so a
      caller reaches it with <code>open</code> and <code>devctl</code> and links no
      runtime. A devctl is a MsgSend, and QNX runs the serving thread at the caller's
      priority: with every core occupied, a caller at priority&nbsp;50 sees
      2.265&nbsp;ms where a caller at priority&nbsp;10 sees 3.983&nbsp;ms, through one
      server that was never told about priorities. Build, measurement scripts and figures
      in <code>qnx/</code>.</p>
    </div>
    <div>
      <h3>Provenance</h3>
      <p>Generated by <code>scripts/make_explorer.py</code> from the sweep CSVs the
      pipeline in this repository produces. Every figure on this page traces to the CSV of
      the run that produced it.</p>
    </div>
  </footer>
</div>

<script>
const ROWS = __DATA__;
const CLASSES = __CLASSES__;

const METRIC = {
  size_bytes:     {label: "Model size",   unit: "MB",  log: true,  lower: true,
                   fmt: v => (v/1048576).toFixed(2)},
  latency_p50_ms: {label: "Latency",      unit: "ms",  log: false, lower: true,
                   fmt: v => v.toFixed(2)},
  macs:           {label: "MACs",         unit: "G",   log: false, lower: true,
                   fmt: v => (v/1e9).toFixed(3)},
  energy_j:       {label: "Energy",       unit: "J",   log: false, lower: true,
                   fmt: v => v.toFixed(3)},
  peak_rss_mb:    {label: "Peak RAM",     unit: "MB",  log: false, lower: true,
                   fmt: v => v.toFixed(1)},
};

const state = {prune: 0.6, prec: "int8", recov: "kd", x: "size_bytes"};
const BASE = ROWS.find(r => r.prune_ratio === 0 && r.precision === "fp32");

const find = (p, pr, rc) => ROWS.find(r =>
  Math.abs(r.prune_ratio - p) < 1e-9 && r.precision === pr && r.recovery === rc);

function selected() {
  return find(state.prune, state.prec, state.recov)
      || find(state.prune, state.prec, "hard");
}

const pct = v => (v * 100).toFixed(2) + "%";
const ratio = (a, b) => (a / b).toFixed(2) + "\\u00d7";
const esc = s => String(s).replace(/[&<>"]/g, c =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}[c]));

/* One hover layer, shared by both plots: the marks carry their own copy. */
function attachTip(svg, tip, vbW, vbH, sel) {
  const show = e => {
    const el = e.target.closest(sel);
    if (!el) { tip.hidden = true; return; }
    const box = svg.getBoundingClientRect();
    const sx = box.width / vbW, sy = box.height / vbH;
    const px = +el.dataset.px * sx, py = +el.dataset.py * sy;
    tip.innerHTML = `<b>${el.dataset.t}</b><br><span class="mu">${el.dataset.d}</span>`;
    tip.hidden = false;
    const half = tip.offsetWidth / 2 + 4;
    tip.style.left = Math.min(Math.max(px, half), box.width - half) + "px";
    tip.style.top = (py - 10) + "px";
  };
  svg.addEventListener("mouseover", show);
  svg.addEventListener("mousemove", show);
  svg.addEventListener("mouseleave", () => { tip.hidden = true; });
}

function renderTiles() {
  const s = selected(), t = document.getElementById("tiles");
  const avail = document.getElementById("availability");
  const lab = document.getElementById("selLabel");
  if (!s) {
    t.innerHTML = "";
    avail.textContent = "No run was measured at this combination. The distilled sweep covers "
                      + "50%, 60% and 70%; the hard-label sweep covers 0% to 70%.";
    avail.hidden = false;
    lab.textContent = "";
    return;
  }
  if (s.recovery !== state.recov) {
    avail.textContent = "No distilled run at this ratio — showing the hard-label run.";
    avail.hidden = false;
  } else {
    avail.textContent = "";
    avail.hidden = true;
  }
  lab.textContent = `${s.variant}, recovered ${s.recovery === "kd" ? "from the teacher"
                      : "on hard labels"} — baseline is the unpruned FP32 model at `
                    + `${pct(BASE.accuracy)} accuracy and ${METRIC.size_bytes.fmt(BASE.size_bytes)} MB.`;
  const cards = [
    ["Accuracy", pct(s.accuracy), (s.accuracy - BASE.accuracy >= 0 ? "+" : "")
        + ((s.accuracy - BASE.accuracy) * 100).toFixed(2) + " points"],
    ["Weakest class", pct(s.worst_class_recall),
        "baseline " + pct(BASE.worst_class_recall)],
    ["Model size", METRIC.size_bytes.fmt(s.size_bytes) + " MB",
        ratio(BASE.size_bytes, s.size_bytes) + " smaller"],
    ["Parameters", (s.params / 1e6).toFixed(2) + " M",
        ratio(BASE.params, s.params) + " fewer"],
    ["Latency", s.latency_p50_ms.toFixed(2) + " ms",
        ratio(BASE.latency_p50_ms, s.latency_p50_ms) + " faster"],
    ["Energy", s.energy_j ? s.energy_j.toFixed(3) + " J" : "n/a",
        s.energy_j ? ratio(BASE.energy_j, s.energy_j) + " less" : ""],
  ];
  t.innerHTML = cards.map(([k, v, d]) =>
    `<div class="stat"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>`
    + `<div class="d">${esc(d)}</div></div>`).join("");
}

function renderChart() {
  const m = METRIC[state.x], svg = document.getElementById("chart");
  const W = 1000, H = 440, L = 64, R = 206, T = 18, B = 54;
  const pts = ROWS.filter(r => r.precision === state.prec && r[state.x] != null);
  if (!pts.length) { svg.innerHTML = ""; return; }
  const xs = pts.map(r => r[state.x]), ys = pts.map(r => r.accuracy * 100);
  const tx = v => m.log ? Math.log10(v) : v;
  let x0 = Math.min(...xs.map(tx)), x1 = Math.max(...xs.map(tx));
  const padx = (x1 - x0) * 0.08 || 1; x0 -= padx; x1 += padx;
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pady = (y1 - y0) * 0.14 || 1; y0 -= pady; y1 += pady;
  const X = v => L + (tx(v) - x0) / (x1 - x0) * (W - L - R);
  const Y = v => T + (1 - (v * 100 - y0) / (y1 - y0)) * (H - T - B);

  let g = "";
  for (let i = 0; i <= 4; i++) {
    const yv = y0 + (y1 - y0) * i / 4, py = T + (1 - i / 4) * (H - T - B);
    g += `<line class="gl" x1="${L}" y1="${py}" x2="${W - R}" y2="${py}"/>`
       + `<text class="tk" x="${L - 11}" y="${py + 4}" text-anchor="end">${yv.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xv = x0 + (x1 - x0) * i / 4, px = L + i / 4 * (W - L - R);
    const real = m.log ? Math.pow(10, xv) : xv;
    g += `<text class="tk" x="${px}" y="${H - B + 21}" text-anchor="middle">${m.fmt(real)}</text>`;
  }
  g += `<line class="ax" x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}"/>`
     + `<text class="axlab" x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">`
     + `${m.label} (${m.unit})${m.log ? ", log scale" : ""} — lower is better</text>`
     + `<text class="axlab" x="14" y="${(T + H - B) / 2}" text-anchor="middle" `
     + `transform="rotate(-90 14 ${(T + H - B) / 2})">top-1 accuracy (%)</text>`;

  for (const rc of ["hard", "kd"]) {
    const series = pts.filter(r => r.recovery === rc).sort((a, b) => a[state.x] - b[state.x]);
    if (!series.length) continue;
    const col = rc === "kd" ? "var(--ours)" : "var(--base)";
    const dash = rc === "kd" ? "" : ` stroke-dasharray="6 4"`;
    g += `<polyline fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"${dash} points="`
       + series.map(r => `${X(r[state.x]).toFixed(1)},${Y(r.accuracy).toFixed(1)}`).join(" ")
       + `"/>`;
    const last = series[series.length - 1];
    g += `<text class="serieslab" x="${W - R + 12}" y="${Y(last.accuracy) + 4}" fill="${col}">`
       + `${rc === "kd" ? "recovered from the teacher" : "recovered on hard labels"}</text>`;
  }

  const sel = selected();
  for (const r of pts) {
    const isSel = sel && r.variant === sel.variant && r.recovery === sel.recovery;
    const col = r.recovery === "kd" ? "var(--ours)" : "var(--base)";
    const cx = X(r[state.x]), cy = Y(r.accuracy);
    const tag = `${esc(r.variant)} · ${r.recovery === "kd" ? "distilled" : "hard labels"}`;
    const det = `accuracy ${pct(r.accuracy)} &nbsp; ${esc(m.label)} `
              + `${m.fmt(r[state.x])} ${esc(m.unit)}`;
    g += `<circle class="dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" `
       + `r="${isSel ? 9 : 5}" fill="${isSel ? col : "var(--surface)"}" stroke="${col}" `
       + `stroke-width="2.5" data-px="${cx.toFixed(1)}" data-py="${cy.toFixed(1)}" `
       + `data-t="${tag}" data-d="${det}"></circle>`;
  }
  if (sel) {
    g += `<text class="serieslab" x="${X(sel[state.x])}" y="${Y(sel.accuracy) - 17}" `
       + `text-anchor="middle" fill="var(--ink)">selected</text>`;
  }
  svg.innerHTML = g;
}

function renderPerClass() {
  const s = selected(), svg = document.getElementById("perclass");
  if (!s || !s.per_class_recall || !BASE.per_class_recall) { svg.innerHTML = ""; return; }
  const W = 1000, H = 300, L = 54, R = 16, T = 28, B = 72;
  const order = CLASSES.map((c, i) => i).sort((a, b) =>
    s.per_class_recall[a] - s.per_class_recall[b]);
  const vals = order.flatMap(i => [BASE.per_class_recall[i], s.per_class_recall[i]]);
  const lo = Math.max(0, Math.floor(Math.min(...vals) - 2)), hi = 100.6;
  const Y = v => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const bw = (W - L - R) / order.length, w = bw * 0.34;

  let g = "";
  for (let i = 0; i <= 4; i++) {
    const yv = lo + (hi - lo) * i / 4, py = Y(yv);
    g += `<line class="gl" x1="${L}" y1="${py}" x2="${W - R}" y2="${py}"/>`
       + `<text class="tk" x="${L - 11}" y="${py + 4}" text-anchor="end">${yv.toFixed(0)}</text>`;
  }
  g += `<text class="axlab" x="14" y="${(T + H - B) / 2}" text-anchor="middle" `
     + `transform="rotate(-90 14 ${(T + H - B) / 2})">recall (%)</text>`;
  g += `<rect x="${W - R - 232}" y="2" width="11" height="11" rx="2" fill="var(--base)"/>`
     + `<text class="tk" x="${W - R - 215}" y="11.5">baseline</text>`
     + `<rect x="${W - R - 132}" y="2" width="11" height="11" rx="2" fill="var(--ours)"/>`
     + `<text class="tk" x="${W - R - 115}" y="11.5">selected</text>`;

  order.forEach((ci, k) => {
    const cx = L + bw * (k + 0.5);
    const b = BASE.per_class_recall[ci], v = s.per_class_recall[ci];
    // per_class_recall is already a percentage here, unlike accuracy - no pct()
    const det = `baseline ${b.toFixed(2)}% &nbsp; selected ${v.toFixed(2)}%`;
    // 2px surface gap between the paired fills
    g += `<rect x="${cx - w - 1}" y="${Y(b)}" width="${w}" height="${Y(lo) - Y(b)}" `
       + `fill="var(--base)" data-px="${cx}" data-py="${Math.min(Y(b), Y(v))}" `
       + `data-t="${esc(CLASSES[ci])}" data-d="${det}"/>`
       + `<rect x="${cx + 1}" y="${Y(v)}" width="${w}" height="${Y(lo) - Y(v)}" `
       + `fill="var(--ours)" data-px="${cx}" data-py="${Math.min(Y(b), Y(v))}" `
       + `data-t="${esc(CLASSES[ci])}" data-d="${det}"/>`
       + `<text class="tk" x="${cx}" y="${H - B + 18}" text-anchor="end" `
       + `transform="rotate(-32 ${cx} ${H - B + 18})">${esc(CLASSES[ci])}</text>`;
  });
  svg.innerHTML = g;
}

function renderTable() {
  const rows = ROWS.slice().sort((a, b) =>
    a.recovery.localeCompare(b.recovery) || a.prune_ratio - b.prune_ratio
    || a.precision.localeCompare(b.precision));
  const head = ["Run", "Recovery", "Precision", "Prune", "Accuracy", "Weakest class",
                "Size (MB)", "Latency (ms)", "Params (M)"];
  let h = "<thead><tr>" + head.map(x => `<th>${esc(x)}</th>`).join("") + "</tr></thead><tbody>";
  for (const r of rows) {
    h += "<tr>"
      + `<td>${esc(r.variant)}</td>`
      + `<td>${r.recovery === "kd" ? "distilled" : "hard labels"}</td>`
      + `<td>${esc(r.precision.toUpperCase())}</td>`
      + `<td>${(r.prune_ratio * 100).toFixed(0)}%</td>`
      + `<td>${pct(r.accuracy)}</td>`
      + `<td>${r.worst_class_recall != null ? pct(r.worst_class_recall) : "—"}</td>`
      + `<td>${(r.size_bytes / 1048576).toFixed(2)}</td>`
      + `<td>${r.latency_p50_ms.toFixed(2)}</td>`
      + `<td>${(r.params / 1e6).toFixed(2)}</td>`
      + "</tr>";
  }
  document.getElementById("tbl").innerHTML = h + "</tbody>";
}

function draw() { renderTiles(); renderChart(); renderPerClass(); renderTable(); }

document.getElementById("prune").addEventListener("input", e => {
  state.prune = +e.target.value / 100;
  document.getElementById("pruneVal").textContent = e.target.value + "%";
  draw();
});
document.getElementById("xmetric").addEventListener("change", e => {
  state.x = e.target.value; draw();
});
for (const id of ["prec", "recov"]) {
  document.getElementById(id).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    state[id] = b.dataset.v;
    [...e.currentTarget.children].forEach(c =>
      c.setAttribute("aria-pressed", String(c === b)));
    draw();
  });
}
attachTip(document.getElementById("chart"), document.getElementById("tipChart"),
          1000, 440, "circle.dot");
attachTip(document.getElementById("perclass"), document.getElementById("tipClass"),
          1000, 300, "rect[data-t]");
draw();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None,
                    help="the rows to render; found next to the released model "
                         "when not given")
    ap.add_argument("--out", default="admin/hackathons/explorer/index.html")
    a = ap.parse_args()

    # Looked for rather than fixed: this script ships in a repository where
    # the rows sit beside the released model, and runs in a working tree
    # where they sit under admin/.
    data = a.data
    if data is None:
        for c in ("release/explorer_data.json",
                  "admin/hackathons/explorer_data.json"):
            if Path(c).is_file():
                data = c
                break
        else:
            raise SystemExit("no explorer data found; pass --data")
    rows = json.loads(Path(data).read_text(encoding="utf-8"))
    for r in rows:                       # local absolute paths are not public data
        r.pop("model_file", None)
    html = (TEMPLATE
            .replace("__DATA__", json.dumps(rows, separators=(",", ":")))
            .replace("__CLASSES__", json.dumps(CLASSES)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}  ({out.stat().st_size / 1024:.0f} KB, {len(rows)} runs inlined)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
