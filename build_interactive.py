"""Generates an interactive HTML/Plotly.js visualization of a backtracking line search
on a non-convex 2D surrogate of the power-flow mismatch.

Run:   uv run python build_interactive.py [--n-iter 30] [--seed 17]
                                          [--start-x 1.22] [--start-y 2.55]
                                          [-o line_search_interactive.html]
Out:   line_search_interactive.html  — open in a browser.
"""
import argparse

import json
from pathlib import Path

import numpy as np


# ---------- constants mirrored from the original code ----------
ALPHAS = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
C1 = 1e-4
V_MIN, V_MAX = 0.75, 1.2


# ---------- non-convex surrogate mismatch landscape ----------
def F(x, y):
    """Two wells of different depth + saddle ridge + sinusoidal ripple."""
    # Deep global well (near x=1.05, y=0.3)
    w1 = 3.6 * np.exp(-((x - 1.05) ** 2 / 0.006 + (y - 0.3) ** 2 / 0.55))
    # Shallower local well (near x=0.83, y=-1.8)
    w2 = 2.1 * np.exp(-((x - 0.83) ** 2 / 0.008 + (y + 1.8) ** 2 / 0.60))
    # Saddle ridge between them
    hump = 0.85 * np.exp(-((x - 0.95) ** 2 / 0.003 + (y + 0.6) ** 2 / 0.65))
    # Outer bounding bowl — strong enough to keep gradient non-trivial at the rim
    bowl = 2.8 * (x - 1.00) ** 2 + 0.12 * y ** 2
    # Sinusoidal ripple (angle-dependent, like real mismatch)
    ripple = 0.22 * np.sin(3.2 * x + 1.4 * y) * np.cos(0.8 * y)
    base = 4.6
    return base - w1 - w2 + hump + bowl + ripple


def grad_F(x, y, eps=1e-3):
    fx = (F(x + eps, y) - F(x - eps, y)) / (2 * eps)
    fy = (F(x, y + eps) - F(x, y - eps)) / (2 * eps)
    return np.array([fx, fy])


def clamp_wrap(x_cand, y_cand):
    return (
        np.clip(x_cand, V_MIN, V_MAX),
        (y_cand + np.pi) % (2 * np.pi) - np.pi,
    )


# ---------- Backtracking line search ----------
def backtracking(x, y, d):
    """Try alphas in decreasing order; accept the first that satisfies the
    sufficient-decrease condition F(α) ≤ (1 − c1·α)·F0. If none pass, fall back
    to the smallest α if it still reduces F0; otherwise reject (stay put)."""
    F0 = F(x, y)
    trials = []
    for a in ALPHAS:
        xt, yt = clamp_wrap(x + a * d[0], y + a * d[1])
        Ft = F(xt, yt)
        passes = Ft <= (1.0 - C1 * a) * F0
        trials.append(
            {
                "alpha": float(a),
                "x": float(xt),
                "y": float(yt),
                "F": float(Ft),
                "accepted": bool(passes),
                "reduces": bool(Ft < F0),
            }
        )
    for idx, t in enumerate(trials):
        if t["accepted"]:
            return {
                "status": "accepted",
                "accept_idx": idx,
                "accept": t,
                "F0": float(F0),
                "trials": trials,
            }
    last = trials[-1]
    if last["reduces"]:
        return {
            "status": "fallback",
            "accept_idx": len(trials) - 1,
            "accept": last,
            "F0": float(F0),
            "trials": trials,
        }
    return {
        "status": "rejected",
        "accept_idx": -1,
        "accept": None,
        "F0": float(F0),
        "trials": trials,
    }


def simulate(n_iter=25, seed=17, start=(1.22, 2.55)):
    """Produce iterations exposing primary-accept, backtracking, fallback, and convergence.

    Uses a fixed-magnitude normalized descent direction with (a) occasional
    large-step overshoot, (b) mild rotation, (c) infrequent non-descent
    direction (simulating an imperfect learned step). Stops early once we hit
    two consecutive rejections (converged to a local minimum).
    """
    rng = np.random.default_rng(seed)
    x, y = start
    records = []
    stuck = 0
    for k in range(n_iter):
        g = grad_F(x, y)
        gnorm = float(np.linalg.norm(g))
        if gnorm < 1e-4:
            break
        # Normalized descent direction scaled to a meaningful magnitude
        base_step = rng.uniform(0.18, 0.48)
        # ~30% of iters take a larger step -> alpha=1 overshoots -> backtracking
        if rng.random() < 0.35:
            base_step *= rng.uniform(1.8, 2.6)
        d = -g / gnorm * base_step
        # Mild rotation (learned step is rarely perfectly aligned to the gradient)
        theta = rng.uniform(-0.45, 0.45)
        c, s = np.cos(theta), np.sin(theta)
        d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        # Occasional "bad" direction (non-descent) to trigger fallback / rejection
        if rng.random() < 0.08:
            d *= -0.35

        res = backtracking(x, y, d)
        records.append(
            {
                "x0": float(x),
                "y0": float(y),
                "d": [float(d[0]), float(d[1])],
                **res,
            }
        )
        if res["accept"] is not None:
            x, y = res["accept"]["x"], res["accept"]["y"]
            stuck = 0
        else:
            stuck += 1
            if stuck >= 2:
                break  # converged (stuck at a local minimum)
    return records


def phi_curve(x0, y0, d, a_arr):
    out = []
    for a in a_arr:
        xt, yt = clamp_wrap(x0 + a * d[0], y0 + a * d[1])
        out.append(float(F(xt, yt)))
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Backtracking Line-Search — Interactive 3D</title>
<script>__PLOTLY_JS__</script>
<style>
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif;
    background: #0b0f17;
    color: #e6ebf5;
    overflow: hidden;
  }
  .app {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 400px;
    gap: 14px;
    padding: 14px;
    height: 100vh;
  }
  .card {
    background: #141925;
    border: 1px solid #222938;
    border-radius: 10px;
    padding: 14px;
    overflow: hidden;
  }
  .left { display: flex; flex-direction: column; }
  .sidebar { display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  h1 { margin: 0 0 4px; font-size: 17px; font-weight: 650; }
  h2 { margin: 0 0 8px; font-size: 13px; font-weight: 600; letter-spacing: 0.4px; color: #b6c2d9; text-transform: uppercase; }
  p.subtitle { margin: 0 0 10px; font-size: 12px; color: #8a94ab; line-height: 1.5; }
  p.subtitle code { background: #1a2030; padding: 1px 5px; border-radius: 3px; color: #cfd8ea; }
  .surface-wrap { flex: 1 1 auto; min-height: 400px; }
  #surface3d { width: 100%; height: 100%; }

  .controls { display: grid; gap: 10px; font-size: 12.5px; }
  .row { display: grid; grid-template-columns: 116px 1fr 60px; align-items: center; gap: 10px; }
  .row label { color: #a6b0c6; }
  .row span.val { text-align: right; font-variant-numeric: tabular-nums; color: #e6ebf5; font-size: 12px; }
  input[type=range] { accent-color: #4b9afc; width: 100%; }

  button {
    background: linear-gradient(180deg, #3a7de8 0%, #2a5dd4 100%);
    color: white; border: none; padding: 7px 12px;
    border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 550;
    transition: filter 0.12s;
  }
  button:hover { filter: brightness(1.12); }
  button.secondary {
    background: linear-gradient(180deg, #353c52 0%, #262c3e 100%);
  }
  .btn-row { display: flex; gap: 6px; flex-wrap: wrap; }

  #phi2d { width: 100%; height: 220px; }

  .status {
    font-family: ui-monospace, "JetBrains Mono", "SF Mono", monospace;
    font-size: 12px;
    padding: 10px 12px;
    background: #0f1420;
    border: 1px solid #222938;
    border-radius: 6px;
    min-height: 44px;
    color: #c7d1e8;
    line-height: 1.55;
  }
  .verdict-accept  { color: #2ecc71; font-weight: 700; }
  .verdict-reject  { color: #ff6b6b; font-weight: 700; }
  .verdict-fallback{ color: #ffb84d; font-weight: 700; }

  .legend { font-size: 11.5px; color: #a6b0c6; line-height: 1.8; }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; margin-right: 12px; }
  .legend-dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; border: 1px solid rgba(255,255,255,0.1); }
  .legend-x { color: red; font-weight: 900; width: 14px; text-align: center; display: inline-block; }

  .note { font-size: 10.5px; color: #7a8399; margin-top: 8px; line-height: 1.55; }
  select { background: #1a2030; color: #e6ebf5; border: 1px solid #2a3145; padding: 4px 6px; border-radius: 4px; font-size: 12px; width: 100%; }

  .kbd { font-family: ui-monospace, monospace; background: #1a2030; border: 1px solid #2a3145; padding: 1px 5px; border-radius: 3px; font-size: 10.5px; color: #cfd8ea; }
</style>
</head>
<body>
<div class="app">

  <div class="card left">
    <h1>Backtracking line-search — interactive 3D</h1>
    <p class="subtitle">
      <b>Usage:</b> drag to rotate · scroll to zoom · right-drag to pan ·
      <span class="kbd">Play</span> auto-steps through iterations ·
      <span class="kbd">Step →</span> / <span class="kbd">← Back</span> for
      single-step control · <span class="kbd">Space</span> toggles play ·
      sliders adjust iteration / sub-step / trajectory length / speed.
      Non-convex landscape: <b>deep global well</b> (right) and a
      <b>shallower local well</b> (bottom-left) separated by a saddle ridge.
    </p>
    <div class="surface-wrap"><div id="surface3d"></div></div>
  </div>

  <div class="sidebar">

    <div class="card">
      <h2>Status</h2>
      <div class="status" id="status">Press ▶ Play to start.</div>
    </div>

    <div class="card">
      <h2>φ(α) along current direction</h2>
      <div id="phi2d"></div>
    </div>

    <div class="card">
      <h2>Controls</h2>
      <div class="controls">
        <div class="btn-row">
          <button id="play-btn">▶ Play</button>
          <button id="step-btn" class="secondary">Step →</button>
          <button id="back-btn" class="secondary">← Back</button>
          <button id="reset-btn" class="secondary">Reset</button>
        </div>
        <div class="row">
          <label>Iteration</label>
          <input type="range" id="iter-slider" min="0" max="0" value="0" step="1">
          <span class="val" id="iter-val">1</span>
        </div>
        <div class="row">
          <label>Sub-step</label>
          <input type="range" id="step-slider" min="0" max="6" value="0" step="1">
          <span class="val" id="step-val">intro</span>
        </div>
        <div class="row">
          <label>Trajectory length</label>
          <input type="range" id="traj-slider" min="2" max="30" value="20" step="1">
          <span class="val" id="traj-val">20</span>
        </div>
        <div class="row">
          <label>Play speed</label>
          <input type="range" id="speed-slider" min="150" max="1800" value="650" step="50">
          <span class="val" id="speed-val">650ms</span>
        </div>
        <div class="row">
          <label>Colormap</label>
          <select id="cmap-select">
            <option value="Viridis" selected>Viridis</option>
            <option value="Plasma">Plasma</option>
            <option value="Inferno">Inferno</option>
            <option value="Cividis">Cividis</option>
            <option value="Turbo">Turbo</option>
            <option value="Magma">Magma</option>
            <option value="Jet">Jet</option>
          </select>
          <span></span>
        </div>
        <div class="row">
          <label>Surface opacity</label>
          <input type="range" id="opacity-slider" min="25" max="100" value="92" step="1">
          <span class="val" id="opacity-val">92%</span>
        </div>
        <div class="btn-row">
          <button id="iso-btn" class="secondary">Iso view</button>
          <button id="top-btn" class="secondary">Top view</button>
          <button id="side-btn" class="secondary">Side view</button>
          <button id="front-btn" class="secondary">Front view</button>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Legend</h2>
      <div class="legend">
        <span class="legend-item"><span class="legend-dot" style="background:#2ecc71"></span>start</span>
        <span class="legend-item"><span class="legend-dot" style="background:#c026d3"></span>current iterate</span>
        <span class="legend-item"><span class="legend-dot" style="background:#ff8a1e"></span>accepted path</span><br>
        <span class="legend-item"><span class="legend-x">✕</span>rejected α</span>
        <span class="legend-item"><span class="legend-dot" style="background:#2ecc71;border-radius:0"></span>accepted α</span>
        <span class="legend-item"><span class="legend-dot" style="background:#ffbf00;border-radius:0"></span>fallback α</span>
      </div>
      <p class="note">
        Non-convexity is intrinsic to the real objective: sinusoidal angle terms
        + bilinear v<sub>i</sub>v<sub>j</sub> products in the mismatch produce
        multiple equilibria. A backtracking line-search safeguards a proposed
        step that may not be a true descent direction by shrinking α until a
        sufficient-decrease condition is met.
      </p>
    </div>

  </div>
</div>

<script>
const DATA = __DATA__;

// ---------- state ----------
const state = {
  iter: 0,
  step: 0,   // 0 = intro, 1..5 = reveal trial 1..5, 6 = commit
  maxIter: Math.min(20, DATA.iters.length),
  playing: false,
  speed: 650,
  timer: null,
  colorscale: "Viridis",
  opacity: 0.92,
};

const STEP_LABELS = ["intro", "test α=1.00", "test α=0.50", "test α=0.25", "test α=0.125", "test α=0.0625", "commit"];

function lift(z) { return z + DATA.z_lift; }

// Bilinear lookup of F(x, y) from the surface grid (for trail elevations)
function F_lookup(x, y) {
  const xs = DATA.surface.x, ys = DATA.surface.y, zs = DATA.surface.z;
  const nx = xs.length, ny = ys.length;
  const fx = (x - xs[0]) / (xs[nx - 1] - xs[0]) * (nx - 1);
  const fy = (y - ys[0]) / (ys[ny - 1] - ys[0]) * (ny - 1);
  const xi = Math.max(0, Math.min(nx - 2, Math.floor(fx)));
  const yi = Math.max(0, Math.min(ny - 2, Math.floor(fy)));
  const tx = fx - xi, ty = fy - yi;
  const z00 = zs[yi][xi], z01 = zs[yi][xi + 1];
  const z10 = zs[yi + 1][xi], z11 = zs[yi + 1][xi + 1];
  return (1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z01
       + (1 - tx) * ty * z10 + tx * ty * z11;
}

function trajectoryUpTo(k) {
  const pts = [{ x: DATA.iters[0].x0, y: DATA.iters[0].y0, F: DATA.iters[0].F0 }];
  for (let j = 0; j < k; j++) {
    const it = DATA.iters[j];
    if (it.accept) pts.push({ x: it.accept.x, y: it.accept.y, F: it.accept.F });
  }
  return pts;
}

function revealedTrials() {
  const it = DATA.iters[state.iter];
  return it.trials.slice(0, Math.min(state.step, it.trials.length));
}

// ---------- initial 3D figure ----------
function surfaceTrace() {
  return {
    type: "surface",
    x: DATA.surface.x,
    y: DATA.surface.y,
    z: DATA.surface.z,
    colorscale: state.colorscale,
    showscale: true,
    opacity: state.opacity,
    contours: {
      z: { show: true, usecolormap: true, highlightcolor: "#e6ebf5", project: { z: true } },
    },
    lighting: { ambient: 0.55, diffuse: 0.7, roughness: 0.95, specular: 0.1, fresnel: 0.15 },
    hoverinfo: "skip",
    name: "F(x,y)",
  };
}

function build3DTraces() {
  const start = {
    type: "scatter3d",
    mode: "markers",
    x: [DATA.iters[0].x0],
    y: [DATA.iters[0].y0],
    z: [lift(DATA.iters[0].F0)],
    marker: { color: "#2ecc71", symbol: "diamond", size: 9, line: { color: "#0b6623", width: 1 } },
    name: "start",
    hoverinfo: "skip",
  };
  const emptyScat = (color, symbol, size, name) => ({
    type: "scatter3d", mode: "markers",
    x: [], y: [], z: [],
    marker: { color: color, symbol: symbol, size: size, line: { color: "#0a0a0a", width: 1 } },
    name: name, hoverinfo: "skip",
  });
  return [
    surfaceTrace(),                                             // 0
    start,                                                      // 1
    { type: "scatter3d", mode: "lines+markers", x: [], y: [], z: [],
      line: { color: "#ff8a1e", width: 7 },
      marker: { color: "#ff8a1e", size: 5, line: { color: "#c96500", width: 1 } },
      name: "trail", hoverinfo: "skip" },                        // 2 trail
    emptyScat("#c026d3", "circle", 7, "current"),               // 3 current
    { type: "scatter3d", mode: "lines", x: [], y: [], z: [],
      line: { color: "#dce3f3", width: 5, dash: "dash" },
      name: "direction", hoverinfo: "skip" },                    // 4 direction
    emptyScat("#ff4444", "x", 4, "rejected"),                   // 5 rejected
    emptyScat("#2ecc71", "diamond", 6, "accepted"),             // 6 accepted
    emptyScat("#ffbf00", "diamond-open", 11, "fallback"),       // 7 fallback
    { type: "scatter3d", mode: "markers", x: [], y: [], z: [],
      marker: { color: "rgba(0,0,0,0)", symbol: "circle-open", size: 16, line: { color: "#ffffff", width: 3 } },
      name: "commit ring", hoverinfo: "skip" },                  // 8 commit ring
  ];
}

const layout3d = {
  paper_bgcolor: "#141925",
  // uirevision (constant) tells Plotly to preserve user-driven UI state
  // (camera rotation/zoom/pan) across Plotly.restyle calls made by redraw().
  uirevision: "keep",
  scene: {
    xaxis: { title: "x  (voltage-like)", backgroundcolor: "#0f1420", gridcolor: "#2a3145", color: "#b6c2d9", zerolinecolor: "#3a4258" },
    yaxis: { title: "y  (angle-like)",   backgroundcolor: "#0f1420", gridcolor: "#2a3145", color: "#b6c2d9", zerolinecolor: "#3a4258" },
    zaxis: { title: "F",                 backgroundcolor: "#0f1420", gridcolor: "#2a3145", color: "#b6c2d9", zerolinecolor: "#3a4258" },
    camera: { eye: { x: 1.55, y: -1.85, z: 0.75 } },
    aspectmode: "cube",
    uirevision: "keep",   // preserves camera position during data updates
  },
  margin: { l: 0, r: 0, t: 0, b: 0 },
  font: { color: "#b6c2d9" },
  showlegend: false,
};

const surfDiv = document.getElementById("surface3d");
Plotly.newPlot(surfDiv, build3DTraces(), layout3d, { responsive: true, displaylogo: false });

// ---------- 2D phi chart ----------
const phiDiv = document.getElementById("phi2d");
const phiLayout = {
  paper_bgcolor: "#141925", plot_bgcolor: "#0f1420",
  margin: { l: 48, r: 12, t: 6, b: 38 },
  xaxis: { title: "α", color: "#b6c2d9", gridcolor: "#2a3145", range: [-0.03, 1.10] },
  yaxis: { title: "F", color: "#b6c2d9", gridcolor: "#2a3145" },
  legend: { font: { color: "#c7d1e8", size: 10 }, orientation: "h", y: 1.18 },
  font: { color: "#b6c2d9" },
  uirevision: "phi-keep",
};
Plotly.newPlot(phiDiv, [
  { x: [], y: [], type: "scatter", mode: "lines",
    line: { color: "#4b9afc", width: 2 }, name: "φ(α) = F(x+αd)" },
  { x: [], y: [], type: "scatter", mode: "lines",
    line: { color: "#9aa7c1", width: 1.5, dash: "dash" }, name: "(1−c₁α)F₀" },
  { x: [], y: [], type: "scatter", mode: "lines",
    line: { color: "#586179", width: 1, dash: "dot" }, name: "F₀" },
  { x: [], y: [], type: "scatter", mode: "markers",
    marker: { color: "#ff4444", symbol: "x", size: 7, line: { width: 1.5 } },
    name: "rejected", showlegend: false },
  { x: [], y: [], type: "scatter", mode: "markers",
    marker: { color: "#2ecc71", symbol: "diamond", size: 8, line: { color: "#0b6623", width: 1 } },
    name: "accepted", showlegend: false },
  { x: [], y: [], type: "scatter", mode: "markers",
    marker: { color: "#ffbf00", symbol: "diamond-open", size: 12, line: { color: "#7a5a00", width: 2 } },
    name: "fallback", showlegend: false },
  { x: [], y: [], type: "scatter", mode: "markers",
    marker: { color: "rgba(0,0,0,0)", symbol: "circle-open", size: 18, line: { color: "#ffffff", width: 2.5 } },
    name: "commit", showlegend: false },
], phiLayout, { responsive: true, displaylogo: false });

// ---------- UI references ----------
const el = id => document.getElementById(id);
const iterSlider = el("iter-slider"), stepSlider = el("step-slider");
const trajSlider = el("traj-slider"), speedSlider = el("speed-slider");
const opacitySlider = el("opacity-slider");
const iterVal = el("iter-val"), stepVal = el("step-val");
const trajVal = el("traj-val"), speedVal = el("speed-val"), opacityVal = el("opacity-val");
const statusEl = el("status");
const playBtn = el("play-btn"), stepBtn = el("step-btn");
const backBtn = el("back-btn"), resetBtn = el("reset-btn");
const cmapSelect = el("cmap-select");
const isoBtn = el("iso-btn"), topBtn = el("top-btn");
const sideBtn = el("side-btn"), frontBtn = el("front-btn");

// Clamp trajectory slider to the number of precomputed iters
trajSlider.max = DATA.iters.length;
if (+trajSlider.value > DATA.iters.length) trajSlider.value = DATA.iters.length;
state.maxIter = Math.min(+trajSlider.value, DATA.iters.length);
iterSlider.max = state.maxIter - 1;
trajVal.textContent = state.maxIter;

// ---------- redraw ----------
function redraw() {
  const it = DATA.iters[state.iter];
  const revealed = revealedTrials();

  // trajectory trail up to (not including) this iter's new point
  const path = trajectoryUpTo(state.iter);
  if (state.step === 6 && it.accept) {
    path.push({ x: it.accept.x, y: it.accept.y, F: it.accept.F });
  }
  const trailX = path.map(p => p.x);
  const trailY = path.map(p => p.y);
  const trailZ = path.map(p => lift(p.F));

  const curX = [it.x0], curY = [it.y0], curZ = [lift(it.F0)];

  const ray = it.direction_ray;
  const dirZ = ray.z.map(z => lift(z));

  const rejX = [], rejY = [], rejZ = [];
  const accX = [], accY = [], accZ = [];
  const fbX = [], fbY = [], fbZ = [];
  for (const t of revealed) {
    const z = lift(t.F);
    if (t.accepted) { accX.push(t.x); accY.push(t.y); accZ.push(z); }
    else { rejX.push(t.x); rejY.push(t.y); rejZ.push(z); }
  }
  if (state.step === 6 && it.status === "fallback" && it.accept) {
    fbX.push(it.accept.x); fbY.push(it.accept.y); fbZ.push(lift(it.accept.F));
  }

  const ringX = [], ringY = [], ringZ = [];
  if (state.step === 6 && it.accept) {
    ringX.push(it.accept.x); ringY.push(it.accept.y); ringZ.push(lift(it.accept.F));
  }

  Plotly.restyle(surfDiv, {
    x: [trailX, curX, ray.x, rejX, accX, fbX, ringX],
    y: [trailY, curY, ray.y, rejY, accY, fbY, ringY],
    z: [trailZ, curZ, dirZ,  rejZ, accZ, fbZ, ringZ],
  }, [2, 3, 4, 5, 6, 7, 8]);

  // ---------- phi chart ----------
  const phiX = DATA.phi_alpha_grid;
  const phiY = it.phi_curve;
  const armY = phiX.map(a => (1 - DATA.c1 * a) * it.F0);
  const f0X = [0, 1.1], f0Y = [it.F0, it.F0];

  const rAX = [], rAY = [], aAX = [], aAY = [], fAX = [], fAY = [];
  for (const t of revealed) {
    if (t.accepted) { aAX.push(t.alpha); aAY.push(t.F); }
    else { rAX.push(t.alpha); rAY.push(t.F); }
  }
  if (state.step === 6 && it.status === "fallback" && it.accept) {
    fAX.push(it.accept.alpha); fAY.push(it.accept.F);
  }
  const rinX = [], rinY = [];
  if (state.step === 6 && it.accept) {
    rinX.push(it.accept.alpha); rinY.push(it.accept.F);
  }

  // auto y-limits for phi chart
  const allF = it.trials.map(t => t.F).concat([it.F0]);
  const lo = Math.min(...allF), hi = Math.max(...allF);
  const pad = 0.12 * (hi - lo + 1e-6);

  Plotly.restyle(phiDiv, {
    x: [phiX, phiX, f0X, rAX, aAX, fAX, rinX],
    y: [phiY, armY, f0Y, rAY, aAY, fAY, rinY],
  }, [0, 1, 2, 3, 4, 5, 6]);
  Plotly.relayout(phiDiv, { "yaxis.range": [lo - pad, hi + pad] });

  updateStatus();
  // slider/display sync
  iterSlider.value = state.iter;
  iterVal.textContent = (state.iter + 1) + " / " + state.maxIter;
  stepSlider.value = state.step;
  stepVal.textContent = STEP_LABELS[state.step];
}

function updateStatus() {
  const it = DATA.iters[state.iter];
  const s = state.step;
  let msg = "";
  if (s === 0) {
    msg = `<b>iter ${state.iter + 1}</b>:  F₀ = ${it.F0.toFixed(3)} — direction set, 5 candidate α to test`;
  } else if (s >= 1 && s <= 5) {
    const t = it.trials[s - 1];
    const thr = (1 - DATA.c1 * t.alpha) * it.F0;
    const cls = t.accepted ? "verdict-accept" : "verdict-reject";
    const v = t.accepted ? "ACCEPT ✓" : "REJECT ✗";
    msg = `<b>iter ${state.iter + 1}</b>: α = <b>${t.alpha.toFixed(4)}</b> → F = ${t.F.toFixed(3)} vs threshold ${thr.toFixed(3)} &nbsp; <span class="${cls}">${v}</span>`;
  } else {
    if (it.status === "accepted") {
      msg = `<b>iter ${state.iter + 1}</b>: <span class="verdict-accept">COMMIT α = ${it.accept.alpha.toFixed(4)}</span> — first accept (primary rule)`;
    } else if (it.status === "fallback") {
      msg = `<b>iter ${state.iter + 1}</b>: <span class="verdict-fallback">FALLBACK α = ${it.accept.alpha.toFixed(4)}</span> — reduces F but did not meet sufficient-decrease threshold`;
    } else {
      msg = `<b>iter ${state.iter + 1}</b>: <span class="verdict-reject">REJECT ALL α</span> — stay in place`;
    }
  }
  statusEl.innerHTML = msg;
}

// ---------- navigation ----------
function advance() {
  if (state.step < 6) state.step += 1;
  else if (state.iter < state.maxIter - 1) { state.iter += 1; state.step = 0; }
  else { stopPlay(); return; }
  redraw();
}
function rewind() {
  if (state.step > 0) state.step -= 1;
  else if (state.iter > 0) { state.iter -= 1; state.step = 6; }
  redraw();
}
function startPlay() {
  state.playing = true;
  playBtn.textContent = "⏸ Pause";
  state.timer = setInterval(advance, state.speed);
}
function stopPlay() {
  state.playing = false;
  playBtn.textContent = "▶ Play";
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
}

playBtn.addEventListener("click", () => state.playing ? stopPlay() : startPlay());
stepBtn.addEventListener("click", () => { stopPlay(); advance(); });
backBtn.addEventListener("click", () => { stopPlay(); rewind(); });
resetBtn.addEventListener("click", () => { stopPlay(); state.iter = 0; state.step = 0; redraw(); });
iterSlider.addEventListener("input", e => { stopPlay(); state.iter = +e.target.value; state.step = 0; redraw(); });
stepSlider.addEventListener("input", e => { stopPlay(); state.step = +e.target.value; redraw(); });
trajSlider.addEventListener("input", e => {
  state.maxIter = +e.target.value;
  iterSlider.max = state.maxIter - 1;
  trajVal.textContent = state.maxIter;
  if (state.iter >= state.maxIter) state.iter = state.maxIter - 1;
  redraw();
});
speedSlider.addEventListener("input", e => {
  state.speed = +e.target.value;
  speedVal.textContent = state.speed + "ms";
  if (state.playing) { stopPlay(); startPlay(); }
});
opacitySlider.addEventListener("input", e => {
  state.opacity = +e.target.value / 100;
  opacityVal.textContent = e.target.value + "%";
  Plotly.restyle(surfDiv, { opacity: state.opacity }, [0]);
});
cmapSelect.addEventListener("change", e => {
  state.colorscale = e.target.value;
  Plotly.restyle(surfDiv, { colorscale: state.colorscale }, [0]);
});

// view presets
const setCam = eye => Plotly.relayout(surfDiv, { "scene.camera.eye": eye });
isoBtn.addEventListener("click",   () => setCam({ x: 1.55, y: -1.85, z: 0.75 }));
topBtn.addEventListener("click",   () => setCam({ x: 0.0,  y:  0.0,  z: 2.40 }));
sideBtn.addEventListener("click",  () => setCam({ x: 2.50, y:  0.0,  z: 0.50 }));
frontBtn.addEventListener("click", () => setCam({ x: 0.0,  y: -2.50, z: 0.50 }));

// ---- auto-pause while the user is interacting with the 3D scene ----
// Plotly.restyle in the play loop competes with the user's mouse drag,
// so we transparently pause play on mousedown/touchstart/wheel and resume
// on mouseup/touchend (or when wheel activity settles).
let wasPlayingBeforeInteract = false;
let wheelTimer = null;
const pauseForInteract = () => {
  if (state.playing && !wasPlayingBeforeInteract) {
    wasPlayingBeforeInteract = true;
    stopPlay();
  }
};
const resumeAfterInteract = () => {
  if (wasPlayingBeforeInteract) {
    wasPlayingBeforeInteract = false;
    startPlay();
  }
};
surfDiv.addEventListener("mousedown", pauseForInteract);
surfDiv.addEventListener("touchstart", pauseForInteract, { passive: true });
window.addEventListener("mouseup", resumeAfterInteract);
window.addEventListener("touchend", resumeAfterInteract);
surfDiv.addEventListener("wheel", () => {
  pauseForInteract();
  clearTimeout(wheelTimer);
  wheelTimer = setTimeout(resumeAfterInteract, 400);
}, { passive: true });

// keyboard
window.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.key === " ") { e.preventDefault(); state.playing ? stopPlay() : startPlay(); }
  else if (e.key === "ArrowRight") { stopPlay(); advance(); }
  else if (e.key === "ArrowLeft")  { stopPlay(); rewind();  }
  else if (e.key === "r" || e.key === "R") { stopPlay(); state.iter = 0; state.step = 0; redraw(); }
});

redraw();
</script>
</body>
</html>
"""


def _parse_args():
    p = argparse.ArgumentParser(description="Build the interactive backtracking line-search HTML.")
    p.add_argument("--n-iter", type=int, default=30,
                   help="Max iterations to simulate (default 30, matching GNSMsg K=30).")
    p.add_argument("--seed", type=int, default=17,
                   help="RNG seed controlling direction perturbations (default 17).")
    p.add_argument("--start-x", type=float, default=1.22, help="Start x coordinate (default 1.22).")
    p.add_argument("--start-y", type=float, default=2.55, help="Start y coordinate (default 2.55).")
    p.add_argument("-o", "--output", type=Path, default=Path("line_search_interactive.html"),
                   help="Output HTML file path (default line_search_interactive.html).")
    return p.parse_args()


def main():
    args = _parse_args()

    # Surface grid — 80 x 110 = 8800 samples. Z ~80KB JSON.
    xs = np.linspace(0.72, 1.26, 80)
    ys = np.linspace(-np.pi, np.pi, 110)
    X, Y = np.meshgrid(xs, ys)
    Z = F(X, Y)

    iters_raw = simulate(
        n_iter=args.n_iter,
        seed=args.seed,
        start=(args.start_x, args.start_y),
    )

    a_grid = np.linspace(0.0, 1.05, 60)
    iters_out = []
    for it in iters_raw:
        phi = phi_curve(it["x0"], it["y0"], it["d"], a_grid)
        ray_xs, ray_ys, ray_zs = [], [], []
        for a in np.linspace(0.0, 1.1, 24):
            xt, yt = clamp_wrap(it["x0"] + a * it["d"][0], it["y0"] + a * it["d"][1])
            ray_xs.append(float(xt))
            ray_ys.append(float(yt))
            ray_zs.append(float(F(xt, yt)))
        iters_out.append(
            {
                "x0": it["x0"],
                "y0": it["y0"],
                "d": it["d"],
                "F0": it["F0"],
                "status": it["status"],
                "accept_idx": it["accept_idx"],
                "accept": it["accept"],
                "trials": it["trials"],
                "phi_curve": phi,
                "direction_ray": {"x": ray_xs, "y": ray_ys, "z": ray_zs},
            }
        )

    data = {
        "surface": {"x": xs.tolist(), "y": ys.tolist(), "z": Z.tolist()},
        "iters": iters_out,
        "alphas": ALPHAS.tolist(),
        "c1": C1,
        "v_min": V_MIN,
        "v_max": V_MAX,
        "phi_alpha_grid": a_grid.tolist(),
        "z_lift": 0.18,
    }

    # Inline the vendored Plotly.js so the HTML works offline (no CDN fetch).
    vendor_js = Path(__file__).with_name("vendor") / "plotly.min.js"
    if not vendor_js.exists():
        raise SystemExit(
            f"Missing {vendor_js}. Run:\n"
            f"  mkdir -p vendor && "
            f"curl -fsSL https://cdn.plot.ly/plotly-2.35.2.min.js -o vendor/plotly.min.js"
        )
    plotly_src = vendor_js.read_text(encoding="utf-8")

    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(data))
    # Use a lambda for the replacement so backslashes in Plotly.js are not
    # interpreted as regex/backreferences by str.replace — plain str.replace
    # treats the arg as a literal, but we explicitly split/join to be safe.
    parts = html.split("__PLOTLY_JS__", 1)
    if len(parts) != 2:
        raise SystemExit("Template placeholder __PLOTLY_JS__ not found.")
    html = parts[0] + plotly_src + parts[1]

    out = args.output
    out.write_text(html, encoding="utf-8")
    size_kb = out.stat().st_size // 1024

    # Brief iteration summary
    for k, it in enumerate(iters_raw):
        a = it["accept"]["alpha"] if it["accept"] else 0.0
        fs = f" F*={it['accept']['F']:.3f}" if it["accept"] else ""
        print(f"iter {k+1:2d}: {it['status']:9s} α={a:.4f}  F0={it['F0']:.3f}{fs}")
    print(f"Wrote {out.resolve()}  ({size_kb} KB)")


if __name__ == "__main__":
    main()
