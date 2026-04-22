# line-search

Interactive 3D visualization of a **backtracking line-search** running on a
non-convex 2D surrogate of the power-flow mismatch used in
`GNSMsg_SelfAttention_linesearch.py`.

The primary artifact is a single self-contained HTML file
(`line_search_interactive.html`) with a Plotly.js 3D surface, a scrubbable
iteration timeline, and a φ(α) sufficient-decrease panel. It is generated
once by a small Python script — after generation no Python is required to
view, share, or host the page.

Two legacy visualizations are also kept in the repo for reference: a static
2D PNG and an animated 3D GIF (both predate the interactive version).

---

## What you see

The interactive page shows a 3D surface `F(x, y)` representing a non-convex
mismatch landscape. For each outer iteration a proposed descent direction
`d` is tested at five candidate step sizes
`α ∈ {1.0, 0.5, 0.25, 0.125, 0.0625}`:

- **green diamond** — α satisfies the sufficient-decrease condition
  `F(α) ≤ (1 − c₁·α)·F₀`  (c₁ = 1e-4).
- **red ×** — α does not satisfy it (rejected).
- **yellow diamond** — fallback: smallest α (0.0625) reduced F, but did not
  meet the sufficient-decrease threshold; used only when no α passed.
- **orange line** — committed trajectory of accepted iterates.
- **green star** — starting point.
- **magenta dot** — current iterate.
- **dashed grey line** — the descent ray, projected along the surface.

The right panel plots φ(α) = F(x + α·d), the decreasing threshold
`(1 − c₁·α)·F₀`, and the same trial markers in (α, F) space.

---

## Project structure

```
line-search/
├─ README.md                              this file
├─ pyproject.toml                         uv/Python project metadata
├─ uv.lock                                pinned dependencies
├─ .venv/                                 virtual env managed by uv
│
├─ build_interactive.py                   MAIN generator. Builds the HTML.
├─ line_search_interactive.html           Generated interactive page (open in browser).
├─ vendor/
│  └─ plotly.min.js                       Vendored Plotly.js v2.35.2 (inlined at build).
│
├─ GNSMsg_SelfAttention_linesearch.py     Reference source code the simulation mirrors.
├─ 1000030164.png                         Original reference diagram.
│
├─ line_search_animation.py               Legacy: matplotlib 3D GIF generator.
├─ line_search_animation.gif              Legacy: generated 3D animation.
├─ line_search_plot.py                    Legacy: matplotlib static 2D PNG.
├─ line_search_plot.png                   Legacy: generated 2D plot.
│
└─ _*.png                                 Scratch screenshots from development;
                                          safe to delete.
```

Runtime data flow:

```
 build_interactive.py  ──►  line_search_interactive.html
 (numpy simulates F,        (JSON data embedded inline,
  backtracking, phi,         Plotly.js loaded from CDN,
  direction rays)            fully self-contained)
         ▲                               ▲
  rebuild only when                  just open in browser —
  build-time params change           sliders control runtime state
  (--n-iter, --seed, --start-x/y)
```

---

## Requirements

- **Python ≥ 3.13**
- **[uv](https://docs.astral.sh/uv/)** for dependency management
- A modern browser (Chrome, Firefox, Safari — anything with WebGL and ES2017+)
- **No internet required.** Plotly.js is vendored locally in
  `vendor/plotly.min.js` and inlined into the generated HTML, so the page
  works fully offline (presentations, air-gapped machines, email, etc.).

Dependencies (`pyproject.toml`):

```toml
matplotlib >= 3.10.8     # only used by the legacy scripts
numpy      >= 2.4.4
pillow     >= 12.2.0     # only used by the legacy GIF writer
```

The interactive pipeline itself needs only `numpy`; `matplotlib` and
`pillow` are kept for the legacy plot / GIF scripts.

### Vendored Plotly.js

The interactive HTML inlines Plotly.js v2.35.2 from `vendor/plotly.min.js`
(~4.4 MB). The resulting HTML is ~4.8 MB and completely self-contained: no
CDN fetch, no network access at open-time, no external `<script>` / `<link>`
tags.

If you ever need to re-download or upgrade:

```bash
mkdir -p vendor
curl -fsSL https://cdn.plot.ly/plotly-2.35.2.min.js -o vendor/plotly.min.js
```

If `vendor/plotly.min.js` is missing, `build_interactive.py` exits with a
friendly error containing the curl command above.

---

## Setup

```bash
# one-time environment setup — uv reads pyproject.toml and installs deps
uv sync
```

That's it. No other system packages, no Node, no npm.

---

## Usage

### 1. Generate the interactive page

```bash
uv run python build_interactive.py
```

Writes `line_search_interactive.html` (≈ 290 KB).

### 2. Open it

```bash
xdg-open line_search_interactive.html       # Linux
open line_search_interactive.html           # macOS
start line_search_interactive.html          # Windows
```

Or drag-and-drop the file onto any browser window.

---

## Build-time configuration (CLI flags)

`build_interactive.py` accepts command-line flags. Run
`uv run python build_interactive.py --help` for the authoritative list.

| Flag          | Default | Description                                                             |
|---------------|---------|-------------------------------------------------------------------------|
| `--n-iter`    | `30`    | Max outer iterations to simulate. Matches `K` in GNSMsg (default 30).   |
| `--seed`      | `17`    | RNG seed for direction perturbations. Change for a different trajectory.|
| `--start-x`   | `1.22`  | Starting x coordinate (voltage-like, clamped to [0.75, 1.20]).          |
| `--start-y`   | `2.55`  | Starting y coordinate (angle-like, wrapped to [−π, π]).                 |
| `-o, --output`| `line_search_interactive.html` | Output path for the generated HTML.                    |

Examples:

```bash
# default: 30 iterations, matching GNSMsg K=30
uv run python build_interactive.py

# longer trajectory
uv run python build_interactive.py --n-iter 50

# different starting point + seed
uv run python build_interactive.py --seed 3 --start-x 0.90 --start-y -0.5

# write to a custom location
uv run python build_interactive.py --n-iter 40 -o dist/demo.html
```

> **Why is this a build step rather than something the HTML controls?**
> Simulating `F`, gradients, and the five trial evaluations per iteration is
> done in Python once at build time and the full iteration record is embedded
> in the HTML as JSON. This keeps the HTML fast, self-contained, and
> dependency-free. At runtime the browser only has to render — not simulate.

---

## Runtime controls (in the browser)

### Buttons

| Button     | Action                                                          |
|------------|-----------------------------------------------------------------|
| **Play**   | Auto-advance through sub-steps and iterations.                  |
| **Step →** | Advance one sub-step (pauses Play).                             |
| **← Back** | Rewind one sub-step.                                            |
| **Reset**  | Jump to iteration 1, intro step.                                |
| **Iso / Top / Side / Front view** | Snap the 3D camera to a preset angle.     |

### Sliders

| Slider                | Range   | Effect                                                 |
|-----------------------|---------|--------------------------------------------------------|
| Iteration             | 1 … N   | Jump to an iteration (resets its sub-step to intro).   |
| Sub-step              | 0 … 6   | 0 = intro, 1…5 = reveal trials, 6 = commit.            |
| Trajectory length     | 2 … N   | How many of the precomputed iterations are scrubbable. |
| Play speed            | 150 ms … 1800 ms | Delay between Play frames.                    |
| Surface opacity       | 25 % … 100 % | Make the surface see-through.                     |

### Colormap selector

Viridis / Plasma / Inferno / Cividis / Turbo / Magma / Jet.

### Keyboard shortcuts

| Key              | Action                  |
|------------------|-------------------------|
| `Space`          | Play / Pause            |
| `→`              | Step forward            |
| `←`              | Step back               |
| `R`              | Reset to iteration 1    |

### Mouse / trackpad

- **Drag** — rotate the 3D scene.
- **Scroll / pinch** — zoom in/out.
- **Right-drag** — pan.

Auto-paused Play: while you drag, scroll, or touch the 3D plot, playback
transparently pauses so your view change isn't interrupted by restyle
updates. It auto-resumes the instant you release.

---

## How the simulation works

For each outer iteration `k`:

1. Compute a proposed descent direction `d` as a normalized gradient step
   with mild random rotation and occasional deliberate overshoot — this
   simulates an imperfect learned step that may not be a true descent
   direction.
2. For each candidate step size `α ∈ {1.0, 0.5, 0.25, 0.125, 0.0625}`:
   - Build a candidate `(x_try, y_try) = clamp(x + α·dx, [0.75, 1.2]) ,
     wrap(y + α·dy)`.
   - Evaluate `F(x_try, y_try)`.
3. **Primary rule** — accept the first α (largest) that satisfies
   the sufficient-decrease condition
   `F(x_try) ≤ (1 − c₁·α)·F₀`  with c₁ = 1e-4.
4. **Fallback** — if no α passes the primary rule but the smallest α
   (0.0625) still reduces `F`, use it.
5. **Reject** — otherwise stay in place; after two consecutive rejections
   the simulation terminates early (treated as converged).

The commitment decisions, F values, and trial coordinates are serialized to
JSON and embedded in the HTML. The browser only reads that record as it
scrubs; no re-simulation occurs at runtime.

---

## The surrogate landscape

`F(x, y)` in `build_interactive.py` is intentionally **non-convex**:

- a deep global well near `(1.05, 0.3)`;
- a shallower local well near `(0.83, −1.8)`;
- a saddle ridge between them;
- an outer quadratic bowl keeping the domain bounded;
- a sinusoidal ripple mimicking angle-dependent mismatch structure.

Non-convexity is intentional and faithful: the real power-flow mismatch
`‖S_set − V·(Y·V)*‖∞` is non-convex in `(v, θ)` because sinusoidal angle
terms and bilinear `vᵢ·vⱼ` products admit multiple equilibria. A backtracking
line-search is exactly what safeguards a proposed step that may not be a
true descent direction.

To try a different shape, edit the `F(x, y)` function near the top of
`build_interactive.py`, then rebuild.

---

## Connection to `GNSMsg_SelfAttention_linesearch.py`

The Python module `GNSMsg_SelfAttention_linesearch.py` in this repo defines a
physics-informed GNN that runs an outer loop of `K = 30` Newton-like updates
on voltage magnitudes `v` and angles `θ`. Each outer iteration accepts a
learned step `(dv, dθ)` through a backtracking safeguard over the same five
α values, the same clamp/wrap constraints, and the same `c₁ = 1e-4` test.

The visualization reproduces that decision logic on a 2D surrogate so the
geometry is viewable. The surrogate is not a physical model — it exists
only to make the line-search dynamics perceptible.

---

## Customizing

| Want to change …                          | Edit                                         |
|-------------------------------------------|----------------------------------------------|
| Number of iterations, seed, start point   | CLI flags — no code edit.                    |
| The landscape shape                       | `F(x, y)` in `build_interactive.py`.         |
| The candidate α set                       | `ALPHAS` in `build_interactive.py`.          |
| The sufficient-decrease constant `c₁`     | `C1` in `build_interactive.py`.              |
| The clamp bounds / angle wrap             | `V_MIN`, `V_MAX`, `clamp_wrap()`.            |
| Marker sizes / colors                     | The Plotly trace definitions inside `HTML_TEMPLATE`. |
| Camera presets                            | `setCam(...)` / the `*Btn.addEventListener` block.   |

After any Python edit, rerun `uv run python build_interactive.py`.

---

## Legacy artifacts

These predate the interactive page and are kept for reference:

- `line_search_plot.py` → `line_search_plot.png`
  A static 2D contour plot styled after the original reference image
  (`1000030164.png`). Run: `uv run python line_search_plot.py`.

- `line_search_animation.py` → `line_search_animation.gif`
  A 3D matplotlib animation saved as a GIF. Shares the same backtracking
  logic but the camera angle is baked in. Run:
  `uv run python line_search_animation.py`.

Neither is needed by `build_interactive.py`. You can delete both scripts and
their outputs if you only want the interactive page.

---
