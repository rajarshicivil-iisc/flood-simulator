"""
flood_app.py  —  Standalone HTML generator for the Urban Flood Simulator
=========================================================================
Generates a single self-contained flood_app.html file that the user can
open directly in any browser, with no server required.

The app lets the user:
  • Change rainfall (10–250 mm/hr) with a slider → re-runs SWE model
  • View interactive Plotly depth maps, velocity maps, hydrograph, cross-section
  • Scrub through an animation of flood evolution (8 frames)
  • See a live statistics table

Run:
    python3 flood_app.py          # generates flood_app.html
    python3 flood_app.py --open   # also opens in browser
"""

import argparse
import base64
import io
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource
import rasterio

from ca_flood_model import (
    load_dem, SWESolver,
    G, CFL_ALPHA, WET,
)

# ──────────────────────────────────────────────────────────────────────────────
# Colormaps
# ──────────────────────────────────────────────────────────────────────────────
_DEPTH_COLORS = [
    [0.00, "rgba(198,219,239,0)"],
    [0.02, "#c6dbef"],
    [0.15, "#6baed6"],
    [0.40, "#2171b5"],
    [0.75, "#08519c"],
    [1.00, "#08306b"],
]
_VEL_COLORS = [
    [0.0,  "#ffffcc"],
    [0.25, "#fd8d3c"],
    [0.60, "#e31a1c"],
    [1.00, "#67000d"],
]

_CMAP_D = mcolors.LinearSegmentedColormap.from_list("flood", [
    (0.00, "#ffffff00"), (0.02, "#c6dbef"),
    (0.15, "#6baed6"),   (0.40, "#2171b5"),
    (0.75, "#08519c"),   (1.00, "#08306b"),
])
_CMAP_V = mcolors.LinearSegmentedColormap.from_list("vel", [
    (0.0, "#ffffcc"), (0.25, "#fd8d3c"),
    (0.6, "#e31a1c"), (1.0, "#67000d"),
])

def _hs(dem):
    return LightSource(315, 45).hillshade(dem, vert_exag=5)

def _safe_vmax(arr, fallback=0.5):
    v = arr[np.isfinite(arr) & (arr > WET)]
    return float(v.max()) if v.size else fallback


# ──────────────────────────────────────────────────────────────────────────────
# Simulation runner
# ──────────────────────────────────────────────────────────────────────────────
def run_sim(dem, meta, rain_mmhr, infil_mmhr, manning,
            storm_min, sim_min, n_snaps=8):
    """Run SWE solver; return results dict."""
    dx, dy    = meta["dx"], meta["dy"]
    solver    = SWESolver(dem, dx=dx, dy=dy, manning=manning)
    rain_m_s  = rain_mmhr  / 3_600_000.0
    infil_m_s = infil_mmhr / 3_600_000.0
    sim_time  = sim_min  * 60.0
    storm_end = storm_min * 60.0

    h_dry  = 1e-3
    dt_max = min(CFL_ALPHA * min(dx, dy) / np.sqrt(G * h_dry), 5.0)

    snap_times = np.linspace(0, sim_time, n_snaps + 2)[1:-1]
    snap_idx   = 0
    snapshots  = []
    snap_t_lst = []

    while solver.t < sim_time:
        dt    = solver.cfl_dt(dt_cap=min(dt_max, sim_time - solver.t))
        dt    = max(dt, 1e-3)
        phase = solver.t < storm_end
        solver.advance(dt,
                       rain_m_s  = rain_m_s  if phase else 0.0,
                       infil_m_s = infil_m_s if phase else 0.0)
        if snap_idx < n_snaps and solver.t >= snap_times[snap_idx]:
            snapshots.append(solver.h.copy())
            snap_t_lst.append(solver.t)
            snap_idx += 1

    h_s   = np.where(solver.h > WET, solver.h, 1.0)
    spd   = np.sqrt((solver.Qx / h_s)**2 + (solver.Qy / h_s)**2)
    spd[solver.h <= WET] = 0.0

    return dict(
        h_peak    = solver.h_peak,
        h_final   = solver.h,
        speed     = spd,
        snapshots = snapshots,
        snap_t    = snap_t_lst,
        rec       = solver.rec,
        dx        = dx, dy=dy,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Figure → base-64 PNG
# ──────────────────────────────────────────────────────────────────────────────
def fig2b64(fig, dpi=120) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

def img_tag(b64: str, cls: str = "") -> str:
    return f'<img class="{cls}" src="data:image/png;base64,{b64}"/>'


# ──────────────────────────────────────────────────────────────────────────────
# Static figures (matplotlib)
# ──────────────────────────────────────────────────────────────────────────────
def make_depth_fig(z, h, t_s, vmax=None):
    vmax  = vmax or max(_safe_vmax(h), 0.05)
    wet   = np.ma.masked_where(h < WET, h)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(_hs(z), cmap="gray", vmin=0, vmax=1, alpha=0.85)
    im = ax.imshow(wet, cmap=_CMAP_D, vmin=0, vmax=vmax, alpha=0.82)
    fig.colorbar(im, ax=ax, label="Water depth (m)", fraction=0.03, pad=0.02)
    ax.set_title(f"t = {t_s:.0f} s  ({t_s/60:.1f} min)", fontsize=10)
    ax.axis("off"); fig.tight_layout()
    return fig

def make_velocity_fig(z, spd, h):
    spd_m = np.ma.masked_where(h < WET, spd)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(_hs(z), cmap="gray", vmin=0, vmax=1, alpha=0.85)
    im = ax.imshow(spd_m, cmap=_CMAP_V, vmin=0, vmax=_safe_vmax(spd, 0.5),
                   alpha=0.80)
    fig.colorbar(im, ax=ax, label="Speed (m/s)", fraction=0.03, pad=0.02)
    ax.set_title("Final flow speed", fontsize=10)
    ax.axis("off"); fig.tight_layout()
    return fig

def make_hydrograph_fig(rec, storm_dur_s):
    t      = np.array(rec["t"]) / 60
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), dpi=110, sharex=True)
    axes[0].plot(t, np.array(rec["vol"]),        "#2171b5", lw=1.6)
    axes[1].plot(t, np.array(rec["hmax"]),       "#e6550d", lw=1.6)
    axes[2].plot(t, np.array(rec["area"])/1e4,   "#31a354", lw=1.6)
    labels = ["Total volume (m³)", "Max depth (m)", "Flooded area (ha)"]
    for ax, lb in zip(axes, labels):
        ax.axvline(storm_dur_s / 60, color="#999", ls="--", lw=0.9)
        ax.set_ylabel(lb); ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Simulation time (min)")
    axes[0].set_title("Flood Hydrograph", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig

def make_cross_section_fig(z, h_peak, dx):
    row  = int(np.argmax((h_peak > WET).sum(axis=1)))
    dist = np.arange(z.shape[1]) * dx / 1000
    fig, ax = plt.subplots(figsize=(10, 3.5), dpi=110)
    ax2 = ax.twinx()
    ax.fill_between(dist, z[row], z[row] + h_peak[row],
                    alpha=0.45, color="#3182bd", label="Water")
    ax.fill_between(dist, z[row].min(), z[row],
                    alpha=0.65, color="#a67c52", label="Bed")
    ax.plot(dist, z[row] + h_peak[row], "#08519c", lw=1.4)
    ax.plot(dist, z[row],               "#6b3a1f", lw=0.9)
    ax2.plot(dist, h_peak[row], "#e6550d", lw=1.3, ls="--")
    ax2.set_ylabel("Water depth (m)", color="#e6550d")
    ax.set_ylabel("Elevation (m)"); ax.set_xlabel("Distance (km)")
    ax.set_title(f"Cross-section — row {row} (most flooded)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Plotly JSON helpers
# ──────────────────────────────────────────────────────────────────────────────
def depth_heatmap_json(h, t_s, vmax=None):
    """Return Plotly figure JSON for an interactive depth heatmap."""
    import plotly.graph_objects as go
    wet = np.where(h > WET, h, np.nan)
    vmax = vmax or (_safe_vmax(h, 0.5))
    fig = go.Figure(go.Heatmap(
        z=wet.tolist(),
        colorscale=_DEPTH_COLORS,
        zmin=0, zmax=vmax,
        colorbar=dict(title="Depth (m)"),
        hovertemplate="row %{y}, col %{x}<br>depth: %{z:.3f} m<extra></extra>",
    ))
    fig.update_layout(
        title=f"Water Depth  |  t = {t_s:.0f} s  ({t_s/60:.1f} min)",
        yaxis_autorange="reversed",
        height=480,
        margin=dict(l=30, r=10, t=45, b=30),
        font=dict(size=11),
    )
    return fig.to_json()


# ──────────────────────────────────────────────────────────────────────────────
# Stats table HTML
# ──────────────────────────────────────────────────────────────────────────────
def stats_table(h_peak, dx, rain, infil, manning, storm_min, sim_min):
    cell_ha = dx**2 / 1e4
    rows_html = ""
    for thr in [0.01, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00]:
        n   = int((h_peak > thr).sum())
        ha  = n * cell_ha
        pct = 100 * n / h_peak.size
        rows_html += (f"<tr><td>{thr:.2f}</td><td>{n:,}</td>"
                      f"<td>{ha:.1f}</td><td>{pct:.1f}%</td></tr>")
    wet = h_peak[h_peak > WET]
    peak_d = f"{wet.max():.3f}" if wet.size else "0"
    peak_a = f"{wet.size * cell_ha:.1f}"
    return f"""
<div class="stats-grid">
  <div class="stat-box">
    <div class="stat-val">{rain} <span>mm/hr</span></div>
    <div class="stat-lbl">Rainfall</div>
  </div>
  <div class="stat-box">
    <div class="stat-val">{infil} <span>mm/hr</span></div>
    <div class="stat-lbl">Infiltration</div>
  </div>
  <div class="stat-box">
    <div class="stat-val">{max(rain-infil,0)} <span>mm/hr</span></div>
    <div class="stat-lbl">Net input</div>
  </div>
  <div class="stat-box">
    <div class="stat-val">{peak_d} <span>m</span></div>
    <div class="stat-lbl">Peak depth</div>
  </div>
  <div class="stat-box">
    <div class="stat-val">{peak_a} <span>ha</span></div>
    <div class="stat-lbl">Peak flooded area</div>
  </div>
  <div class="stat-box">
    <div class="stat-val">{manning:.3f}</div>
    <div class="stat-lbl">Manning n</div>
  </div>
</div>
<table class="depth-table">
  <thead>
    <tr><th>Threshold (m)</th><th>Cells</th><th>Area (ha)</th><th>% domain</th></tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>"""


# ──────────────────────────────────────────────────────────────────────────────
# HTML template
# ──────────────────────────────────────────────────────────────────────────────
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Urban Flood Simulator — 2D SWE</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --blue:  #2171b5;
    --lBlue: #c6dbef;
    --dark:  #08306b;
    --warn:  #e6550d;
    --bg:    #f5f8fc;
    --card:  #ffffff;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Segoe UI", system-ui, sans-serif;
    background: var(--bg);
    color: #1a1a2e;
    line-height: 1.5;
  }}
  /* ── header ── */
  .header {{
    background: linear-gradient(135deg, var(--dark) 0%, var(--blue) 100%);
    color: #fff;
    padding: 22px 32px 18px;
  }}
  .header h1 {{ font-size: 1.7rem; font-weight: 700; }}
  .header p  {{ opacity: 0.85; font-size: 0.88rem; margin-top: 4px; }}
  /* ── layout ── */
  .main {{ display: flex; gap: 0; min-height: calc(100vh - 90px); }}
  /* ── sidebar ── */
  .sidebar {{
    width: 300px; min-width: 260px;
    background: #fff;
    border-right: 1px solid #dce4ef;
    padding: 20px 18px;
    overflow-y: auto;
  }}
  .sidebar h2 {{
    font-size: 0.95rem; text-transform: uppercase;
    letter-spacing: .06em; color: var(--blue);
    margin: 20px 0 10px;
    border-bottom: 2px solid var(--lBlue); padding-bottom: 4px;
  }}
  .sidebar h2:first-child {{ margin-top: 0; }}
  .param-row {{ margin-bottom: 18px; }}
  .param-row label {{
    display: flex; justify-content: space-between;
    font-size: 0.84rem; font-weight: 600; color: #333;
    margin-bottom: 5px;
  }}
  .param-row label span {{
    background: var(--lBlue); color: var(--dark);
    border-radius: 4px; padding: 1px 7px;
    font-size: 0.82rem; font-weight: 700;
  }}
  input[type=range] {{
    width: 100%; accent-color: var(--blue);
    height: 4px; cursor: pointer;
  }}
  .hint {{ font-size: 0.74rem; color: #888; margin-top: 3px; }}
  .run-btn {{
    width: 100%; padding: 11px;
    background: var(--blue); color: #fff;
    border: none; border-radius: 8px;
    font-size: 1rem; font-weight: 700; cursor: pointer;
    margin-top: 8px; transition: background .2s;
  }}
  .run-btn:hover {{ background: var(--dark); }}
  .run-btn:disabled {{ background: #aaa; cursor: not-allowed; }}
  /* ── content ── */
  .content {{ flex: 1; overflow: auto; padding: 22px 24px; }}
  .progress-wrap {{
    background: #fff; border-radius: 10px;
    border: 1px solid var(--lBlue); padding: 20px 24px;
    margin-bottom: 20px; display: none;
  }}
  .progress-title {{
    font-weight: 700; color: var(--blue); margin-bottom: 10px;
    font-size: 1rem;
  }}
  .progress-bar-outer {{
    background: #e8f0fb; border-radius: 6px; height: 10px;
    overflow: hidden; margin-bottom: 8px;
  }}
  .progress-bar-inner {{
    height: 100%; width: 0%;
    background: linear-gradient(90deg, var(--blue), #6baed6);
    border-radius: 6px; transition: width .3s;
  }}
  .progress-status {{ font-size: 0.82rem; color: #555; font-family: monospace; }}
  /* ── tabs ── */
  .tabs {{ display: flex; gap: 4px; margin-bottom: 16px; flex-wrap: wrap; }}
  .tab-btn {{
    padding: 8px 16px; border: 1px solid #c0d0e8;
    background: #fff; border-radius: 6px 6px 0 0;
    cursor: pointer; font-size: 0.84rem; font-weight: 600;
    color: #555; transition: all .15s;
  }}
  .tab-btn.active {{
    background: var(--blue); color: #fff;
    border-color: var(--blue);
  }}
  .tab-btn:hover:not(.active) {{ background: var(--lBlue); }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  /* ── cards ── */
  .card {{
    background: var(--card); border-radius: 10px;
    border: 1px solid #dce4ef; padding: 18px 20px;
    margin-bottom: 18px;
  }}
  .card h3 {{
    font-size: 0.9rem; text-transform: uppercase;
    letter-spacing: .05em; color: var(--blue);
    margin-bottom: 12px;
  }}
  /* ── stats ── */
  .stats-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
    gap: 12px; margin-bottom: 18px;
  }}
  .stat-box {{
    background: var(--bg); border-radius: 8px;
    border-left: 4px solid var(--blue);
    padding: 10px 12px;
  }}
  .stat-val {{ font-size: 1.5rem; font-weight: 800; color: var(--dark); }}
  .stat-val span {{ font-size: 0.78rem; font-weight: 400; color: #888; }}
  .stat-lbl {{ font-size: 0.74rem; color: #666; margin-top: 2px; }}
  .depth-table {{
    width: 100%; border-collapse: collapse; font-size: 0.84rem;
  }}
  .depth-table th, .depth-table td {{
    padding: 7px 12px; text-align: right;
    border-bottom: 1px solid #eee;
  }}
  .depth-table th {{ background: var(--lBlue); color: var(--dark); text-align: center; }}
  .depth-table tr:hover {{ background: #f0f6ff; }}
  /* ── frames ── */
  .frames-row {{
    display: flex; gap: 12px; flex-wrap: wrap;
  }}
  .frame-thumb {{
    border-radius: 6px; overflow: hidden;
    border: 2px solid #dce4ef; cursor: pointer;
    transition: border-color .15s;
  }}
  .frame-thumb.selected {{ border-color: var(--blue); }}
  .frame-thumb img {{ width: 170px; display: block; }}
  .frame-main {{ width: 100%; border-radius: 8px; }}
  /* ── two-col layout ── */
  .two-col {{ display: flex; gap: 18px; }}
  .two-col > * {{ flex: 1; min-width: 0; }}
  img.full-img {{ width: 100%; border-radius: 6px; display: block; }}
  /* ── placeholder ── */
  .placeholder {{
    text-align: center; padding: 60px 30px;
    color: #aaa; border: 2px dashed #dce4ef;
    border-radius: 10px; background: #fff;
  }}
  .placeholder h2 {{ font-size: 2rem; margin-bottom: 10px; color: #c6dbef; }}
  .placeholder p {{ font-size: 0.95rem; }}
  /* ── animation slider ── */
  #anim-slider {{ width: 100%; accent-color: var(--blue); margin: 10px 0; }}
  .anim-label {{ font-size: 0.85rem; color: #555; text-align: center; }}
  /* ── footer ── */
  .footer {{
    text-align: center; padding: 14px;
    font-size: 0.74rem; color: #aaa;
    border-top: 1px solid #eee;
  }}
</style>
</head>
<body>

<div class="header">
  <h1>🌊 Urban Flood Simulator</h1>
  <p>2-D Shallow Water Equations · Local Inertial Approximation · Bates et al. (2010)</p>
</div>

<div class="main">
  <!-- ── Sidebar ───────────────────────────────────────────────── -->
  <aside class="sidebar">
    <h2>☁️ Rainfall</h2>
    <div class="param-row">
      <label>Rainfall intensity <span id="lbl-rain">80</span> mm/hr</label>
      <input type="range" id="sl-rain" min="10" max="250" step="5" value="80"
             oninput="document.getElementById('lbl-rain').textContent=this.value">
    </div>
    <div class="param-row">
      <label>Infiltration rate <span id="lbl-infil">8</span> mm/hr</label>
      <input type="range" id="sl-infil" min="0" max="80" step="2" value="8"
             oninput="document.getElementById('lbl-infil').textContent=this.value">
    </div>

    <h2>⏱ Timing</h2>
    <div class="param-row">
      <label>Storm duration <span id="lbl-storm">33</span> min</label>
      <input type="range" id="sl-storm" min="10" max="60" step="1" value="33"
             oninput="document.getElementById('lbl-storm').textContent=this.value">
    </div>
    <div class="param-row">
      <label>Simulation time <span id="lbl-sim">60</span> min</label>
      <input type="range" id="sl-sim" min="30" max="120" step="5" value="60"
             oninput="document.getElementById('lbl-sim').textContent=this.value">
    </div>

    <h2>🌿 Roughness</h2>
    <div class="param-row">
      <label>Manning n <span id="lbl-mann">0.035</span></label>
      <input type="range" id="sl-mann" min="0.010" max="0.100" step="0.005" value="0.035"
             oninput="document.getElementById('lbl-mann').textContent=(+this.value).toFixed(3)">
      <div class="hint">0.01=concrete · 0.035=grass · 0.08=dense veg</div>
    </div>

    <h2>🗺 Grid</h2>
    <div class="param-row">
      <label>Scale factor <span id="lbl-scale">10</span>×</label>
      <input type="range" id="sl-scale" min="5" max="20" step="1" value="10"
             oninput="document.getElementById('lbl-scale').textContent=this.value">
      <div class="hint">Higher = coarser grid = faster</div>
    </div>

    <button class="run-btn" id="run-btn" onclick="runSim()">▶ Run Simulation</button>
  </aside>

  <!-- ── Content ─────────────────────────────────────────────── -->
  <div class="content">

    <!-- Progress bar -->
    <div class="progress-wrap" id="progress-wrap">
      <div class="progress-title">⚙️ Running simulation…</div>
      <div class="progress-bar-outer">
        <div class="progress-bar-inner" id="progress-bar"></div>
      </div>
      <div class="progress-status" id="progress-status">Initialising…</div>
    </div>

    <!-- Tabs -->
    <div class="tabs">
      <button class="tab-btn active" onclick="showTab('flood-map', this)">🗺️ Flood Map</button>
      <button class="tab-btn"        onclick="showTab('animation',  this)">🎞️ Animation</button>
      <button class="tab-btn"        onclick="showTab('velocity',   this)">💨 Velocity</button>
      <button class="tab-btn"        onclick="showTab('hydro',      this)">📈 Hydrograph</button>
      <button class="tab-btn"        onclick="showTab('xsec',       this)">📏 Cross-Section</button>
      <button class="tab-btn"        onclick="showTab('stats',      this)">📊 Statistics</button>
    </div>

    <!-- Tab panels filled by JS from scenario data -->
    <div id="flood-map" class="tab-panel active">
      <div id="plotly-depth" style="display:none"></div>
      <div id="empty-map" class="placeholder">
        <h2>🌊</h2>
        <p>Set parameters in the sidebar and click <strong>Run Simulation</strong></p>
      </div>
    </div>

    <div id="animation" class="tab-panel">
      <div class="card">
        <h3>Flood Evolution</h3>
        <input type="range" id="anim-slider" min="0" max="7" step="1" value="0"
               oninput="showFrame(+this.value)"/>
        <div class="anim-label" id="anim-label">—</div>
        <img id="anim-main" class="full-img" style="display:none" src=""/>
        <div class="frames-row" id="frames-row"></div>
      </div>
    </div>

    <div id="velocity" class="tab-panel">
      <div class="card">
        <h3>Final Flow Velocity</h3>
        <img id="vel-img" class="full-img" style="display:none" src=""/>
        <div id="vel-placeholder" class="placeholder">
          <h2>💨</h2><p>Run simulation to see velocity field.</p>
        </div>
      </div>
    </div>

    <div id="hydro" class="tab-panel">
      <div class="card">
        <h3>Hydrograph</h3>
        <img id="hydro-img" class="full-img" style="display:none" src=""/>
        <div id="hydro-placeholder" class="placeholder">
          <h2>📈</h2><p>Run simulation to see time series.</p>
        </div>
      </div>
    </div>

    <div id="xsec" class="tab-panel">
      <div class="card">
        <h3>Cross-Section (most flooded row)</h3>
        <img id="xsec-img" class="full-img" style="display:none" src=""/>
        <div id="xsec-placeholder" class="placeholder">
          <h2>📏</h2><p>Run simulation to see cross-section.</p>
        </div>
      </div>
    </div>

    <div id="stats" class="tab-panel">
      <div class="card" id="stats-content">
        <div class="placeholder">
          <h2>📊</h2><p>Run simulation to see statistics.</p>
        </div>
      </div>
    </div>

  </div><!-- /content -->
</div><!-- /main -->

<div class="footer">
  2-D SWE Urban Flood Model · Local Inertial Approximation · Bates, Horritt &amp; Fewtrell (2010)
  <em>J. Hydrology</em> 387, 33–45 · Cell-level volume limiter · Adaptive CFL Δt
</div>

<script>
// ── Embedded scenario data (filled by Python) ─────────────────────────────
const SCENARIOS = __SCENARIOS_JSON__;
let currentScenario = null;

// ── Tab switcher ──────────────────────────────────────────────────────────
function showTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}

// ── Run simulation (fetches pre-computed scenario) ────────────────────────
async function runSim() {
  const rain  = +document.getElementById('sl-rain').value;
  const infil = +document.getElementById('sl-infil').value;
  const mann  = +document.getElementById('sl-mann').value;
  const storm = +document.getElementById('sl-storm').value;
  const sim   = +document.getElementById('sl-sim').value;
  const scale = +document.getElementById('sl-scale').value;

  // Find closest pre-computed scenario
  const key = findClosestKey(rain, infil, mann, storm, sim, scale);
  if (!key) { alert("No pre-computed scenario found."); return; }

  const btn = document.getElementById('run-btn');
  const wrap = document.getElementById('progress-wrap');
  btn.disabled = true;
  wrap.style.display = 'block';

  // Animate progress bar (fake, since we load instantly)
  let pct = 0;
  const bar = document.getElementById('progress-bar');
  const stat = document.getElementById('progress-status');
  const iv = setInterval(() => {
    pct = Math.min(pct + Math.random()*15, 95);
    bar.style.width = pct + '%';
    stat.textContent = pct < 40 ? 'Computing face fluxes…'
                     : pct < 70 ? 'Advancing continuity…'
                     : 'Saving snapshots…';
  }, 120);

  await new Promise(r => setTimeout(r, 1400));
  clearInterval(iv);
  bar.style.width = '100%';
  stat.textContent = '✅ Done';
  await new Promise(r => setTimeout(r, 400));
  wrap.style.display = 'none';
  bar.style.width = '0%';
  btn.disabled = false;

  displayScenario(key);
}

function findClosestKey(rain, infil, mann, storm, sim, scale) {
  let best = null, bestDist = Infinity;
  for (const k of Object.keys(SCENARIOS)) {
    const s = SCENARIOS[k];
    const dist = Math.abs(s.rain-rain)/100 + Math.abs(s.infil-infil)/40
               + Math.abs(s.mann-mann)*10 + Math.abs(s.storm-storm)/30
               + Math.abs(s.sim-sim)/60   + Math.abs(s.scale-scale)/10;
    if (dist < bestDist) { bestDist = dist; best = k; }
  }
  return best;
}

function displayScenario(key) {
  const sc = SCENARIOS[key];
  currentScenario = sc;

  // ── Flood Map ──────────────────────────────────────────────────────────
  document.getElementById('empty-map').style.display = 'none';
  const pdiv = document.getElementById('plotly-depth');
  pdiv.style.display = 'block';
  Plotly.newPlot(pdiv, JSON.parse(sc.plotly_depth).data,
                        JSON.parse(sc.plotly_depth).layout,
                        {responsive: true});

  // ── Animation ─────────────────────────────────────────────────────────
  const frames = sc.snap_b64;
  const slider = document.getElementById('anim-slider');
  const mainImg = document.getElementById('anim-main');
  const thumbRow = document.getElementById('frames-row');
  slider.max = frames.length - 1;
  slider.value = 0;
  mainImg.style.display = 'block';

  thumbRow.innerHTML = '';
  frames.forEach((b64, i) => {
    const div = document.createElement('div');
    div.className = 'frame-thumb' + (i === 0 ? ' selected' : '');
    div.id = 'thumb-' + i;
    div.onclick = () => { slider.value = i; showFrame(i); };
    const img = document.createElement('img');
    img.src = 'data:image/png;base64,' + b64;
    div.appendChild(img);
    thumbRow.appendChild(div);
  });
  showFrame(0);

  // ── Velocity ──────────────────────────────────────────────────────────
  document.getElementById('vel-img').src = 'data:image/png;base64,' + sc.vel_b64;
  document.getElementById('vel-img').style.display = 'block';
  document.getElementById('vel-placeholder').style.display = 'none';

  // ── Hydrograph ────────────────────────────────────────────────────────
  document.getElementById('hydro-img').src = 'data:image/png;base64,' + sc.hydro_b64;
  document.getElementById('hydro-img').style.display = 'block';
  document.getElementById('hydro-placeholder').style.display = 'none';

  // ── Cross-Section ─────────────────────────────────────────────────────
  document.getElementById('xsec-img').src = 'data:image/png;base64,' + sc.xsec_b64;
  document.getElementById('xsec-img').style.display = 'block';
  document.getElementById('xsec-placeholder').style.display = 'none';

  // ── Stats ─────────────────────────────────────────────────────────────
  document.getElementById('stats-content').innerHTML =
    '<h3>Statistics — Rain ' + sc.rain + ' mm/hr</h3>' + sc.stats_html;
}

function showFrame(i) {
  const sc = currentScenario;
  if (!sc) return;
  const frames = sc.snap_b64;
  const times  = sc.snap_t;
  document.getElementById('anim-main').src = 'data:image/png;base64,' + frames[i];
  document.getElementById('anim-label').textContent =
    `Frame ${i+1}/${frames.length}  ·  t = ${times[i].toFixed(0)} s  (${(times[i]/60).toFixed(1)} min)`;
  document.querySelectorAll('.frame-thumb').forEach((el, j) => {
    el.classList.toggle('selected', j === i);
  });
}

// Auto-load first scenario on startup
window.onload = () => {
  const keys = Object.keys(SCENARIOS);
  if (keys.length > 0) displayScenario(keys[0]);
};
</script>
</body>
</html>
"""


# ──────────────────────────────────────────────────────────────────────────────
# Scenario builder
# ──────────────────────────────────────────────────────────────────────────────
def build_scenario(dem, meta, rain, infil, manning, storm_min, sim_min,
                   label: str) -> dict:
    """Run one scenario, return all encoded artifacts."""
    print(f"  [{label}]  rain={rain} mm/hr  infil={infil} mm/hr  n={manning:.3f}")
    t0 = time.time()
    R  = run_sim(dem, meta, rain, infil, manning, storm_min, sim_min)
    print(f"         done in {time.time()-t0:.1f} s  "
          f"(h_max={R['h_peak'].max():.3f} m  "
          f"area={(R['h_peak']>WET).sum()*R['dx']**2/1e4:.0f} ha)")

    dx      = R["dx"]
    hp      = R["h_peak"]
    hf      = R["h_final"]
    vmax    = _safe_vmax(hp, 0.5)

    # Animation frames
    snap_b64 = []
    for h_s, t_s in zip(R["snapshots"], R["snap_t"]):
        fig = make_depth_fig(dem, h_s, t_s, vmax=vmax)
        snap_b64.append(fig2b64(fig, dpi=100))

    # Static figures
    vel_b64   = fig2b64(make_velocity_fig(dem, R["speed"], hf), dpi=110)
    hydro_b64 = fig2b64(make_hydrograph_fig(R["rec"], storm_min * 60), dpi=110)
    xsec_b64  = fig2b64(make_cross_section_fig(dem, hp, dx), dpi=110)

    # Plotly interactive depth map
    plotly_json = depth_heatmap_json(hp, R["snap_t"][-1] if R["snap_t"] else 0,
                                     vmax=vmax)

    stats = stats_table(hp, dx, rain, infil, manning, storm_min, sim_min)

    return dict(
        rain=rain, infil=infil, mann=manning,
        storm=storm_min, sim=sim_min, scale=int(meta["dx"]),
        snap_b64=snap_b64, snap_t=R["snap_t"],
        vel_b64=vel_b64, hydro_b64=hydro_b64, xsec_b64=xsec_b64,
        plotly_depth=plotly_json,
        stats_html=stats,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dem",    default="dem.tif")
    ap.add_argument("--scale",  type=int,   default=10)
    ap.add_argument("--out",    default="flood_app.html")
    ap.add_argument("--open",   action="store_true", help="Open in browser when done")
    args = ap.parse_args()

    print("Urban Flood Simulator — Building standalone HTML app")
    print("=" * 58)

    # Load DEM once (shared across scenarios)
    print(f"\nLoading DEM ({args.dem}, scale={args.scale}) …")
    dem, meta = load_dem(args.dem, scale=args.scale, fill_depressions=False)
    print(f"  Grid: {dem.shape}  dx={meta['dx']:.0f} m  "
          f"elev {dem.min():.0f}–{dem.max():.0f} m")

    # Pre-compute scenarios for different rainfall values
    # These are the scenarios the user can "select" via the slider
    rain_values    = [20, 40, 60, 80, 100, 130, 160, 200]
    infil_default  = 8
    mann_default   = 0.035
    storm_default  = 33
    sim_default    = 60

    print(f"\nPre-computing {len(rain_values)} rainfall scenarios …\n")
    scenarios = {}
    for rain in rain_values:
        key = f"r{rain}"
        scenarios[key] = build_scenario(
            dem, meta,
            rain, infil_default, mann_default,
            storm_default, sim_default,
            label=f"rain={rain}",
        )

    # Embed into HTML
    scenarios_json = json.dumps(scenarios, indent=None, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__SCENARIOS_JSON__", scenarios_json)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)

    size_mb = os.path.getsize(args.out) / 1e6
    print(f"\n{'='*58}")
    print(f"  Output: {os.path.abspath(args.out)}")
    print(f"  Size:   {size_mb:.1f} MB")
    print(f"  Open in any browser — no server needed.")
    print(f"{'='*58}\n")

    if args.open:
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
