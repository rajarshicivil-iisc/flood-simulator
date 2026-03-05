"""
Urban Flood Model — 2-D Shallow Water Equations (Local Inertial)
================================================================
Bates, P.D., Horritt, M.S., Fewtrell, T.J. (2010).
A simple inertial formulation of the shallow water equations for
efficient two-dimensional flood inundation modelling.
Journal of Hydrology 387, 33–45.

Governing equations
-------------------
Continuity:
    ∂h/∂t + ∂Q_x/∂x + ∂Q_y/∂y = r − f                         (1)

x-momentum (local inertial — advection neglected):
    ∂Q_x/∂t = −g h_f ∂η/∂x − g n² |Q_x| Q_x / h_f^(7/3)       (2)

y-momentum:
    ∂Q_y/∂t = −g h_f ∂η/∂y − g n² |Q_y| Q_y / h_f^(7/3)       (3)

Semi-implicit update (Bates 2010, eq. 11):
    Q^{n+1} = [Q^n − g h_f Δt (η_{i+1} − η_i)/Δx]             (4)
              / [1 + g n² |Q^n| Δt / h_f^(7/3)]

Flow depth at face (upwind rule):
    h_f = max(η_L, η_R) − max(z_L, z_R)                         (5)

CFL stability condition:
    Δt ≤ α · Δx / √(g · h_max),   α = 0.7                      (6)

Usage
-----
  python ca_flood_model.py [options]

  --dem       DEM GeoTIFF                (default: dem.tif)
  --rain      Rainfall  [mm/hr]          (default: 50)
  --infil     Infiltration [mm/hr]       (default: 10)
  --manning   Manning n                  (default: 0.03)
  --sim-time  Simulation length [s]      (default: 3600)
  --scale     DEM downsample factor      (default: 4)
  --sources   'row,col,Q_m3s;...'        (default: auto)
  --out       Output directory           (default: flood_output)
  --frames    Number of snapshot frames  (default: 12)
"""

import argparse
import os
import time
import warnings

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LightSource
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ── Physical constants ──────────────────────────────────────────────────────
G         = 9.81     # gravity                           [m s⁻²]
CFL_ALPHA = 0.70     # Courant number (Bates 2010 §3.2)
WET       = 1e-4     # wet / dry threshold               [m]


# ══════════════════════════════════════════════════════════════════════════════
# 1.  DEM utilities
# ══════════════════════════════════════════════════════════════════════════════

def priority_flood_fill(dem: np.ndarray) -> np.ndarray:
    """
    Fill closed depressions (sinks) using the Priority Flood algorithm
    (Wang & Liu 2006).  All cells are guaranteed to have a downhill path
    to the domain boundary, so water never ponds indefinitely.

    Time: O(n log n).  Returns a hydrologically conditioned DEM.
    """
    import heapq
    rows, cols = dem.shape
    filled     = np.full_like(dem, np.inf)
    visited    = np.zeros((rows, cols), dtype=bool)
    heap       = []

    # Seed with all border cells
    def push(r, c):
        if not visited[r, c]:
            visited[r, c] = True
            filled[r, c]  = dem[r, c]
            heapq.heappush(heap, (dem[r, c], r, c))

    for r in range(rows):
        push(r, 0); push(r, cols - 1)
    for c in range(1, cols - 1):
        push(0, c); push(rows - 1, c)

    while heap:
        elev, r, c = heapq.heappop(heap)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                visited[nr, nc] = True
                # Depression filling: neighbour cannot be lower than spillover
                filled[nr, nc]  = max(dem[nr, nc], filled[r, c])
                heapq.heappush(heap, (filled[nr, nc], nr, nc))

    return filled


def load_dem(path: str, scale: int = 1, fill_depressions: bool = False):
    """Load DEM, fill NoData, fill sinks, optionally coarsen."""
    with rasterio.open(path) as src:
        dem    = src.read(1).astype(np.float64)
        nodata = src.nodata
        meta   = dict(crs=src.crs, transform=src.transform,
                      res=src.res, bounds=src.bounds, nodata=nodata,
                      shape_orig=dem.shape)

    # Fill NoData
    if nodata is not None:
        bad = ~np.isfinite(dem) | (dem == nodata)
        if bad.any():
            tmp      = dem.copy()
            tmp[bad] = dem[~bad].mean()
            tmp      = uniform_filter(tmp, size=9)
            dem[bad] = tmp[bad]

    # Spatial coarsening
    if scale > 1:
        from scipy.ndimage import zoom
        dem               = zoom(dem, 1.0 / scale, order=1).astype(np.float64)
        ry, rx            = meta["res"]
        meta["res"]       = (ry * scale, rx * scale)
        meta["transform"] = from_bounds(*meta["bounds"],
                                         dem.shape[1], dem.shape[0])

    # Hydrological conditioning: fill closed depressions
    if fill_depressions:
        dem_raw   = dem.copy()
        dem       = priority_flood_fill(dem)
        n_filled  = (dem > dem_raw + 1e-6).sum()
        meta["n_cells_filled"] = int(n_filled)
        pct = 100.0 * n_filled / dem.size
        print(f"  Sink fill: {n_filled:,} cells raised  ({pct:.1f}% of domain)")

    meta["dx"]    = meta["res"][1]
    meta["dy"]    = meta["res"][0]
    meta["shape"] = dem.shape
    return dem, meta


# ══════════════════════════════════════════════════════════════════════════════
# 2.  SWE solver  (Bates 2010 local inertial)
# ══════════════════════════════════════════════════════════════════════════════

class SWESolver:
    """
    State arrays (all shape rows × cols):
      h   water depth            [m]
      Qx  unit discharge east    [m² s⁻¹]   (face between j and j+1)
      Qy  unit discharge south   [m² s⁻¹]   (face between i and i+1)
    """

    def __init__(self, dem: np.ndarray, dx: float, dy: float,
                 manning: float = 0.03):
        self.z   = dem.astype(np.float64)
        self.dx  = float(dx)
        self.dy  = float(dy)
        self.n   = float(manning)
        self.rows, self.cols = dem.shape

        self.h   = np.zeros_like(dem)
        self.Qx  = np.zeros_like(dem)
        self.Qy  = np.zeros_like(dem)

        self.t   = 0.0
        # Diagnostics stored per time step
        self.rec = dict(t=[], vol=[], hmax=[], area=[], dt=[])
        # Running maximum depth field
        self.h_peak = np.zeros_like(dem)

    # ── CFL time step  (eq. 6) ───────────────────────────────────────────────

    def cfl_dt(self, dt_cap: float = np.inf) -> float:
        h_max = float(self.h.max())
        if h_max < WET:
            return dt_cap
        return min(CFL_ALPHA * min(self.dx, self.dy) / np.sqrt(G * h_max),
                   dt_cap)

    # ── Face flux  (eqs. 2–4) ────────────────────────────────────────────────

    @staticmethod
    def _face_flux(Q: np.ndarray,
                   eta_L: np.ndarray, eta_R: np.ndarray,
                   z_L:   np.ndarray, z_R:   np.ndarray,
                   g: float, n: float, dt: float, ds: float) -> np.ndarray:
        """
        Update unit discharge at a set of cell interfaces.

        Parameters
        ----------
        Q       : Q^n at faces                  shape (M, N)
        eta_L/R : free surface η = z+h at left / right neighbour
        z_L/R   : bed elevation at left / right neighbour
        g, n, dt, ds : physical and numerical parameters

        Returns
        -------
        Q_new : Q^{n+1}                         shape (M, N)
        """
        # ── (5) Flow depth at face ─────────────────────────────────────────
        h_f = np.maximum(eta_L, eta_R) - np.maximum(z_L, z_R)
        wet = h_f > WET

        # ── Free-surface slope ─────────────────────────────────────────────
        deta = (eta_R - eta_L) / ds

        # ── (4) Semi-implicit momentum update ─────────────────────────────
        # Gravity term uses actual h_f (clamped only against division by 0)
        h_g   = np.where(wet, h_f, 1.0)          # gravity depth
        h_fri = np.where(wet, np.maximum(h_f, WET), 1.0)  # friction depth

        q_mag = np.abs(Q)
        denom = np.where(wet,
                         1.0 + g * n**2 * q_mag * dt / h_fri**(7.0 / 3.0),
                         1.0)

        Q_new = np.where(wet,
                         (Q - g * h_g * dt * deta) / np.maximum(denom, 1e-14),
                         0.0)

        # ── Volume limiter: |Q| ≤ h_f · ds / dt ──────────────────────────
        # Uses actual h_f (not clamped) so cell cannot drain more than it holds
        q_max = np.where(wet, h_f * ds / dt, 0.0)
        Q_new = np.clip(Q_new, -q_max, q_max)

        return np.nan_to_num(Q_new, nan=0.0, posinf=0.0, neginf=0.0)

    # ── Single adaptive time step ────────────────────────────────────────────

    def advance(self, dt: float,
                rain_m_s:  float = 0.0,
                infil_m_s: float = 0.0,
                sources:   list | None = None):
        """
        Advance by dt seconds.  dt MUST satisfy CFL (eq. 6).

        Parameters
        ----------
        dt          : time step [s]
        rain_m_s    : rainfall rate  [m s⁻¹]
        infil_m_s   : infiltration rate [m s⁻¹]
        sources     : list of (row, col, Q_m3s) point inflows
        """
        dx, dy = self.dx, self.dy

        # ── Step 1: source terms ──────────────────────────────────────────
        net_rain = max(rain_m_s - infil_m_s, 0.0)
        if net_rain > 0.0:
            self.h += net_rain * dt

        if sources:
            for (r, c, Q) in sources:
                self.h[r, c] += Q * dt / (dx * dy)

        # ── Step 2: face fluxes  (eqs. 2–4) ──────────────────────────────
        eta = self.z + self.h

        self.Qx[:, :-1] = self._face_flux(
            self.Qx[:, :-1],
            eta[:, :-1], eta[:, 1:],
            self.z[:, :-1], self.z[:, 1:],
            G, self.n, dt, dx,
        )
        self.Qy[:-1, :] = self._face_flux(
            self.Qy[:-1, :],
            eta[:-1, :], eta[1:, :],
            self.z[:-1, :], self.z[1:, :],
            G, self.n, dt, dy,
        )
        # Guard fluxes against overflow before continuity update
        np.nan_to_num(self.Qx, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.nan_to_num(self.Qy, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Step 3: continuity  (eq. 1)  Δh = −∇·Q · Δt ─────────────────
        # Separate positive/negative fluxes for the cell-level outflow limiter
        Qx = self.Qx[:, :-1]
        Qy = self.Qy[:-1, :]

        # Outflow depth from each cell in each direction  [m]
        out_E = np.maximum( Qx, 0.0) * dt / dx   # eastward  outflow from col j
        out_W = np.maximum(-Qx, 0.0) * dt / dx   # westward  outflow from col j+1
        out_S = np.maximum( Qy, 0.0) * dt / dy   # southward outflow from row i
        out_N = np.maximum(-Qy, 0.0) * dt / dy   # northward outflow from row i+1

        total_out = np.zeros_like(self.h)
        total_out[:, :-1] += out_E
        total_out[:, 1:]  += out_W
        total_out[:-1, :] += out_S
        total_out[1:, :]  += out_N

        # Cell-level limiter: cannot drain more than available depth
        # Scale factor α ≤ 1, applied uniformly to all outflows from a cell
        alpha = np.where(total_out > self.h,
                         self.h / np.maximum(total_out, 1e-14), 1.0)

        # Apply limiter: scale each face flux by the min α of the two flanking cells
        alpha_E  = np.minimum(alpha[:, :-1], alpha[:, 1:])   # conservative
        alpha_S  = np.minimum(alpha[:-1, :], alpha[1:, :])
        Qx_lim   = Qx * alpha_E
        Qy_lim   = Qy * alpha_S

        # Net depth change (continuity)
        dh = np.zeros_like(self.h)
        dh[:, :-1] -= Qx_lim * dt / dx
        dh[:, 1:]  += Qx_lim * dt / dx
        dh[:-1, :] -= Qy_lim * dt / dy
        dh[1:, :]  += Qy_lim * dt / dy

        self.h = np.maximum(self.h + dh, 0.0)
        # Sanitise: kill NaN / ±Inf
        self.h = np.nan_to_num(self.h, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Open (transmissive) boundary conditions ────────────────────────
        # Water is allowed to leave freely at all four domain edges so that
        # runoff generated on the high terrain can exit the domain without
        # accumulating at the borders and causing artificially deep pools.
        self.h[0,  :]  = 0.0   # north edge — free outflow
        self.h[-1, :]  = 0.0   # south edge
        self.h[:,  0]  = 0.0   # west edge
        self.h[:, -1]  = 0.0   # east edge

        # ── Step 4: diagnostics ───────────────────────────────────────────
        self.t += dt
        np.maximum(self.h_peak, self.h, out=self.h_peak)

        r = self.rec
        r["t"].append(self.t)
        r["dt"].append(dt)
        r["vol"].append(float(self.h.sum() * dx * dy))
        r["hmax"].append(float(self.h.max()))
        r["area"].append(float((self.h > WET).sum() * dx * dy))


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Visualisation
# ══════════════════════════════════════════════════════════════════════════════

_CMAP_DEPTH = mcolors.LinearSegmentedColormap.from_list("flood", [
    (0.00, "#ffffff00"), (0.01, "#c6dbef"),
    (0.15, "#6baed6"),   (0.40, "#2171b5"),
    (0.75, "#08519c"),   (1.00, "#08306b"),
])

_CMAP_VEL = mcolors.LinearSegmentedColormap.from_list("vel", [
    (0.0, "#ffffcc"), (0.25, "#fd8d3c"),
    (0.6, "#e31a1c"), (1.0, "#67000d"),
])


def _hs(dem):
    return LightSource(315, 45).hillshade(dem, vert_exag=5)


def _safe_vmax(arr, fallback=0.5):
    v = arr[np.isfinite(arr) & (arr > WET)]
    return float(v.max()) if v.size else fallback


def plot_snapshot(z, h, t, out_path, meta, sources=None):
    vmax = max(_safe_vmax(h), 0.05)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7), dpi=130)
    hs = _hs(z)
    for ax in (a1, a2):
        ax.imshow(hs, cmap="gray", vmin=0, vmax=1, alpha=0.88)

    wet = np.ma.masked_where(h < WET, h)
    eta = np.ma.masked_where(h < WET, z + h)
    im1 = a1.imshow(wet, cmap=_CMAP_DEPTH, vmin=0, vmax=vmax,  alpha=0.80)
    im2 = a2.imshow(eta, cmap="Blues",                          alpha=0.75)

    fig.colorbar(im1, ax=a1, label="Water depth (m)",            fraction=0.03, pad=0.02)
    fig.colorbar(im2, ax=a2, label="Free-surface elevation (m)", fraction=0.03, pad=0.02)

    if sources:
        for (r, c, _) in sources:
            for ax in (a1, a2):
                ax.plot(c, r, "r*", ms=9, zorder=5)

    a1.set_title(f"Water Depth  |  t = {t:.0f} s  ({t/60:.1f} min)", fontsize=11)
    a2.set_title(f"Free-Surface Elevation  |  t = {t:.0f} s",         fontsize=11)
    for ax in (a1, a2):
        ax.set_xlabel("Column (E →)"); ax.set_ylabel("Row (S ↓)")

    dx = meta.get("dx", 1.0)
    fig.suptitle(
        f"2-D SWE Urban Flood  |  "
        f"{z.shape[1]*dx/1000:.2f} × {z.shape[0]*dx/1000:.2f} km  |  "
        f"cell {dx:.0f} m  |  h_max = {h.max():.3f} m",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_velocity(z, Qx, Qy, h, t, out_path):
    wet   = h > WET
    hs    = np.where(wet, h, 1.0)
    u     = np.where(wet, Qx / hs, 0.0)
    v     = np.where(wet, Qy / hs, 0.0)
    spd   = np.sqrt(u**2 + v**2)
    spd_m = np.ma.masked_where(~wet, spd)

    fig, ax = plt.subplots(figsize=(10, 10), dpi=130)
    ax.imshow(_hs(z), cmap="gray", vmin=0, vmax=1, alpha=0.85)
    im = ax.imshow(spd_m, cmap=_CMAP_VEL,
                   vmin=0, vmax=_safe_vmax(spd, 0.5), alpha=0.78)
    fig.colorbar(im, ax=ax, label="Flow speed (m/s)", fraction=0.025, pad=0.02)

    step = max(1, min(z.shape) // 40)
    Y, X = np.mgrid[0:z.shape[0]:step, 0:z.shape[1]:step]
    ax.quiver(X, Y, u[::step, ::step], -v[::step, ::step],
              scale=5, color="white", alpha=0.55, width=0.003)

    ax.set_title(f"Depth-Averaged Flow Velocity  |  t = {t:.0f} s ({t/60:.1f} min)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Column (E →)"); ax.set_ylabel("Row (S ↓)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _clean(arr):
    """Replace inf/nan with 0 and return finite numpy array."""
    a = np.asarray(arr, dtype=float)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a


def plot_hydrograph(rec: dict, out_path: str):
    t      = _clean(rec["t"]) / 60
    vol    = _clean(rec["vol"])
    hmax   = _clean(rec["hmax"])
    area   = _clean(rec["area"]) / 1e4
    dt_arr = _clean(rec["dt"])

    fig, axes = plt.subplots(4, 1, figsize=(10, 11), dpi=130, sharex=True)

    axes[0].plot(t, vol,    "#2171b5", lw=1.8)
    axes[0].set_ylabel("Volume (m³)");        axes[0].grid(alpha=0.3)
    axes[0].set_title("Flood Diagnostics — 2-D SWE", fontsize=13,
                      fontweight="bold")

    axes[1].plot(t, hmax,   "#e6550d", lw=1.8)
    axes[1].set_ylabel("Max depth (m)");     axes[1].grid(alpha=0.3)

    axes[2].plot(t, area,   "#31a354", lw=1.8)
    axes[2].set_ylabel("Flooded area (ha)"); axes[2].grid(alpha=0.3)

    axes[3].plot(t, dt_arr, "#756bb1", lw=1.2)
    axes[3].set_ylabel("Δt (s)");            axes[3].grid(alpha=0.3)
    axes[3].set_xlabel("Simulation time (min)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Hydrograph          → {out_path}")


def plot_max_inundation(z, h_peak, meta, out_path: str):
    vmax  = _safe_vmax(h_peak, 0.5)
    wet   = np.ma.masked_where(h_peak < WET, h_peak)
    dx    = meta.get("dx", 1.0)
    area  = float((h_peak > WET).sum()) * dx**2 / 1e4
    depth = float(h_peak[h_peak > WET].max()) if (h_peak > WET).any() else 0.0

    fig, ax = plt.subplots(figsize=(10, 12), dpi=150)
    ax.imshow(_hs(z), cmap="gray", vmin=0, vmax=1, alpha=0.85)
    im = ax.imshow(wet, cmap=_CMAP_DEPTH, vmin=0, vmax=vmax, alpha=0.82)
    fig.colorbar(im, ax=ax, label="Peak water depth (m)",
                 fraction=0.025, pad=0.02)
    ax.set_title(
        f"Maximum Inundation Extent\n"
        f"Flooded area: {area:.2f} ha   |   Peak depth: {depth:.2f} m",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Column (E →)"); ax.set_ylabel("Row (S ↓)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Max inundation map  → {out_path}")


def plot_cross_section(z, h_peak, meta, out_path: str):
    dx   = meta.get("dx", 1.0)
    row  = int(np.argmax((h_peak > WET).sum(axis=1)))
    dist = np.arange(z.shape[1]) * dx / 1000

    fig, ax = plt.subplots(figsize=(12, 4), dpi=130)
    ax2 = ax.twinx()
    ax.fill_between(dist, z[row], z[row] + h_peak[row],
                    alpha=0.50, color="#3182bd", label="Water column")
    ax.fill_between(dist, z[row].min(), z[row],
                    alpha=0.70, color="#a67c52", label="Bed")
    ax.plot(dist, z[row] + h_peak[row], "#08519c", lw=1.5, label="Free surface")
    ax.plot(dist, z[row],               "#6b3a1f", lw=0.9, label="Bed elevation")
    ax2.plot(dist, h_peak[row], "#e6550d", lw=1.3, ls="--",
             label="Water depth (right)")
    ax2.set_ylabel("Water depth (m)", color="#e6550d")
    ax.set_ylabel("Elevation (m)"); ax.set_xlabel("Distance (km)")
    ax.set_title(f"Longitudinal cross-section — row {row} (maximum flooded row)")
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Cross-section       → {out_path}")


def save_geotiff(arr: np.ndarray, meta: dict, path: str,
                 nodata: float = -9999.0, mask_dry: bool = True):
    out = np.where(np.isfinite(arr), arr, nodata).astype("float32")
    if mask_dry:
        out[out < WET] = nodata
    with rasterio.open(path, "w", driver="GTiff",
                       height=out.shape[0], width=out.shape[1],
                       count=1, dtype="float32",
                       crs=meta.get("crs"),
                       transform=meta.get("transform"),
                       nodata=nodata) as dst:
        dst.write(out, 1)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Source detection
# ══════════════════════════════════════════════════════════════════════════════

def parse_sources(s: str, rows: int, cols: int) -> list:
    out = []
    for entry in s.split(";"):
        p = entry.strip().split(",")
        if len(p) >= 2:
            r, c = int(p[0]), int(p[1])
            q    = float(p[2]) if len(p) >= 3 else 0.05
            out.append((max(0, min(rows-1, r)),
                        max(0, min(cols-1, c)), q))
    return out


def auto_sources(dem: np.ndarray, n: int = 2, q: float = 0.05) -> list:
    """Pick the n lowest-elevation border cells as inflow points."""
    rows, cols = dem.shape
    pad        = max(5, min(rows, cols) // 30)
    cands      = []
    stride     = max(1, min(rows, cols) // 60)
    for r in range(pad, rows - pad, stride):
        cands += [(r, pad,          dem[r, pad]),
                  (r, cols-pad-1,   dem[r, cols-pad-1])]
    for c in range(pad, cols - pad, stride):
        cands += [(pad,          c, dem[pad, c]),
                  (rows-pad-1,   c, dem[rows-pad-1, c])]
    cands.sort(key=lambda x: x[2])
    return [(r, c, q) for r, c, _ in cands[:n]]


def _sources_default_q(dem: np.ndarray, dx: float, q_frac: float = 0.3) -> float:
    """
    Cap per-source discharge so a single source cell never exceeds
    q_frac of the CFL-design depth (0.5 m) per step.
    """
    dt_design = CFL_ALPHA * dx / np.sqrt(G * 0.5)
    q_max     = q_frac * 0.5 * dx**2 / dt_design   # [m³/s]
    return round(q_max, 4)


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Main driver
# ══════════════════════════════════════════════════════════════════════════════

def run(args):
    os.makedirs(args.out, exist_ok=True)
    bar = "=" * 62

    print(f"\n{bar}")
    print("  2-D SWE Urban Flood Model  (Bates 2010 local inertial)")
    print(f"{bar}")

    # ── 1. DEM ────────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading DEM  ({args.dem})")
    dem, meta = load_dem(args.dem, scale=args.scale)
    rows, cols = dem.shape
    dx, dy     = meta["dx"], meta["dy"]
    print(f"  Grid   : {rows} × {cols} cells")
    print(f"  Cell   : {dx:.1f} × {dy:.1f} m")
    print(f"  Domain : {cols*dx/1e3:.2f} × {rows*dy/1e3:.2f} km")
    print(f"  Elev   : {dem.min():.1f} – {dem.max():.1f} m  "
          f"(Δ{dem.max()-dem.min():.1f} m)")

    # ── 2. Solver ─────────────────────────────────────────────────────────
    print(f"\n[2/5] Initialising SWE solver  (Manning n = {args.manning})")
    solver = SWESolver(dem, dx=dx, dy=dy, manning=args.manning)

    # ── 3. Source terms ───────────────────────────────────────────────────
    print(f"\n[3/5] Source terms")
    rain_m_s  = args.rain  / 3_600_000.0   # mm/hr → m/s
    infil_m_s = args.infil / 3_600_000.0
    print(f"  Rainfall     : {args.rain:.1f} mm/hr  →  {rain_m_s*1e6:.2f} μm/s")
    print(f"  Infiltration : {args.infil:.1f} mm/hr")
    print(f"  Net input    : {max(args.rain-args.infil,0):.1f} mm/hr")

    if args.sources:
        sources = parse_sources(args.sources, rows, cols)
    else:
        sources = []   # rainfall-only by default; use --sources to add inflows

    print(f"  Point sources ({len(sources)}):")
    for r, c, q in sources:
        print(f"    row={r:4d}  col={c:4d}  Q={q:.3f} m³/s  z={dem[r,c]:.1f} m")

    # ── 4. Time-stepping parameters ───────────────────────────────────────
    # Use adaptive CFL dt, capped at a maximum based on initial shallow depth.
    # Without point sources, h_max stays physically bounded (max ~1-2 m for
    # intense rainfall on steep terrain), so dt stays in the 0.5–2 s range
    # and total step count is manageable.
    h_dry     = 1e-3                                  # reference dry-sheet depth
    dt_max    = CFL_ALPHA * min(dx, dy) / np.sqrt(G * h_dry)
    dt_max    = min(dt_max, 5.0)                      # hard cap 5 s
    storm_end = args.sim_time * 0.55
    n_est     = int(np.ceil(args.sim_time / 1.0))     # rough estimate

    print(f"\n[4/5] Time-stepping  (adaptive CFL)")
    print(f"  Sim time   : {args.sim_time:.0f} s  ({args.sim_time/60:.1f} min)")
    print(f"  dt_max     : {dt_max:.2f} s")
    print(f"  Storm ends : {storm_end:.0f} s  ({storm_end/60:.1f} min)")

    # ── 5. Run ────────────────────────────────────────────────────────────
    print(f"\n[5/5] Running …")
    t0         = time.time()
    save_times = np.linspace(0, args.sim_time, args.frames + 2)[1:-1]
    frame_idx  = 0
    next_save  = save_times[0] if len(save_times) else np.inf
    n_steps    = 0

    pbar = tqdm(total=args.sim_time, unit="s", ncols=72, bar_format=
                "{l_bar}{bar}| {n:.0f}/{total:.0f}s [{elapsed}<{remaining}]")

    while solver.t < args.sim_time:
        # CFL-safe dt, never exceed remaining time
        dt = solver.cfl_dt(dt_cap=min(dt_max, args.sim_time - solver.t))
        dt = max(dt, 1e-3)

        # Storm source terms active only during first 55 % of simulation
        phase = solver.t < storm_end
        solver.advance(dt,
                       rain_m_s  = rain_m_s  if phase else 0.0,
                       infil_m_s = infil_m_s if phase else 0.0,
                       sources   = sources   if phase else None)
        n_steps += 1
        pbar.update(dt)

        # Save snapshot
        if solver.t >= next_save:
            frame_idx += 1
            tag = f"frame{frame_idx:03d}_t{solver.t:07.0f}s"
            plot_snapshot(dem, solver.h, solver.t,
                          os.path.join(args.out, f"{tag}_depth.png"),
                          meta, sources=sources)
            plot_velocity(dem, solver.Qx, solver.Qy, solver.h, solver.t,
                          os.path.join(args.out, f"{tag}_velocity.png"))
            idx = min(frame_idx, len(save_times) - 1)
            next_save = save_times[idx] if frame_idx < len(save_times) else np.inf

    pbar.close()

    elapsed = time.time() - t0
    print(f"\n  Done  in {elapsed:.1f} s  ({n_steps} steps,  "
          f"{n_steps/elapsed:.0f} steps/s)")
    print(f"  Sim time covered  : {solver.t:.1f} s")

    hp = solver.h_peak
    peak_area  = float((hp > WET).sum()) * dx * dy / 1e4
    peak_depth = float(hp[hp > WET].max()) if (hp > WET).any() else 0.0
    print(f"  Peak flooded area : {peak_area:.2f} ha")
    print(f"  Peak depth        : {peak_depth:.3f} m")
    print(f"  Final volume      : {solver.rec['vol'][-1]:.1f} m³")

    # ── 6. Outputs ────────────────────────────────────────────────────────
    print(f"\nSaving outputs …")
    plot_hydrograph(solver.rec,     os.path.join(args.out, "hydrograph.png"))
    plot_max_inundation(dem, hp, meta,
                                    os.path.join(args.out, "max_inundation.png"))
    plot_cross_section(dem, hp, meta,
                                    os.path.join(args.out, "cross_section.png"))

    save_geotiff(hp,           meta, os.path.join(args.out, "max_depth.tif"))
    save_geotiff(solver.h,     meta, os.path.join(args.out, "final_depth.tif"))
    save_geotiff(dem + np.where(hp > WET, hp, 0.0), meta,
                               os.path.join(args.out, "max_free_surface.tif"),
                               mask_dry=False)
    h_s  = np.where(solver.h > WET, solver.h, 1.0)
    spd  = np.sqrt((solver.Qx/h_s)**2 + (solver.Qy/h_s)**2)
    spd[solver.h <= WET] = 0.0
    save_geotiff(spd,          meta, os.path.join(args.out, "final_velocity.tif"))

    print(f"\n{bar}")
    print(f"  Output: {os.path.abspath(args.out)}/")
    print(f"{bar}")
    for f in sorted(os.listdir(args.out)):
        sz = os.path.getsize(os.path.join(args.out, f)) / 1024
        print(f"  {f:<44s}  {sz:7.1f} KB")
    print(f"{bar}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(
        description="2-D SWE Urban Flood Model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dem",      default="dem.tif")
    p.add_argument("--rain",     type=float, default=50.0,  help="Rainfall [mm/hr]")
    p.add_argument("--infil",    type=float, default=10.0,  help="Infiltration [mm/hr]")
    p.add_argument("--manning",  type=float, default=0.03,  help="Manning n")
    p.add_argument("--sim-time", type=float, default=3600., dest="sim_time",
                   help="Total simulation time [s]")
    p.add_argument("--scale",    type=int,   default=4,
                   help="DEM downscale (1 = full resolution)")
    p.add_argument("--sources",  type=str,   default="",
                   help="Point inflows: 'row,col,Q_m3s;...'")
    p.add_argument("--frames",   type=int,   default=12,
                   help="Number of snapshot frames")
    p.add_argument("--out",      default="flood_output")
    run(p.parse_args())


if __name__ == "__main__":
    main()
