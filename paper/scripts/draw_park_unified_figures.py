#!/usr/bin/env python3
"""Generate all 6 unified Park (2019)-style 10D progression figures in the
sibling nonlinear-BT journal aesthetic (STIX serif, crisp black 1.15 pt frames,
inward major+minor ticks on all 4 sides, light 0.88 major grid, high-contrast
Okabe-Ito / MODEL_COLORS palette: #222222, #C0392B, #2469AD, #009E73, #D55E00).

Outputs:
  paper/inputs/park_plots.npz            (compute mode, from the nine archived chains)
  paper/qa/park_10d_summary.json         (compute mode)
  paper/figures/fig_park_setup.pdf       (Fig. 1)
  paper/figures/fig_park_attribution.pdf (Fig. 2)
  paper/figures/fig_park_10d_corner.pdf  (Fig. 3)
  paper/figures/fig_park_kpms_pk.pdf     (Fig. 4)
  paper/figures/fig_park_native_noise.pdf (Fig. 5)
  paper/figures/fig_thermal_match.pdf    (Fig. 6)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from compute_10d_dual_prior import log10_pk_ratio, weighted_quantiles
from pl_limit import NS, PLUVLF, WIDTH
from products import CHAINS, INPUTS, OUTPUT, QA, checked, write_json
from style_prd import DOUBLE_COL_MM, MM_TO_IN, export_prd_figure

LN10 = np.log(10.0)
PLOT_INPUT = "park_plots.npz"
FIG_DIR = OUTPUT / "figures"
CORNER_CHAINS = {"D0": "D0", "only21": "only21_bt10_0", "joint": "D1_bt10_0"}

# Mathtext scales scripts by 0.7, including the exponents on log ticks.
# Keep a small margin over 7 pt and use the final TeX widths without tight cropping.
MATH_PT = 10.4
TICK_PT = 8.4
COMPACT_PT = 7.6

# Exact sibling nonlinear-BT palette (cosmology_plot_style.py)
COL_PL = "#222222"      # Crisp charcoal/black (PL reference)
COL_BT3 = "#C0392B"     # Vivid crimson red (strong BT3)
COL_BT10 = "#2469AD"    # Vivid cobalt blue (BT10 1)
COL_BT10_2 = "#009E73"  # Okabe-Ito emerald green (BT10 2)
COL_ORANGE = "#D55E00"  # Okabe-Ito burnt orange (D0 non-21-cm)
COL_SKY = "#56B4E9"     # Okabe-Ito sky blue (95% fill)
COL_GRAY = "#555555"    # Neutral gray (D0 baseline / emulator mock)
COL_INK = "#000000"

BAND_J68 = "#8AB4DC"
BAND_J95 = "#D8E8F6"

CASES = [
    ("pl_0", "PL 1", "pl", 0, COL_PL, "-", "o"),
    ("bt10_0", "BT10 1", "bt10", 0, COL_BT10, "-.", "s"),
    ("bt10_1", "BT10 2", "bt10", 1, COL_BT10_2, ":", "D"),
    ("bt3_0", "BT3 1", "bt3", 0, COL_BT3, "--", "^"),
]

PARAM_NAMES = [
    "log10_fstar10",
    "alpha_star",
    "log10_fesc10",
    "alpha_esc",
    "log10_Mturn",
    "t_star",
    "log10_LX",
    "E0",
    "kp",
    "ms",
]

CORNER_SPECS = [
    (0, r"$\log_{10}f_{\star,10}$", (-2.6, -0.4), [-2.2, -1.4, -0.6], False),
    (1, r"$\alpha_\star$", (-0.2, 0.95), [0.0, 0.4, 0.8], False),
    (4, r"$\log_{10}M_{\rm turn}$", (8.0, 10.0), [8.2, 9.0, 9.8], False),
    (5, r"$t_\star$", (0.01, 1.0), [0.2, 0.5, 0.8], False),
    (2, r"$\log_{10}f_{\rm esc,10}$", (-3.0, 0.0), [-2.5, -1.5, -0.5], False),
    (6, r"$\log_{10}L_X$", (38.0, 42.0), [39.0, 40.0, 41.0], False),
    (8, r"$\log_{10}k_p$", (0.0, 1.477), [0.0, 0.7, 1.4], True),
    (9, r"$m_s$", (0.5, 4.0), [1.0, 2.0, 3.0, 4.0], False),
]


def apply_nonlinear_style() -> None:
    """Keep the nonlinear-BT styling at the manuscript's physical dimensions."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "text.usetex": False,
            "axes.unicode_minus": False,
            "font.size": MATH_PT,
            "axes.labelsize": MATH_PT,
            "axes.labelweight": "bold",
            "axes.titlesize": MATH_PT,
            "axes.titleweight": "bold",
            "axes.linewidth": 1.15,
            "axes.edgecolor": COL_INK,
            "legend.fontsize": MATH_PT,
            "legend.frameon": False,
            "legend.handlelength": 2.0,
            "legend.borderaxespad": 0.4,
            "xtick.labelsize": TICK_PT,
            "ytick.labelsize": TICK_PT,
            "xtick.color": COL_INK,
            "ytick.color": COL_INK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.minor.size": 2.8,
            "ytick.minor.size": 2.8,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.minor.width": 0.85,
            "ytick.minor.width": 0.85,
            "lines.linewidth": 1.5,
            "lines.markersize": 3.8,
            "errorbar.capsize": 1.8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": None,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def format_nl_axes(
    ax,
    *,
    grid: bool = True,
    minor_x: bool = True,
    minor_y: bool = True,
    lw: float = 1.15,
    maj_len: float = 5.0,
    min_len: float = 2.8,
    tick_size: float | None = None,
) -> None:
    """Apply crisp black box spines, inward major+minor ticks on all 4 sides, and light major grid."""
    from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(COL_INK)
        sp.set_linewidth(lw)

    if minor_x:
        if ax.get_xscale() == "log":
            ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=16))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
    if minor_y:
        if ax.get_yscale() == "log":
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=16))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_minor_locator(AutoMinorLocator())

    kw = dict(direction="in", top=True, right=True, color=COL_INK)
    if tick_size is not None:
        kw["labelsize"] = tick_size
    ax.tick_params(which="major", length=maj_len, width=lw, **kw)
    ax.tick_params(which="minor", length=min_len, width=max(0.75, lw * 0.78), direction="in", top=True, right=True, color=COL_INK)

    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "log":
            axis.set_tick_params(which="major", labelsize=MATH_PT)

    if grid:
        ax.set_axisbelow(True)
        ax.grid(True, which="major", color="0.88", linestyle="-", linewidth=0.55)


def eval_uvlf_curves(uvlf: PLUVLF, theta10: np.ndarray, z_target: float, muv_grid: np.ndarray) -> np.ndarray:
    """Evaluate log10 phi(M_UV, z_target) for a batch of 10D parameters."""
    th = np.atleast_2d(np.asarray(theta10, dtype=np.float64))
    B = len(th)
    f10, astar = th[:, 0], th[:, 1]
    mturn = 10.0 ** th[:, 4]
    tstar = th[:, 5]
    logkp = np.log10(np.maximum(th[:, 8], 1e-6))
    ms = th[:, 9]

    zi = int(np.argmin(np.abs(uvlf.z - z_target)))
    lphi_base = uvlf._interp_lphi_ref(logkp, ms)[:, zi, :]
    mh = uvlf.mass_ref[0]
    m_p = np.exp(uvlf.lnM_grid)
    ln10_f10 = (LN10 * f10)[:, None]
    fstar_h = np.minimum(np.exp(np.minimum(ln10_f10 + astar[:, None] * uvlf.ln_mh10[None, :], 0.0)), 1.0)
    fstar_p = np.minimum(np.exp(np.minimum(ln10_f10 + astar[:, None] * uvlf.ln_mp10[None, :], 0.0)), 1.0)

    muv_all = uvlf.muv_ref[zi][None, :] - 2.5 * np.log10(
        np.maximum((fstar_h / uvlf.fstar10_ref) * (uvlf.tstar_ref / tstar[:, None]), 1e-300)
    )
    FRACT_ERR = 1e-7
    dmuv_dlnm = np.where(fstar_h < 1.0 - FRACT_ERR, 1.0 + astar[:, None], 1.0) * (2.5 / LN10)
    cross_pos = (astar > 0.0)[:, None] & (fstar_p >= 1.0 - FRACT_ERR)
    iu_pos = np.where(cross_pos.any(axis=1), np.argmax(cross_pos, axis=1), -1)
    cross_neg = np.zeros_like(fstar_p, dtype=bool)
    cross_neg[:, :-1] = (astar < 0.0)[:, None] & (fstar_p[:, :-1] >= 1.0 - FRACT_ERR) & (fstar_p[:, 1:] < 1.0)
    iu_neg = np.where(cross_neg.any(axis=1), np.argmax(cross_neg, axis=1), -1)
    i_u_arr = np.where(astar > 0.0, iu_pos, np.where(astar < 0.0, iu_neg, -1))
    sm_rows = np.flatnonzero((i_u_arr >= 3) & (i_u_arr <= 87))
    if len(sm_rows) > 0:
        muv_sub = -2.5 * np.log10(np.maximum(m_p[None, :] * fstar_p[sm_rows], 1e-300))
        d_c = np.abs(muv_sub @ uvlf.M_deriv.T) / mh[None, :]
        iu_s = i_u_arr[sm_rows][:, None]
        knot_idx = iu_s + np.array([-3, -2, 8, 9, 10, 11, 12])[None, :]
        eval_idx = iu_s + np.arange(-1, 8)[None, :]
        rs = np.arange(len(sm_rows))[:, None]
        d_c[rs, eval_idx] = d_c[rs, knot_idx] @ uvlf.M_smooth.T
        dmuv_dlnm[sm_rows] = np.maximum(d_c * mh[None, :], 1e-12)

    log10_duty = -((mturn[:, None] - uvlf.mturn_ref) / mh[None, :]) / LN10
    log10_deriv = np.log10(uvlf.dmuv_dlnM_ref / np.maximum(dmuv_dlnm, 1e-12))
    lphi = np.where(
        (lphi_base <= -30.0) | (~np.isfinite(lphi_base + log10_duty + log10_deriv)),
        -30.0,
        lphi_base + log10_duty + log10_deriv,
    )

    out = np.full((B, len(muv_grid)), np.nan)
    for b in range(B):
        order = np.argsort(muv_all[b])
        x, y = muv_all[b][order], lphi[b][order]
        gd = y > -29.0
        if gd.sum() >= 3 and np.all(np.diff(x[gd]) > 0):
            inside = (muv_grid >= x[gd].min()) & (muv_grid <= x[gd].max())
            out[b, inside] = np.interp(muv_grid[inside], x[gd], y[gd])
    return out


def load_truths() -> dict[str, np.ndarray]:
    with np.load(INPUTS / "pilot.npz") as p:
        return {
            "pl_0": p["pl"][p["pl_selected"][0]],
            "bt10_0": p["bt10"][p["bt10_selected"][0]],
            "bt10_1": p["bt10"][p["bt10_selected"][1]],
            "bt3_0": p["bt3"][p["bt3_selected"][0]],
        }


def load_flat_chain(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path) as f:
        c = f["chain"].reshape(-1, 10).astype(np.float64)
        meta = {}
        for k in ("max_rhat", "min_le", "min_lw", "passed", "step", "thin", "warmup"):
            if k in f.files:
                val = f[k]
                meta[k] = val.item() if val.ndim == 0 else val.tolist()
    return c, meta


def summarize_chain(c: np.ndarray, prior: str = "log") -> dict:
    w = c[:, 8] if prior == "linear" else np.ones(len(c))
    params = {}
    for i, name in enumerate(PARAM_NAMES):
        q = weighted_quantiles(c[:, i], w, [0.025, 0.16, 0.5, 0.84, 0.975])
        params[name] = {
            "q025": float(q[0]),
            "q16": float(q[1]),
            "med": float(q[2]),
            "q84": float(q[3]),
            "q975": float(q[4]),
        }
    return {
        "n_draws": int(len(c)),
        "pblue": float(np.average(c[:, 9] > NS, weights=w)),
        "params": params,
    }


def smooth_1d(x, lo, hi, w=None, bins=54, sigma=1.4):
    h, e = np.histogram(x, bins=bins, range=(lo, hi), weights=w, density=True)
    xc = 0.5 * (e[:-1] + e[1:])
    y = gaussian_filter1d(h.astype(float), sigma=sigma, mode="nearest")
    return xc, y / max(float(y.max()), 1e-30)


def contour_2d(x, y, xlo, xhi, ylo, yhi, w=None, bins=40, sigma=1.7):
    h, xe, ye = np.histogram2d(x, y, bins=bins, range=[[xlo, xhi], [ylo, yhi]], weights=w)
    h = gaussian_filter(h.astype(float), sigma=sigma)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    flat = np.sort(h.ravel())[::-1]
    cs = np.cumsum(flat)
    tot = float(cs[-1])
    if tot <= 0:
        return xc, yc, h.T, (0.0, 0.0)
    lv68 = float(flat[np.searchsorted(cs, 0.6827 * tot)])
    lv95 = float(flat[np.searchsorted(cs, 0.9545 * tot)])
    return xc, yc, h.T, (lv95, lv68)


def save_fig(fig, name: str) -> None:
    """Keep the physical canvas fixed so the layout audit sees the exported page."""
    result = export_prd_figure(fig, FIG_DIR, name)
    if set(result.values()) != {"PASS"}:
        raise ValueError(f"Failed layout for {name}: {result}")


def _extract_z10_ps(vec272: np.ndarray, ref: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask_idx = np.flatnonzero(ref["mask_1024"])
    iz_all = mask_idx // 32
    ik_all = mask_idx % 32
    iz10 = int(np.argmin(np.abs(ref["z32"] - 10.0)))
    sel = iz_all == iz10
    k = ref["k32"][ik_all[sel]]
    p = vec272[sel]
    sig_h = ref["sigma_obs"][sel]
    return k, p, sig_h


# =============================================================================
# FIG. 1: Setup (UV LFs, Global x_HI & tau_e, Mock HERA z=10)
# =============================================================================
def draw_fig1_setup(cache: dict, obs34: dict, ref: dict) -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_nonlinear_style()
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 65 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 3, left=0.075, right=0.975, top=0.78, bottom=0.205, wspace=0.43)

    # Panel (a): UV LFs at z=6 and z=10
    ax0 = fig.add_subplot(gs[0, 0])
    muv = cache["muv_setup"]
    for z_val, offset, mkr in ((6, 0.0, "o"), (10, -1.0, "s")):
        pts = obs34["observations"][str(z_val)]
        mx = np.array([q["muv"] for q in pts])
        ph = np.array([q["phi"] for q in pts])
        sg = np.array([0.5 * (q["sigma_minus"] + q["sigma_plus"]) for q in pts])
        lp = np.log10(np.maximum(ph, 1e-8)) + offset
        up = np.log10(np.maximum(ph + sg, 1e-8)) + offset - lp
        lo_pos = ph - sg > 0
        lo = np.where(lo_pos, lp - (np.log10(np.maximum(ph - sg, 1e-8)) + offset), 0.35)
        ax0.errorbar(
            mx, lp, yerr=[lo, up], fmt=mkr, ms=3.4, mfc="white", mec=COL_INK, mew=0.85,
            ecolor=COL_INK, elinewidth=0.75, capsize=1.6, uplims=~lo_pos, zorder=6,
        )
        for short, lbl, _, _, col, ls, mk in CASES:
            if short == "bt10_1":
                continue
            curve = cache[f"setup_lf{z_val}_{short}"]
            ax0.plot(muv, curve + offset, color=col, ls=ls, lw=1.45, zorder=3)
    ax0.text(-19.85, -1.65, r"$z=6$", fontsize=8.6, fontweight="bold", color=COL_INK,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))
    ax0.text(-18.9, -5.65, r"$z=10\ (-1\,\mathrm{dex})$", fontsize=8.0, fontweight="bold", color=COL_INK,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8))
    ax0.set(xlim=(-20.4, -13.0), ylim=(-6.2, -1.05), xlabel=r"$M_{\rm UV}$", ylabel=r"$\log_{10}\phi\ [\mathrm{Mpc}^{-3}\,\mathrm{mag}^{-1}]$")
    ax0.set_title("(a) UV LFs (HST+JWST)", loc="left", fontsize=9.0, pad=5.0)
    format_nl_axes(ax0, grid=True)

    # Panel (b): Global x_HI(z) and dark pixel bound. The common legend gives tau_e.
    ax1 = fig.add_subplot(gs[0, 1])
    z32 = ref["z32"]
    for short, _, _, _, col, ls, _ in CASES:
        xh = cache[f"setup_xh_{short}"]
        ax1.plot(z32, xh, color=col, ls=ls, lw=1.55)
    ax1.errorbar([5.9], [0.06], yerr=[[0.0], [0.05]], fmt="v", ms=4.2, color=COL_INK, elinewidth=0.95, capsize=2.2, zorder=6)
    ax1.axvspan(5.0, 5.9, color="0.82", alpha=0.35, lw=0, zorder=0)
    ax1.axvline(5.9, color="0.45", ls=":", lw=0.8, zorder=1)
    ax1.annotate("McGreer+15", xy=(5.9, 0.06), xytext=(10.5, 0.17), fontsize=COMPACT_PT,
                 color="0.2", arrowprops=dict(arrowstyle="-", color="0.35", lw=0.7, shrinkB=4))
    ax1.set(xlim=(5.0, 16.0), xticks=[6, 8, 10, 12, 14, 16], ylim=(-0.03, 1.05), xlabel=r"Redshift $z$", ylabel=r"$\bar{x}_{\rm HI}(z)$")
    ax1.set_title(r"(b) Ionization history", loc="left", fontsize=9.0, pad=5.0)
    format_nl_axes(ax1, grid=True)

    # Panel (c): Mock HERA Delta^2_21(k, z=10)
    ax2 = fig.add_subplot(gs[0, 2])
    with np.load(INPUTS / "pilot.npz") as pil:
        mocks = {s: pil[f"D1_{s}_mock"] for s, *_ in CASES}
    k10, p_pl, sig_h = _extract_z10_ps(mocks["pl_0"], ref)
    floor10 = cache["floor10"]
    sig_tot = np.sqrt(sig_h**2 + (0.2 * p_pl) ** 2 + floor10**2)
    ax2.fill_between(k10, np.maximum(p_pl - sig_tot, 0.15), p_pl + sig_tot, color="0.82", alpha=0.45, lw=0, zorder=1)
    for idx_c, (short, lbl, _, _, col, ls, mk) in enumerate(CASES):
        kk, pp, _ = _extract_z10_ps(mocks[short], ref)
        ax2.plot(
            kk, np.maximum(pp, 0.15), color=col, ls=ls, lw=1.55,
            marker=mk, ms=3.5, mfc="white", mec=col, mew=0.85,
            markevery=(idx_c % 2, 3), zorder=3 + idx_c * 0.1,
        )
    ax2.set(
        xscale="log", yscale="log", xlim=(0.095, 1.05), ylim=(0.3, 280.0),
        xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$", ylabel=r"$\Delta^2_{21}(k, z=10)\ [\mathrm{mK}^2]$",
    )
    ax2.set_title(r"(c) Mock HERA ($z=10$)", loc="left", fontsize=9.0, pad=5.0)
    format_nl_axes(ax2, grid=True)

    handles = [
        Line2D([0], [0], color=col, ls=ls, lw=1.6, marker=mk, ms=4.2, mfc="white", mec=col, mew=0.9,
               label=rf"{lbl} ($\tau_e={cache['setup_tau_' + short]:.3f}$)")
        for short, lbl, _, _, col, ls, mk in CASES
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=4, fontsize=MATH_PT, handlelength=1.9, handletextpad=0.45, columnspacing=1.1, frameon=False,
    )
    save_fig(fig, "fig_park_setup")


# =============================================================================
# FIG. 2: 16x12 Unified-Likelihood Profile Sensitivity Contour (PL 1 & PL 2)
# =============================================================================
def draw_fig2_attribution() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    apply_nonlinear_style()
    report = json.loads((QA / "unified_profile_scan.json").read_text())
    tiers = report["tiers"]

    fig = plt.figure(figsize=(80 * MM_TO_IN, 86 * MM_TO_IN))
    ax = fig.add_axes([0.160, 0.15, 0.596, 0.652])
    cax = fig.add_axes([0.780, 0.15, 0.033, 0.652])

    # Extract 16x12 grid and midpoint cell edges (log in k_p, linear in m_s)
    x = np.asarray(report["grid_kp"], dtype=float)
    y = np.asarray(report["grid_ms"], dtype=float)
    z21 = np.array([c["delta_pl"] for c in tiers["d0_hera_pl1_norm"]["cells"]]).reshape(len(y), len(x))

    lx = np.log10(x)
    lx_edges = np.empty(len(lx) + 1)
    lx_edges[1:-1] = 0.5 * (lx[:-1] + lx[1:])
    lx_edges[0] = lx[0]
    lx_edges[-1] = lx[-1]
    x_edges = 10.0 ** lx_edges

    y_edges = np.empty(len(y) + 1)
    y_edges[1:-1] = 0.5 * (y[:-1] + y[1:])
    y_edges[0] = y[0]
    y_edges[-1] = y[-1]

    # Restrained nonlinear-compatible palette on linear [-20, 0]:
    cmap = LinearSegmentedColormap.from_list(
        "nl_attrib",
        [
            (0.00, "#1f538a"),
            (0.45, "#4b84bd"),
            (0.80, "#a8cae8"),
            (0.90, "#deecf8"),
            (1.00, "#ffffff"),
        ],
    )
    norm = Normalize(vmin=-20.0, vmax=0.0)
    mesh = ax.pcolormesh(
        x_edges, y_edges, np.clip(z21, -20.0, 0.0),
        cmap=cmap, norm=norm, shading="flat",
        edgecolors="0.82", linewidth=0.38, zorder=0.5,
    )

    cb = fig.colorbar(mesh, cax=cax, extend="min")
    cb.set_ticks([-20, -15, -10, -5, -2, 0])
    cb.set_ticklabels([r"$\leq-20$", r"$-15$", r"$-10$", r"$-5$", r"$-2$", r"$0$"])
    cb.ax.axhline(-2.0, color="#0d3b66", lw=1.3)
    cb.ax.tick_params(labelsize=COMPACT_PT, direction="in", length=3.0, width=0.9, color=COL_INK)
    cb.outline.set_linewidth(1.05)
    cb.outline.set_edgecolor(COL_INK)
    cb.set_label(r"$\Delta\ln\mathcal{L}_{\rm PL}$ ($D_0$ + HERA, PL 1)", fontsize=MATH_PT, fontweight="bold", labelpad=1.5)

    # Nonlinear-style k_Ny vertical dashed reference
    k_ny = 9.49
    ax.axvline(k_ny, color="0.22", ls="--", lw=0.95, alpha=0.88, zorder=2.5)
    ax.text(
        k_ny * 0.91, 0.62, r"$k_{\rm Ny}=9.49$", rotation=90, ha="right", va="bottom",
        fontsize=MATH_PT, color="0.18",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6), zorder=5,
    )

    ax.axhline(NS, color="0.25", ls=":", lw=1.0, zorder=2.5)
    ax.text(
        26.6, 1.03, r"$m_s=0.968$", ha="right", va="bottom",
        fontsize=MATH_PT, color="0.20",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.76, pad=0.5), zorder=5,
    )

    # Interpolate each tier linearly in log10(k_p) onto a dense grid so ax.contour
    # matches the exact log-k_p crossing values reported in the text.
    lx_fine = np.linspace(lx[0], lx[-1], 240)
    x_fine = 10.0 ** lx_fine

    tier_styles = [
        ("lf", "UV LF only", COL_BT3, "-", 2.0),
        ("d0", r"$D_0$ (LF + $\tau_e$ + $x_{\rm HI}$)", COL_PL, "--", 1.45),
        ("d0_hera_pl1_norm", "+ HERA (PL 1)", "#0d3b66", "-", 2.05),
        ("d0_hera_pl2_norm", "+ HERA (PL 2)", COL_BT10_2, "-.", 1.85),
    ]
    handles = []
    for key, label, col, ls, lw in tier_styles:
        t = tiers[key]
        z_mat = np.array([c["delta_pl"] for c in t["cells"]]).reshape(len(y), len(x))
        z_fine = np.array([np.interp(lx_fine, lx, z_mat[im]) for im in range(len(y))])
        if key in ("d0_hera_pl1_norm", "d0_hera_pl2_norm"):
            ax.contour(x_fine, y, z_fine, levels=[-2.0], colors=["white"], linestyles=["-"], linewidths=lw + 1.0, zorder=3.0)
        ax.contour(x_fine, y, z_fine, levels=[-2.0], colors=[col], linestyles=[ls], linewidths=lw, zorder=3.2)
        handles.append(Line2D([0], [0], color=col, ls=ls, lw=lw, label=label))

    # Mark BT3 (inside sensitivity contours) vs BT10 (outside both PL 1 & PL 2 contours)
    ax.plot(3.0, 2.0, marker="*", ms=8.8, mfc=COL_BT3, mec="white", mew=0.65, ls="none", zorder=6)
    ax.text(
        2.72, 1.82, "BT3", ha="right", va="top", fontsize=7.8, fontweight="bold", color=COL_BT3,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.6), zorder=7,
    )
    ax.plot(10.0, 2.5, marker="*", ms=8.8, mfc=COL_BT10, mec="white", mew=0.65, ls="none", zorder=6)
    ax.text(
        10.85, 2.55, "BT10", ha="left", va="bottom", fontsize=7.8, fontweight="bold", color=COL_BT10,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.6), zorder=7,
    )

    # Clean, statistically rigorous regime annotations (no "Excluded" or "wall" wording)
    ax.text(
        1.15, 3.80, "Disfavored by\nLF + reion.", ha="left", va="top",
        fontsize=COMPACT_PT, fontweight="bold", color="#0d3b66", linespacing=1.12,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0), zorder=7,
    )
    ax.text(
        4.85, 2.93, "HERA\ngain", ha="center", va="center",
        fontsize=COMPACT_PT, fontweight="bold", color="#0d3b66", linespacing=1.12,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.85), zorder=7,
    )
    ax.text(
        25.85, 1.80, "Weak\nsensitivity", ha="right", va="center",
        fontsize=COMPACT_PT, color="0.28", linespacing=1.15,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.8), zorder=7,
    )

    ax.set_xscale("log")
    ax.set(xlim=(1.0, 30.0), ylim=(0.5, 4.0))
    ax.set_xticks([1, 2, 3, 5, 10, 20, 30])
    ax.xaxis.set_major_formatter("{x:g}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(np.arange(0.5, 4.1, 0.5))
    ax.set_xlabel(r"Break wavenumber $k_p\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"Small-scale slope $m_s$")
    format_nl_axes(ax, grid=False, minor_x=False, minor_y=True)

    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=2, fontsize=MATH_PT, frameon=False,
        handlelength=1.5, handletextpad=0.4, columnspacing=0.9, labelspacing=0.25,
        title=r"Profile sensitivity ($\Delta\ln\mathcal{L}_{\rm PL} = -2$)",
        title_fontsize=MATH_PT,
    )
    save_fig(fig, "fig_park_attribution")


# =============================================================================
# FIG. 3: Park (2019) Fig. 4 style 8x8 Corner + 2x2 Posterior Predictive (BT10 1)
# =============================================================================
def draw_fig3_corner(
    truth: np.ndarray,
    cache: dict,
    ref: dict,
    obs34: dict,
) -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    apply_nonlinear_style()
    n_p = len(CORNER_SPECS)
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 162 * MM_TO_IN))
    gs = gridspec.GridSpec(
        n_p, n_p, figure=fig,
        left=0.087, right=0.983, top=0.894, bottom=0.079,
        wspace=0.10, hspace=0.105,
    )

    series = [
        ("D0", COL_ORANGE, "-.", 1.15, 2.0),
        ("only21", COL_BT10_2, "--", 1.20, 2.6),
        ("joint", COL_BT10, "-", 1.45, 3.2),
    ]

    for i in range(n_p):
        idx_y, lbl_y, (ylo, yhi), yticks, log_y = CORNER_SPECS[i]
        ty = np.log10(truth[idx_y]) if log_y else truth[idx_y]
        for j in range(i + 1):
            idx_x, lbl_x, (xlo, xhi), xticks, log_x = CORNER_SPECS[j]
            tx = np.log10(truth[idx_x]) if log_x else truth[idx_x]
            ax = fig.add_subplot(gs[i, j])

            if i == j:
                for tag, col, ls, lw, zo in series:
                    xc, yy = cache[f"corner_{tag}_{i}"]
                    if tag == "joint":
                        ax.fill_between(xc, 0, yy, color=BAND_J95, alpha=0.88, lw=0, zorder=1.0)
                    ax.plot(xc, yy, color=col, ls=ls, lw=lw, zorder=zo)
                ax.axvline(tx, color=COL_INK, ls=":", lw=0.9, zorder=4.0)
                ax.set(xlim=(xlo, xhi), ylim=(0.0, 1.12), xticks=xticks, yticks=[])
                for s in ("top", "right", "left"):
                    ax.spines[s].set_visible(False)
                ax.spines["bottom"].set_linewidth(1.0)
                ax.spines["bottom"].set_color(COL_INK)
                ax.tick_params(axis="x", top=False, direction="in", length=3.0, width=0.9, labelsize=COMPACT_PT, color=COL_INK)
                ax.tick_params(axis="y", left=False, right=False)
            else:
                for tag, col, ls, lw, zo in series:
                    xc, yc, d, lv = contour_grid(cache, f"corner_{tag}_{i}_{j}")
                    if tag == "joint" and lv[1] > lv[0]:
                        top_l = float(d.max()) * 1.05 + 1e-12
                        ax.contourf(xc, yc, d, levels=[lv[0], lv[1], top_l], colors=[BAND_J95, BAND_J68], alpha=0.85, zorder=1.5)
                        ax.contour(xc, yc, d, levels=[lv[0], lv[1]], colors=[col, col], linewidths=[0.7, 1.15], zorder=zo)
                    elif lv[1] > 0:
                        ax.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[0.95], linestyles=[ls], zorder=zo)
                ax.plot(tx, ty, marker="*", ms=4.5, mfc=COL_INK, mec="white", mew=0.35, ls="none", zorder=4.2)
                ax.set(xlim=(xlo, xhi), ylim=(ylo, yhi), xticks=xticks, yticks=yticks)
                format_nl_axes(ax, grid=False, minor_x=False, minor_y=False, lw=0.95, maj_len=2.8, min_len=1.6, tick_size=COMPACT_PT)

            # The top tick in the last row would touch the zero in the row above.
            if i == n_p - 1 and j == 0:
                ax.set_yticks(yticks[:-1])
            ax.xaxis.set_major_formatter("{x:g}")
            ax.yaxis.set_major_formatter("{x:g}")
            if i < n_p - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(lbl_x, fontsize=MATH_PT, fontweight="bold", labelpad=2.0)
            if j > 0 or i == 0:
                if i != j:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(lbl_y, fontsize=MATH_PT, fontweight="bold", labelpad=2.0)

    # Upper-right 2x2 posterior-predictive inset
    muv = cache["muv_pp"]
    z32 = ref["z32"]
    mask_idx = np.flatnonzero(ref["mask_1024"])
    iz10 = int(np.argmin(np.abs(z32 - 10.0)))
    sel10 = mask_idx // 32 == iz10
    k10 = ref["k32"][mask_idx[sel10] % 32]
    sig_h10 = ref["sigma_obs"][sel10]
    with np.load(INPUTS / "pilot.npz") as pil:
        mock10 = pil["D1_bt10_0_mock"][sel10]

    pp = {
        tag: dict(
            lf6=cache[f"pp_{tag}_lf6"],
            lf10=cache[f"pp_{tag}_lf10"],
            xh=cache[f"pp_{tag}_xh"],
            ps10=cache[f"pp_{tag}_ps10"],
        )
        for tag, *_ in series
    }

    ins_gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.605, right=0.973, top=0.864, bottom=0.554,
        wspace=0.65, hspace=0.95,
    )

    for (r, c), z_val, key_lf in [((0, 0), 6, "lf6"), ((0, 1), 10, "lf10")]:
        ax = fig.add_subplot(ins_gs[r, c])
        for tag, col, ls, lw, zo in series:
            mat = pp[tag][key_lf]
            q16, q50, q84 = np.nanpercentile(mat, [16, 50, 84], axis=0)
            if tag == "joint":
                q02, q97 = np.nanpercentile(mat, [2.5, 97.5], axis=0)
                ax.fill_between(muv, q02, q97, color=BAND_J95, alpha=0.88, lw=0, zorder=1)
                ax.fill_between(muv, q16, q84, color=BAND_J68, alpha=0.78, lw=0, zorder=2)
            ax.plot(muv, q50, color=col, ls=ls, lw=1.25, zorder=zo + 0.5)
        pts = obs34["observations"][str(z_val)]
        mx = np.array([q["muv"] for q in pts])
        ph = np.array([q["phi"] for q in pts])
        sg = np.array([0.5 * (q["sigma_minus"] + q["sigma_plus"]) for q in pts])
        lp = np.log10(np.maximum(ph, 1e-8))
        up = np.log10(np.maximum(ph + sg, 1e-8)) - lp
        lo_pos = ph - sg > 0
        lo = np.where(lo_pos, lp - np.log10(np.maximum(ph - sg, 1e-8)), 0.35)
        ax.errorbar(mx, lp, yerr=[lo, up], fmt="o", ms=2.6, mfc="white", mec=COL_INK, mew=0.7,
                    ecolor=COL_INK, elinewidth=0.65, capsize=1.3, uplims=~lo_pos, zorder=6)
        ax.set(xlim=(-20.3, -13.2), ylim=(-5.2, -1.2) if z_val == 6 else (-5.2, -2.5),
               xticks=[-20, -17, -14], xlabel=r"$M_{\rm UV}$", ylabel=r"$\log_{10}\phi$")
        ax.set_title(rf"UV LF ($z={z_val}$)", fontsize=8.4, fontweight="bold", pad=3.0)
        format_nl_axes(ax, grid=True, lw=1.05, maj_len=3.6, min_len=2.0, tick_size=COMPACT_PT)

    ax_x = fig.add_subplot(ins_gs[1, 0])
    for tag, col, ls, lw, zo in series:
        mat = pp[tag]["xh"]
        q02, q16, q50, q84, q97 = np.percentile(mat, [2.5, 16, 50, 84, 97.5], axis=0)
        if tag == "joint":
            ax_x.fill_between(z32, q02, q97, color=BAND_J95, alpha=0.88, lw=0, zorder=1)
            ax_x.fill_between(z32, q16, q84, color=BAND_J68, alpha=0.78, lw=0, zorder=2)
        ax_x.plot(z32, q50, color=col, ls=ls, lw=1.25, zorder=zo + 0.5)
    ax_x.plot(z32, cache["setup_xh_bt10_0"], color=COL_INK, ls=":", lw=1.0, zorder=5)
    ax_x.errorbar([5.9], [0.06], yerr=[[0.0], [0.05]], fmt="v", ms=3.2, color=COL_INK, elinewidth=0.8, capsize=1.6, zorder=6)
    ax_x.set(xlim=(5.0, 15.0), ylim=(-0.03, 1.05), xlabel=r"Redshift $z$", ylabel=r"$\bar{x}_{\rm HI}$")
    ax_x.set_title("Neutral fraction", fontsize=8.4, fontweight="bold", pad=3.0)
    format_nl_axes(ax_x, grid=True, lw=1.05, maj_len=3.6, min_len=2.0, tick_size=COMPACT_PT)

    ax_p = fig.add_subplot(ins_gs[1, 1])
    for tag, col, ls, lw, zo in series:
        mat = np.maximum(pp[tag]["ps10"], 0.1)
        q02, q16, q50, q84, q97 = np.percentile(mat, [2.5, 16, 50, 84, 97.5], axis=0)
        if tag == "joint":
            ax_p.fill_between(k10, q02, q97, color=BAND_J95, alpha=0.88, lw=0, zorder=1)
            ax_p.fill_between(k10, q16, q84, color=BAND_J68, alpha=0.78, lw=0, zorder=2)
        ax_p.plot(k10, q50, color=col, ls=ls, lw=1.25, zorder=zo + 0.5)
    ax_p.errorbar(k10[::3], np.maximum(mock10[::3], 0.15), yerr=sig_h10[::3], fmt="o", ms=2.8,
                  mfc="white", mec=COL_INK, mew=0.8, ecolor=COL_INK, elinewidth=0.65, capsize=1.3, zorder=6)
    ax_p.set(xscale="log", yscale="log", xlim=(0.095, 1.05), ylim=(0.3, 120.0),
             xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$", ylabel=r"$\Delta^2_{21}\ [\mathrm{mK}^2]$")
    ax_p.set_title(r"21-cm PS ($z=10$)", fontsize=8.4, fontweight="bold", pad=3.0)
    format_nl_axes(ax_p, grid=True, lw=1.05, maj_len=3.6, min_len=2.0, tick_size=COMPACT_PT)

    handles = [
        Line2D([0], [0], color=COL_ORANGE, ls="-.", lw=1.5, label=r"Non-21-cm ($D_0$)"),
        Line2D([0], [0], color=COL_BT10_2, ls="--", lw=1.5, label="21-cm only"),
        Patch(facecolor=BAND_J68, edgecolor=COL_BT10, lw=1.2, label=r"Joint ($D_1$, 68/95%)"),
        Line2D([0], [0], marker="*", color="none", mfc=COL_INK, mec="white", mew=0.35, ms=7.2, label="BT10 1 truth"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=4, fontsize=MATH_PT, handlelength=2.0, columnspacing=1.3, frameon=False,
    )
    fig.text(
        0.5, 0.927,
        r"BT10 1 ($k_p=10\,h\,\mathrm{Mpc}^{-1},\ m_s=2.5$): 10D marginals and posterior-predictive 68/95% bands",
        ha="center", fontsize=MATH_PT, color="0.25",
    )
    save_fig(fig, "fig_park_10d_corner")


# =============================================================================
# FIG. 4: 2x2 (k_p, m_s) Contours & Reconstructed P_lin(k)/P_PL(k) (with D_0)
# =============================================================================
def draw_fig4_kpms_pk(cache: dict[str, np.ndarray], truths: dict[str, np.ndarray]) -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_nonlinear_style()
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 126 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 2, left=0.085, right=0.98, top=0.883, bottom=0.103, wspace=0.18, hspace=0.50)
    k_grid = cache["power_k"]
    k_ny = 9.49

    panels = [
        (0, [("pl_0", "PL 1", COL_PL), ("bt10_0", "BT10 1", COL_BT10)]),
        (1, [("bt10_1", "BT10 2", COL_BT10_2), ("bt3_0", "BT3 1", COL_BT3)]),
    ]

    q16_d0, q50_d0, q84_d0 = cache["power_D0"]

    for col_i, pair in panels:
        ax_t = fig.add_subplot(gs[0, col_i])
        ax_b = fig.add_subplot(gs[1, col_i])

        # D0 baseline 68% contour in top panel
        xc, yc, d, lv = contour_grid(cache, "D0")
        ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[COL_GRAY], linewidths=[1.05], linestyles=["--"], alpha=0.85, zorder=1.2)
        ax_t.axhline(NS, color="0.35", ls=":", lw=0.85, zorder=1.0)

        # D0 baseline 68% band & median in bottom panel
        ax_b.fill_between(k_grid, q16_d0, q84_d0, color="0.72", alpha=0.22, lw=0, zorder=1.1)
        ax_b.plot(k_grid, q16_d0, color=COL_GRAY, ls="--", lw=0.65, alpha=0.65, zorder=1.3)
        ax_b.plot(k_grid, q84_d0, color=COL_GRAY, ls="--", lw=0.65, alpha=0.65, zorder=1.3)
        ax_b.plot(k_grid, q50_d0, color=COL_GRAY, ls="--", lw=1.35, label=r"$D_0$ (LF+$\tau_e$+$x_{\rm HI}$)", zorder=1.8)

        for short, lbl, col in pair:
            tr = truths[short]

            # Top: 2D (log10 k_p, m_s)
            xc, yc, d, lv = contour_grid(cache, f"only21_{short}")
            ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[1.05], linestyles=["-."], alpha=0.9, zorder=2.2)

            xc, yc, d, lv = contour_grid(cache, f"D1_{short}")
            top_l = float(d.max()) * 1.05 + 1e-12
            ax_t.contourf(xc, yc, d, levels=[lv[1], top_l], colors=[col], alpha=0.17, zorder=2.5)
            ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[1.55], zorder=3.0)

            xc, yc, d, lv = contour_grid(cache, f"linear_D1_{short}")
            ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[1.05], linestyles=[":"], alpha=0.95, zorder=3.3)

            if tr[9] > NS:
                ax_t.plot(np.log10(tr[8]), tr[9], marker="*", ms=8.0, mfc=col, mec="white", mew=0.55, ls="none", zorder=5.0)

            # Bottom: reconstructed log10(P_lin/P_PL)
            q16, q50, q84 = cache[f"power_D1_{short}"]
            q50_21 = cache[f"power_only21_{short}"][1]
            ax_b.fill_between(k_grid, q16, q84, color=col, alpha=0.18, lw=0, zorder=2.0)
            ax_b.plot(k_grid, q50, color=col, ls="-", lw=1.65, label=rf"{lbl} Joint", zorder=3.2)
            ax_b.plot(k_grid, q50_21, color=col, ls="-.", lw=1.15, alpha=0.9, zorder=2.8)
            rat_tr = log10_pk_ratio(k_grid, tr[8:9], tr[9:10])[0]
            ax_b.plot(k_grid, rat_tr, color=col, ls=":", lw=1.7, zorder=4.2)

        ax_t.set_xlim(0.0, np.log10(30.0))
        ax_t.set_xticks([0.0, np.log10(3.0), np.log10(10.0), np.log10(30.0)])
        ax_t.set_xticklabels(["1", "3", "10", "30"])
        ax_t.set(ylim=(0.5, 4.0), xlabel=r"Break wavenumber $k_p\ [h\,\mathrm{Mpc}^{-1}]$",
                 ylabel=r"Small-scale slope $m_s$" if col_i == 0 else "")
        ax_t.set_title("(a) PL 1 & BT10 1" if col_i == 0 else "(b) BT10 2 & BT3 1", loc="left", fontsize=9.0, pad=5.0)
        format_nl_axes(ax_t, grid=True, minor_x=False, minor_y=True)

        # Nonlinear-style k_Ny shading + rotated label
        ax_b.axvspan(k_ny, 30.0, color="0.82", alpha=0.28, lw=0, zorder=0)
        ax_b.axvline(k_ny, color="0.25", ls="--", lw=0.95, zorder=1.0)
        ax_b.axhline(0.0, color="0.35", ls=":", lw=0.8, zorder=1.0)
        ax_b.text(k_ny * 0.94, 1.38, r"$k_{\rm Ny}$", rotation=90, ha="right", va="top", fontsize=MATH_PT, color="0.25")
        ax_b.set(
            xscale="log", xlim=(1.0, 30.0), ylim=(-0.20, 1.48),
            xlabel=r"Wavenumber $k\ [h\,\mathrm{Mpc}^{-1}]$",
            ylabel=r"$\log_{10}[P_{\rm lin}(k)/P_{\rm PL}(k)]$" if col_i == 0 else "",
        )
        ax_b.set_xticks([1, 3, 10, 30])
        ax_b.set_xticklabels(["1", "3", "10", "30"])
        ax_b.set_title(r"(c) Reconstructed $P_{\rm lin}(k)$" if col_i == 0 else r"(d) Reconstructed $P_{\rm lin}(k)$",
                       loc="left", fontsize=MATH_PT, pad=5.0)
        ax_b.legend(loc="upper left", fontsize=MATH_PT, handlelength=1.8, labelspacing=0.25,
                    frameon=True, facecolor="white", framealpha=0.82, edgecolor="none")
        format_nl_axes(ax_b, grid=True, minor_x=True, minor_y=True)

    handles = [
        Line2D([0], [0], color=COL_GRAY, ls="--", lw=1.3, label=r"$D_0$ (LF + $\tau_e$ + $x_{\rm HI}$)"),
        Line2D([0], [0], color=COL_INK, ls="-.", lw=1.25, label="21-cm only"),
        Line2D([0], [0], color=COL_INK, ls="-", lw=1.6, label=r"Joint $D_1$"),
        Line2D([0], [0], color=COL_INK, ls=":", lw=1.5, label=r"Uniform $k_p$ (a–b) / input (c–d)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=4, fontsize=MATH_PT, handlelength=1.9, handletextpad=0.5, columnspacing=0.95, frameon=False,
    )
    save_fig(fig, "fig_park_kpms_pk")


# =============================================================================
# FIG. 5: Native Light-Cone & 32-Trial Noise Recovery (Redrawn in Nonlinear Style)
# =============================================================================
def draw_fig5_native_noise() -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    apply_nonlinear_style()
    data = json.loads((QA / "noise_summary.json").read_text())
    labels = ("PL 1", "PL 2", "BT10 1", "BT10 2", "BT3 1", "BT3 2")
    priors = ("log", "linear")
    prior_titles = (r"Log-uniform $k_p$", r"Uniform $k_p$")

    fig = plt.figure(figsize=(144 * MM_TO_IN, 107 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.28, 1.0],
        left=0.097, right=0.98, top=0.856, bottom=0.11,
        wspace=0.14, hspace=0.25,
    )

    for row, (prior, ptitle) in enumerate(zip(priors, prior_titles)):
        ax_l = fig.add_subplot(gs[row, 0])
        ax_r = fig.add_subplot(gs[row, 1], sharey=ax_l)
        y = np.arange(6)[::-1]

        # D0 baseline 95% gray band on left
        lo, _, hi = data["D0"][prior]["quantiles"][1]
        ax_l.axvspan(lo, hi, color="0.84", alpha=0.38, lw=0, zorder=0)

        for ax in (ax_l, ax_r):
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.set_ylim(-0.65, 5.65)
            ax.axhline(1.5, color="0.72", lw=0.75, ls="-", zorder=0.5)
            ax.axhline(3.5, color="0.72", lw=0.75, ls="-", zorder=0.5)

        ax_l.set(xlim=(-0.39, 1.92), xticks=[0.0, 0.5, 1.0, 1.5])
        ax_r.set(xlim=(-0.04, 1.04), xticks=[0.0, 0.25, 0.5, 0.75, 1.0])
        ax_r.tick_params(labelleft=False)

        for num, (_, target) in enumerate(data["targets"].items()):
            r = target[prior]
            # Left: Emulator mock vs Native mock 95% intervals
            for offset, origin, col, mk, mfc in (
                (0.16, "emulator_mock", COL_GRAY, "s", "white"),
                (-0.16, "native_mock", COL_PL, "o", COL_PL),
            ):
                yy = y[num] + offset
                item = r[origin]
                if not item["sampling_pass"]:
                    continue
                a, b, c = item["quantiles"][1]
                ax_l.plot([a, c], [yy, yy], color=col, lw=1.45, zorder=3)
                ax_l.plot(b, yy, marker=mk, ms=4.2, mfc=mfc, mec=col, mew=1.0, zorder=4)
            # Truth vertical crimson tick
            ax_l.plot([target["truth"][1]] * 2, [y[num] - 0.34, y[num] + 0.34], color=COL_BT3, lw=2.0, zorder=5)

            # Right: 32 independent noise trials
            arm = r["arms"]["diagonal"]
            for offset, key, col, mk in (
                (0.16, "contains30", COL_BT10, "o"),
                (-0.16, "above95", COL_BT3, "^"),
            ):
                yy = y[num] + offset
                ev = arm[key]
                ax_r.plot(ev["wilson_envelope"], [yy, yy], color=col, lw=1.15, alpha=0.85, zorder=2.5)
                low, high = ev["fraction_bounds"]
                if low == high:
                    ax_r.plot(low, yy, marker=mk, ms=4.6, mfc="white", mec=col, mew=1.1, zorder=4)
                else:
                    ax_r.plot([low, high], [yy, yy], color=col, lw=3.6, solid_capstyle="butt", zorder=4)

        p_l = ("a", "c")[row]
        p_r = ("b", "d")[row]
        ax_l.set_title(f"({p_l}) Noiseless — {ptitle}", loc="left", fontsize=MATH_PT, pad=4.5)
        ax_r.set_title(f"({p_r}) 32 trials — {ptitle}", loc="left", fontsize=MATH_PT, pad=4.5)
        format_nl_axes(ax_l, grid=True, minor_x=True, minor_y=False)
        format_nl_axes(ax_r, grid=True, minor_x=True, minor_y=False)
        ax_l.yaxis.grid(False)
        ax_r.yaxis.grid(False)

        if row == 1:
            ax_l.set_xlabel(r"$\log_{10}[P_{\rm lin}(30)/P_{\rm PL}(30)]$")
            ax_r.set_xlabel("Fraction of 32 noisy trials")
        else:
            ax_l.tick_params(labelbottom=False)
            ax_r.tick_params(labelbottom=False)

    handles = [
        Line2D([0], [0], color=COL_GRAY, lw=1.45, marker="s", mfc="white", mec=COL_GRAY, mew=1.0, ms=4.5, label="Emulator"),
        Line2D([0], [0], color=COL_PL, lw=1.45, marker="o", mfc=COL_PL, mec=COL_PL, ms=4.5, label="Native"),
        Line2D([0], [0], color=COL_BT3, lw=0, marker="|", ms=9, mew=2.0, label="Input"),
        Patch(facecolor="0.84", edgecolor="0.55", lw=0.6, label=r"$D_0$ 95%"),
        Line2D([0], [0], color=COL_BT10, lw=1.2, marker="o", mfc="white", mec=COL_BT10, mew=1.1, ms=4.6, label="Covers input"),
        Line2D([0], [0], color=COL_BT3, lw=1.2, marker="^", mfc="white", mec=COL_BT3, mew=1.1, ms=4.8, label=r"$p_+ > 0.95$"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=6, fontsize=MATH_PT, handlelength=1.25, handletextpad=0.40, columnspacing=0.75, frameon=False,
    )
    save_fig(fig, "fig_park_native_noise")


# =============================================================================
# FIG. 6: Matched-History PL Thermal Controls (Nonlinear 3-Color Triad)
# =============================================================================
def draw_fig6_thermal_match(ref: dict) -> None:
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_nonlinear_style()
    with (
        np.load(INPUTS / "thermal_pairs.npz") as tp,
        np.load(INPUTS / "joint_pairs.npz") as jp,
        np.load(INPUTS / "bt3_init_pairs.npz") as b3i,
        np.load(INPUTS / "bt3_joint_pairs.npz") as b3j,
    ):
        z = tp["z"]
        rows_cfg = [
            ("BT10 1", tp["hist"][0].mean(0), tp["hist"][1].mean(0), jp["hist"][1].mean(0),
             tp["ps"][0].mean(0), tp["ps"][1].mean(0), jp["ps"][1].mean(0), "50.99", "0.95", (2.5, 350.0)),
            ("BT10 2", tp["hist"][2].mean(0), tp["hist"][3].mean(0), jp["hist"][7].mean(0),
             tp["ps"][2].mean(0), tp["ps"][3].mean(0), jp["ps"][7].mean(0), "7.83", "0.47", (2.5, 1600.0)),
            ("BT3 1", b3i["hist"][0].mean(0), b3i["hist"][1].mean(0), b3j["hist"][2].mean(0),
             b3i["ps"][0].mean(0), b3i["ps"][1].mean(0), b3j["ps"][2].mean(0), "118.97", "3.65", (2.5, 650.0)),
        ]

    fig = plt.figure(figsize=(140 * MM_TO_IN, 116 * MM_TO_IN))
    gs = gridspec.GridSpec(3, 3, left=0.098, right=0.97, top=0.87, bottom=0.115, wspace=0.50, hspace=0.21)
    zsel = (z >= 6.0) & (z <= 15.0)
    mask_idx = np.flatnonzero(ref["mask_1024"])
    iz11 = int(np.argmin(np.abs(ref["z32"] - 11.0)))
    sel11 = mask_idx // 32 == iz11
    k11 = ref["k32"][mask_idx[sel11] % 32]
    sig_h = ref["sigma_obs"][sel11]
    with np.load(INPUTS / "v4_inference.npz") as vf:
        sig_e = vf["oof_bin_floor"][sel11]

    for r_i, (name, h_bt, h_fix, h_jnt, p_bt, p_fix, p_jnt, d_fix, d_jnt, t_ylim) in enumerate(rows_cfg):
        is_bot = r_i == len(rows_cfg) - 1
        # Col 1: x_HI(z)
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.plot(z[zsel], h_bt[zsel, 0], color=COL_PL, ls="-", lw=1.75)
        ax0.plot(z[zsel], h_fix[zsel, 0], color=COL_BT3, ls="--", lw=1.55)
        ax0.plot(z[zsel], h_jnt[zsel, 0], color=COL_BT10, ls="-.", lw=1.65)
        ax0.set(xlim=(6, 15), ylim=(-0.03, 1.05),
                ylabel=rf"{name}   $\bar{{x}}_{{\rm HI}}$",
                xticks=[6, 9, 12, 15], xlabel=r"Redshift $z$" if is_bot else "")
        if r_i == 0:
            ax0.set_title("(a) Ionization history", loc="left", fontsize=8.8, pad=4.5)
        format_nl_axes(ax0, grid=True)
        if not is_bot:
            ax0.tick_params(labelbottom=False)

        # Col 2: T_k & T_s (K)
        ax1 = fig.add_subplot(gs[r_i, 1])
        ax1.plot(z[zsel], h_bt[zsel, 1], color=COL_PL, ls="-", lw=1.7)
        ax1.plot(z[zsel], h_fix[zsel, 1], color=COL_BT3, ls="--", lw=1.45)
        ax1.plot(z[zsel], h_jnt[zsel, 1], color=COL_BT10, ls="-.", lw=1.55)
        ax1.plot(z[zsel], h_bt[zsel, 2], color=COL_PL, ls="-", lw=1.05, alpha=0.45)
        ax1.plot(z[zsel], h_fix[zsel, 2], color=COL_BT3, ls="--", lw=0.95, alpha=0.55)
        ax1.plot(z[zsel], h_jnt[zsel, 2], color=COL_BT10, ls="-.", lw=1.05, alpha=0.65)
        if r_i == 0:
            ax1.text(0.96, 0.82, r"$T_k$ bold, $T_s$ light", transform=ax1.transAxes,
                     fontsize=MATH_PT, color="0.2", ha="right",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0))
            ax1.set_title("(b) Temperatures", loc="left", fontsize=8.8, pad=4.5)
        ax1.set(yscale="log", xlim=(6, 15), ylim=t_ylim,
                ylabel=r"$T_k,\ T_s\ [\mathrm{K}]$", xticks=[6, 9, 12, 15], xlabel=r"Redshift $z$" if is_bot else "")
        format_nl_axes(ax1, grid=True)
        if not is_bot:
            ax1.tick_params(labelbottom=False)

        # Col 3: z=11 HERA PS
        ax2 = fig.add_subplot(gs[r_i, 2])
        yb, yf, yj = p_bt[sel11], p_fix[sel11], p_jnt[sel11]
        sig_tot = np.sqrt(sig_h**2 + (0.2 * yb) ** 2 + sig_e**2)
        ax2.fill_between(k11, np.maximum(yb - sig_tot, 0.2), yb + sig_tot, color="0.82", alpha=0.48, lw=0, zorder=1)
        ax2.plot(k11, np.maximum(yb, 0.2), color=COL_PL, ls="-", lw=1.7,
                 marker="o", ms=3.3, mfc="white", mec=COL_PL, mew=0.85, markevery=(0, 3), zorder=3)
        ax2.plot(k11, np.maximum(yf, 0.2), color=COL_BT3, ls="--", lw=1.55,
                 marker="^", ms=3.5, mfc="white", mec=COL_BT3, mew=0.85, markevery=(1, 3), zorder=2.5)
        ax2.plot(k11, np.maximum(yj, 0.2), color=COL_BT10, ls="-.", lw=1.6,
                 marker="s", ms=3.1, mfc="white", mec=COL_BT10, mew=0.85, markevery=(2, 3), zorder=3.5)
        badge_col = COL_BT3 if name == "BT3 1" else COL_INK
        ax2.text(
            0.5, 0.095, rf"$D$  {d_fix} → {d_jnt}", ha="center",
            transform=ax2.transAxes, fontsize=TICK_PT, color=badge_col,
            bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor=badge_col, lw=0.75, alpha=0.94),
        )
        ax2.set(xscale="log", yscale="log", xlim=(0.095, 1.05), ylim=(1.5, 420.0),
                ylabel=r"$\Delta^2_{21}\ [\mathrm{mK}^2]$",
                xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$" if is_bot else "")
        if r_i == 0:
            ax2.set_title(r"(c) Power at $z=11$", loc="left", fontsize=8.8, pad=4.5)
        format_nl_axes(ax2, grid=True)
        if not is_bot:
            ax2.tick_params(labelbottom=False)

    handles = [
        Line2D([0], [0], color=COL_PL, ls="-", lw=1.75, marker="o", ms=4.1, mfc="white", mec=COL_PL, mew=0.9, label="Native BT (two phases)"),
        Line2D([0], [0], color=COL_BT3, ls="--", lw=1.55, marker="^", ms=4.3, mfc="white", mec=COL_BT3, mew=0.9, label="Fixed-astro PL"),
        Line2D([0], [0], color=COL_BT10, ls="-.", lw=1.65, marker="s", ms=3.9, mfc="white", mec=COL_BT10, mew=0.9, label=r"Joint PL refit ($x_{\rm HI}, T_k, T_s$)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3,
               fontsize=MATH_PT, handlelength=2.0, columnspacing=1.1, frameon=False)
    save_fig(fig, "fig_thermal_match")


def load_all_chains(directory: Path) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    sources = json.loads((INPUTS / "park_sources.json").read_text())
    checked(directory, sources)
    chain_files = {Path(name).stem: directory / name for name in sources}
    chains, metas = {}, {}
    for key, path in chain_files.items():
        arr, meta = load_flat_chain(path)
        chains[key] = arr
        metas[key] = meta
    return chains, metas


def freeze_marginals(chains: dict, payload: dict) -> None:
    """Store the original density grids and power percentiles, never the private draws."""
    def store_contour(name, *args, **kwargs):
        x, y, density, levels = contour_2d(*args, **kwargs)
        payload[f"{name}_x"] = x
        payload[f"{name}_y"] = y
        payload[f"{name}_density"] = density
        payload[f"{name}_levels"] = levels

    for tag, key in CORNER_CHAINS.items():
        arr = chains[key]
        values = [np.log10(arr[:, k]) if log else arr[:, k] for k, _, _, _, log in CORNER_SPECS]
        for i, vy in enumerate(values):
            ylim = CORNER_SPECS[i][2]
            payload[f"corner_{tag}_{i}"] = smooth_1d(vy, *ylim)
            for j in range(i):
                store_contour(f"corner_{tag}_{i}_{j}", values[j], vy, *CORNER_SPECS[j][2], *ylim)

    k = payload["power_k"] = np.geomspace(1.0, 30.0, 75)
    for key, arr in chains.items():
        kp, ms = arr[:, 8], arr[:, 9]
        args = (np.log10(kp), ms, 0.0, np.log10(30.0), 0.5, 4.0)
        joint = key.startswith("D1_")
        if joint:
            store_contour(f"linear_{key}", *args, w=kp, bins=36, sigma=1.9)
        store_contour(key, *args, bins=38 if joint else 36, sigma=1.7 if joint else 1.9)
        # Preserve the published power projection stride and pointwise percentiles.
        stride = max(1, len(arr) // 4000)
        ratio = log10_pk_ratio(k, kp[::stride], ms[::stride])
        payload[f"power_{key}"] = np.percentile(ratio, [16, 50, 84], axis=0)


def contour_grid(cache, name):
    return tuple(cache[f"{name}_{field}"] for field in ("x", "y", "density", "levels"))


def run_compute(chains: dict[str, np.ndarray], metas: dict[str, dict], truths: dict[str, np.ndarray], ref: dict) -> None:
    from forecast import Surrogate, optical_depth

    uvlf = PLUVLF(INPUTS / "uvlf_10d_hst_jwst34_table.npz", width=WIDTH)
    surr = Surrogate(INPUTS, device="cpu", pl_width=WIDTH)

    summary = {"chains": {}, "truths": {k: v.tolist() for k, v in truths.items()}}
    for key, arr in chains.items():
        summary["chains"][key] = {
            "meta": metas[key],
            "log": summarize_chain(arr, "log"),
            "linear": summarize_chain(arr, "linear"),
        }

    z32 = ref["z32"]
    mask_idx = np.flatnonzero(ref["mask_1024"])
    iz10 = int(np.argmin(np.abs(z32 - 10.0)))
    sel10 = mask_idx // 32 == iz10
    muv_setup = np.linspace(-20.5, -13.0, 90)
    muv_pp = np.linspace(-20.4, -13.2, 55)

    payload = {
        "muv_setup": muv_setup,
        "muv_pp": muv_pp,
        "floor10": surr.oof_bin_floor[sel10],
    }
    for short, *_ in CASES:
        tr = truths[short]
        payload[f"setup_lf6_{short}"] = eval_uvlf_curves(uvlf, tr, 6.0, muv_setup)[0]
        payload[f"setup_lf10_{short}"] = eval_uvlf_curves(uvlf, tr, 10.0, muv_setup)[0]
        xh = surr.predict_history(tr[None, :])[0]
        payload[f"setup_xh_{short}"] = xh
        payload[f"setup_tau_{short}"] = np.array(float(optical_depth(xh[None, :], z32)[0]))

    rng = np.random.default_rng(20261221)
    n_pp = 320
    for tag, cname in CORNER_CHAINS.items():
        arr = chains[cname]
        sub = arr[rng.integers(0, len(arr), size=n_pp)]
        payload[f"pp_{tag}_lf6"] = eval_uvlf_curves(uvlf, sub, 6.0, muv_pp)
        payload[f"pp_{tag}_lf10"] = eval_uvlf_curves(uvlf, sub, 10.0, muv_pp)
        payload[f"pp_{tag}_xh"] = surr.predict_history(sub)
        ps, _ = surr.predict_ps_and_sig(sub)
        payload[f"pp_{tag}_ps10"] = ps[:, sel10]

    freeze_marginals(chains, payload)
    dest = OUTPUT / "inputs" / PLOT_INPUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **payload)
    write_json(OUTPUT / "qa/park_10d_summary.json", summary)
    print(f"Wrote plot inputs to {dest}")


@mpl.rc_context()
def run_plot(source: Path = INPUTS / PLOT_INPUT) -> None:
    with np.load(source) as c, np.load(INPUTS / "ref_bundle_v3.npz") as r:
        cache, ref = dict(c), dict(r)
    obs34 = json.loads((INPUTS / "obs_34.json").read_text())
    truths = load_truths()

    draw_fig1_setup(cache, obs34, ref)
    draw_fig2_attribution()
    draw_fig3_corner(truths["bt10_0"], cache, ref, obs34)
    draw_fig4_kpms_pk(cache, truths)
    draw_fig5_native_noise()
    draw_fig6_thermal_match(ref)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("all", "compute", "plot"), default="plot")
    ap.add_argument("--chains", type=Path, default=CHAINS, help="Archived inputs for compute/all")
    args = ap.parse_args()

    source = INPUTS / PLOT_INPUT
    if args.mode in ("all", "compute"):
        chains, metas = load_all_chains(args.chains)
        with np.load(INPUTS / "ref_bundle_v3.npz") as r:
            run_compute(chains, metas, load_truths(), dict(r))
        source = OUTPUT / "inputs" / PLOT_INPUT
    if args.mode in ("all", "plot"):
        from qa_audit_merged import audit

        run_plot(source)
        audit(OUTPUT, generate=True)


if __name__ == "__main__":
    main()
