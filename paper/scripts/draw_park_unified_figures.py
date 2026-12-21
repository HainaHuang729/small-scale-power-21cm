#!/usr/bin/env python3
"""Generate unified Park (2019)-style 10D progression figures and summary JSON.

Outputs:
  paper/qa/park_10d_summary.json
  paper/figures/fig_park_setup.pdf
  paper/figures/fig_park_10d_corner.pdf
  paper/figures/fig_park_kpms_pk.pdf
  paper/figures/fig_thermal_match.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from compute_10d_dual_prior import log10_pk_ratio, weighted_quantiles
from pl_limit import NS, PLUVLF, WIDTH
from products import INPUTS, OUTPUT, QA, write_json

LN10 = np.log(10.0)
CHAINS_DIR = Path(
    "/Users/amadeus/.gemini/antigravity/brain/3449557f-045d-4d9c-9ff6-502630f7153e/scratch/park_chains"
)
FIG_DIR = OUTPUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_PREVIEW = Path(
    "/Users/amadeus/.gemini/antigravity/brain/3449557f-045d-4d9c-9ff6-502630f7153e/scratch/park_figs"
)
OUT_PREVIEW.mkdir(parents=True, exist_ok=True)

TEAL = "#1b7f6e"
CRIMSON = "#b44332"
GOLD = "#b55d15"
SLATE = "#5e6873"
BAND_D0 = "#f1d6b8"
BAND_21 = "#b8e0d8"
BAND_J68 = "#8fb4d4"
BAND_J95 = "#dbe7f2"

CASES = [
    ("pl_0", "PL 1", "pl", 0, SLATE, "--"),
    ("bt10_0", "BT10 1", "bt10", 0, TEAL, "-"),
    ("bt10_1", "BT10 2", "bt10", 1, CRIMSON, "-."),
    ("bt3_0", "BT3 1", "bt3", 0, GOLD, ":"),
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

# 8-parameter corner subset matching Park (2019) + small-scale spectrum
CORNER_SPECS = [
    (0, r"$\log_{10}f_{\star,10}$", (-2.6, -0.4), [-2.2, -1.4, -0.6], False),
    (1, r"$\alpha_\star$", (-0.2, 0.95), [0.0, 0.4, 0.8], False),
    (4, r"$\log_{10}M_{\rm turn}$", (8.0, 10.0), [8.2, 9.0, 9.8], False),
    (5, r"$t_\star$", (0.01, 1.0), [0.2, 0.5, 0.8], False),
    (2, r"$\log_{10}f_{\rm esc,10}$", (-3.0, 0.0), [-2.5, -1.5, -0.5], False),
    (6, r"$\log_{10}L_X$", (38.0, 42.0), [38.5, 40.0, 41.5], False),
    (8, r"$\log_{10}k_p$", (0.0, 1.477), [0.0, 0.7, 1.4], True),
    (9, r"$m_s$", (0.5, 4.0), [1.0, 2.0, 3.0, 4.0], False),
]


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
    # Apply smoothing near f_star=1 cap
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
    lphi = np.where((lphi_base <= -30.0) | (~np.isfinite(lphi_base + log10_duty + log10_deriv)), -30.0, lphi_base + log10_duty + log10_deriv)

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
    import matplotlib.pyplot as plt
    pdf = FIG_DIR / f"{name}.pdf"
    png = OUT_PREVIEW / f"{name}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=160)
    plt.close(fig)
    print(f"Saved {pdf.name} & preview PNG")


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


def draw_fig1_setup(cache: dict, obs34: dict, ref: dict) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 66.0 * MM_TO_IN))
    gs = gridspec.GridSpec(1, 3, left=0.075, right=0.985, top=0.79, bottom=0.19, wspace=0.38)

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
            mx, lp, yerr=[lo, up], fmt=mkr, ms=3.0, mfc="white", mec=INK,
            ecolor=INK, elinewidth=0.65, capsize=1.5, uplims=~lo_pos, zorder=5,
        )
        for short, lbl, _, _, col, ls in CASES:
            if short == "bt10_1":
                continue
            curve = cache[f"setup_lf{z_val}_{short}"]
            ax0.plot(muv, curve + offset, color=col, ls=ls, lw=1.15, zorder=3)
    ax0.text(-19.9, -1.55, r"$z=6$", fontsize=8.5, color=INK)
    ax0.text(-19.9, -5.65, r"$z=10\ (-1\,\mathrm{dex})$", fontsize=8.0, color=INK)
    ax0.set(xlim=(-20.4, -13.0), ylim=(-6.2, -1.1), xlabel=r"$M_{\rm UV}$", ylabel=r"$\log_{10}\phi\ [\mathrm{Mpc}^{-3}\,\mathrm{mag}^{-1}]$")
    ax0.text(0.0, 1.05, "(a) UV LFs (HST+JWST)", transform=ax0.transAxes, fontsize=8.4, fontweight="bold")
    format_box_axes(ax0)

    # Panel (b): Global x_HI(z) + dark pixel + tau_e badges
    ax1 = fig.add_subplot(gs[0, 1])
    z32 = ref["z32"]
    for short, lbl, _, _, col, ls in CASES:
        xh = cache[f"setup_xh_{short}"]
        tau = float(cache[f"setup_tau_{short}"])
        ax1.plot(z32, xh, color=col, ls=ls, lw=1.25, label=rf"{lbl} ($\tau_e={tau:.3f}$)")
    ax1.errorbar([5.9], [0.06], yerr=[[0.0], [0.05]], fmt="v", ms=3.5, color=INK, elinewidth=0.8, capsize=2.0, zorder=6)
    ax1.axvspan(5.0, 5.9, color=GRID_FAINT, alpha=0.8, zorder=0)
    ax1.text(5.15, 0.165, "McGreer+15", fontsize=6.4, color=INK, ha="left")
    ax1.set(xlim=(5.0, 16.0), ylim=(-0.03, 1.05), xlabel=r"Redshift $z$", ylabel=r"$\bar{x}_{\rm HI}(z)$")
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=6.7, handlelength=1.6, labelspacing=0.22)
    ax1.text(0.0, 1.05, r"(b) Ionization & $\tau_e$", transform=ax1.transAxes, fontsize=8.4, fontweight="bold")
    format_box_axes(ax1)

    # Panel (c): Mock HERA-272 Delta^2_21(k, z=10)
    ax2 = fig.add_subplot(gs[0, 2])
    with np.load(INPUTS / "pilot.npz") as pil:
        mocks = {s: pil[f"D1_{s}_mock"] for s, *_ in CASES}
    k10, p_pl, sig_h = _extract_z10_ps(mocks["pl_0"], ref)
    floor10 = cache["floor10"]
    sig_tot = np.sqrt(sig_h**2 + (0.2 * p_pl) ** 2 + floor10**2)
    ax2.fill_between(k10, np.maximum(p_pl - sig_tot, 0.15), p_pl + sig_tot, color=BAND_J95, alpha=0.85, zorder=1)
    for short, lbl, _, _, col, ls in CASES:
        kk, pp, _ = _extract_z10_ps(mocks[short], ref)
        ax2.plot(kk, np.maximum(pp, 0.15), color=col, ls=ls, lw=1.25, zorder=3)
    ax2.set(
        xscale="log", yscale="log", xlim=(0.095, 1.05), ylim=(0.3, 280.0),
        xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$", ylabel=r"$\Delta^2_{21}(k, z=10)\ [\mathrm{mK}^2]$",
    )
    ax2.text(0.0, 1.05, "(c) Mock HERA-272 (z=10)", transform=ax2.transAxes, fontsize=8.4, fontweight="bold")
    format_box_axes(ax2)

    handles = [
        Line2D([0], [0], color=col, ls=ls, lw=1.4, label=lbl) for _, lbl, _, _, col, ls in CASES
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=4, fontsize=8.8, handlelength=2.4, columnspacing=1.8,
    )
    save_fig(fig, "fig_park_setup")


def draw_fig2_corner(
    chains: dict[str, np.ndarray],
    truth: np.ndarray,
    cache: dict,
    ref: dict,
    obs34: dict,
) -> None:
    """Park (2019) Fig. 4 style 8x8 corner for BT10 1 with TRUE posterior-predictive 2x2 inset."""
    n_p = len(CORNER_SPECS)
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 174.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        n_p, n_p, figure=fig,
        left=0.088, right=0.985, top=0.895, bottom=0.066,
        wspace=0.08, hspace=0.08,
    )

    series = [
        ("D0", chains["D0"], AMBER, "-.", BAND_D0, 1.0, 2.0),
        ("only21", chains["only21_bt10_0"], TEAL, "--", BAND_21, 1.05, 2.6),
        ("joint", chains["D1_bt10_0"], NAVY, "-", BAND_J68, 1.25, 3.2),
    ]

    for i in range(n_p):
        idx_y, lbl_y, (ylo, yhi), yticks, log_y = CORNER_SPECS[i]
        ty = np.log10(truth[idx_y]) if log_y else truth[idx_y]
        for j in range(i + 1):
            idx_x, lbl_x, (xlo, xhi), xticks, log_x = CORNER_SPECS[j]
            tx = np.log10(truth[idx_x]) if log_x else truth[idx_x]
            ax = fig.add_subplot(gs[i, j])

            if i == j:
                for tag, arr, col, ls, bcol, lw, zo in series:
                    vx = np.log10(arr[:, idx_x]) if log_x else arr[:, idx_x]
                    xc, yy = smooth_1d(vx, xlo, xhi)
                    if tag == "joint":
                        ax.fill_between(xc, 0, yy, color=BAND_J95, alpha=0.8, lw=0, zorder=1.0)
                    ax.plot(xc, yy, color=col, ls=ls, lw=lw, zorder=zo)
                ax.axvline(tx, color=INK, ls=":", lw=0.75, zorder=4.0)
                ax.set(xlim=(xlo, xhi), ylim=(0.0, 1.12), xticks=xticks, yticks=[])
                for s in ("top", "right", "left"):
                    ax.spines[s].set_visible(False)
                ax.spines["bottom"].set_linewidth(0.65)
                ax.spines["bottom"].set_color(SPINE)
                ax.tick_params(axis="x", direction="in", length=2.2, width=0.55, labelsize=7.0)
            else:
                for tag, arr, col, ls, bcol, lw, zo in series:
                    vx = np.log10(arr[:, idx_x]) if log_x else arr[:, idx_x]
                    vy = np.log10(arr[:, idx_y]) if log_y else arr[:, idx_y]
                    xc, yc, d, lv = contour_2d(vx, vy, xlo, xhi, ylo, yhi)
                    if tag == "joint" and lv[1] > lv[0]:
                        top_l = float(d.max()) * 1.05 + 1e-12
                        ax.contourf(xc, yc, d, levels=[lv[0], lv[1], top_l], colors=[BAND_J95, BAND_J68], alpha=0.82, zorder=1.5)
                        ax.contour(xc, yc, d, levels=[lv[0], lv[1]], colors=[col, col], linewidths=[0.6, 1.0], zorder=zo)
                    elif lv[1] > 0:
                        ax.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[0.85], linestyles=[ls], zorder=zo)
                ax.plot(tx, ty, marker="*", ms=4.0, mfc=INK, mec="white", mew=0.3, ls="none", zorder=4.2)
                ax.set(xlim=(xlo, xhi), ylim=(ylo, yhi), xticks=xticks, yticks=yticks)
                format_box_axes(ax, tick_size=7.0)
                ax.tick_params(axis="both", length=2.2, width=0.5)

            if i < n_p - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(lbl_x, fontsize=8.4, labelpad=2.5)
                ax.tick_params(axis="x", rotation=0)
            if j > 0 or i == 0:
                if i != j:
                    ax.set_yticklabels([])
            else:
                ax.set_ylabel(lbl_y, fontsize=8.4, labelpad=2.5)

    # Upper-right 2x2 TRUE posterior-predictive bands (cached from compute mode)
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

    # Place 2x2 inset cleanly in the empty upper-right space with generous left margin
    ins_gs = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.585, right=0.978, top=0.885, bottom=0.535,
        wspace=0.40, hspace=0.48,
    )

    for (r, c), z_val, key_lf in [((0, 0), 6, "lf6"), ((0, 1), 10, "lf10")]:
        ax = fig.add_subplot(ins_gs[r, c])
        for tag, _, col, ls, bcol, lw, zo in series:
            mat = pp[tag][key_lf]
            q16, q50, q84 = np.nanpercentile(mat, [16, 50, 84], axis=0)
            if tag == "joint":
                q02, q97 = np.nanpercentile(mat, [2.5, 97.5], axis=0)
                ax.fill_between(muv, q02, q97, color=BAND_J95, alpha=0.85, lw=0, zorder=1)
                ax.fill_between(muv, q16, q84, color=BAND_J68, alpha=0.75, lw=0, zorder=2)
            ax.plot(muv, q50, color=col, ls=ls, lw=1.05, zorder=zo + 0.5)
        pts = obs34["observations"][str(z_val)]
        mx = np.array([q["muv"] for q in pts])
        ph = np.array([q["phi"] for q in pts])
        sg = np.array([0.5 * (q["sigma_minus"] + q["sigma_plus"]) for q in pts])
        lp = np.log10(np.maximum(ph, 1e-8))
        up = np.log10(np.maximum(ph + sg, 1e-8)) - lp
        lo_pos = ph - sg > 0
        lo = np.where(lo_pos, lp - np.log10(np.maximum(ph - sg, 1e-8)), 0.35)
        ax.errorbar(mx, lp, yerr=[lo, up], fmt="o", ms=2.4, mfc="white", mec=INK, ecolor=INK, elinewidth=0.55, capsize=1.2, uplims=~lo_pos, zorder=6)
        ax.set(xlim=(-20.3, -13.2), ylim=(-5.2, -1.2) if z_val == 6 else (-5.2, -2.5), xlabel=r"$M_{\rm UV}$", ylabel=r"$\log_{10}\phi$")
        ax.set_title(rf"UV LF ($z={z_val}$)", fontsize=8.5, pad=2.5)
        format_box_axes(ax, tick_size=7.0)

    # Bottom-left inset: x_HI(z)
    ax_x = fig.add_subplot(ins_gs[1, 0])
    for tag, _, col, ls, bcol, lw, zo in series:
        mat = pp[tag]["xh"]
        q02, q16, q50, q84, q97 = np.percentile(mat, [2.5, 16, 50, 84, 97.5], axis=0)
        if tag == "joint":
            ax_x.fill_between(z32, q02, q97, color=BAND_J95, alpha=0.85, lw=0, zorder=1)
            ax_x.fill_between(z32, q16, q84, color=BAND_J68, alpha=0.75, lw=0, zorder=2)
        ax_x.plot(z32, q50, color=col, ls=ls, lw=1.05, zorder=zo + 0.5)
    xh_tr = cache["setup_xh_bt10_0"]
    ax_x.plot(z32, xh_tr, color=INK, ls=":", lw=0.85, zorder=5)
    ax_x.errorbar([5.9], [0.06], yerr=[[0.0], [0.05]], fmt="v", ms=3.0, color=INK, elinewidth=0.7, capsize=1.5, zorder=6)
    ax_x.set(xlim=(5.0, 15.0), ylim=(-0.03, 1.05), xlabel=r"Redshift $z$", ylabel=r"$\bar{x}_{\rm HI}$")
    ax_x.set_title(r"Neutral fraction", fontsize=8.5, pad=2.5)
    format_box_axes(ax_x, tick_size=7.0)

    # Bottom-right inset: z=10 HERA-272 PS
    ax_p = fig.add_subplot(ins_gs[1, 1])
    for tag, _, col, ls, bcol, lw, zo in series:
        mat = np.maximum(pp[tag]["ps10"], 0.1)
        q02, q16, q50, q84, q97 = np.percentile(mat, [2.5, 16, 50, 84, 97.5], axis=0)
        if tag == "joint":
            ax_p.fill_between(k10, q02, q97, color=BAND_J95, alpha=0.85, lw=0, zorder=1)
            ax_p.fill_between(k10, q16, q84, color=BAND_J68, alpha=0.75, lw=0, zorder=2)
        ax_p.plot(k10, q50, color=col, ls=ls, lw=1.05, zorder=zo + 0.5)
    ax_p.errorbar(k10[::3], np.maximum(mock10[::3], 0.15), yerr=sig_h10[::3], fmt="o", ms=2.4, mfc=INK, mec=INK, ecolor=INK, elinewidth=0.55, capsize=1.2, zorder=6)
    ax_p.set(xscale="log", yscale="log", xlim=(0.095, 1.05), ylim=(0.3, 120.0), xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$", ylabel=r"$\Delta^2_{21}\ [\mathrm{mK}^2]$")
    ax_p.set_title(r"21-cm PS ($z=10$)", fontsize=8.5, pad=2.5)
    format_box_axes(ax_p, tick_size=7.0)

    handles = [
        Line2D([0], [0], color=AMBER, ls="-.", lw=1.3, label=r"Non-21-cm ($D_0$)"),
        Line2D([0], [0], color=TEAL, ls="--", lw=1.3, label="21-cm only"),
        Patch(facecolor=BAND_J68, edgecolor=NAVY, lw=1.1, label=r"Joint ($D_1$, 68/95%)"),
        Line2D([0], [0], marker="*", color="none", mfc=INK, mec="white", mew=0.3, ms=6.5, label="BT10 1 truth"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.992),
        ncol=4, fontsize=8.4, handlelength=2.1, columnspacing=1.4,
    )
    fig.text(
        0.53, 0.942,
        r"BT10 1 ($k_p=10\,h\,\mathrm{Mpc}^{-1},\ m_s=2.5$): 10D marginals and posterior-predictive 68/95% bands",
        ha="center", fontsize=8.0, color=SLATE,
    )
    save_fig(fig, "fig_park_10d_corner")


def draw_fig3_kpms_pk(chains: dict[str, np.ndarray], truths: dict[str, np.ndarray]) -> None:
    """2x2: (top) 2D (k_p, m_s) contours D0 vs 21-only vs Joint; (bottom) reconstructed P(k)/P_PL(k)."""
    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 126.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 2, left=0.085, right=0.985, top=0.875, bottom=0.085, wspace=0.20, hspace=0.42)
    k_grid = np.geomspace(1.0, 30.0, 70)
    k_ny = 9.49  # h/Mpc (512 / 250 Mpc * pi / h)

    panels = [
        (0, [("pl_0", "PL 1", NAVY), ("bt10_0", "BT10 1", TEAL)]),
        (1, [("bt10_1", "BT10 2", CRIMSON), ("bt3_0", "BT3 1", GOLD)]),
    ]

    for col_i, pair in panels:
        ax_t = fig.add_subplot(gs[0, col_i])
        ax_b = fig.add_subplot(gs[1, col_i])

        # D0 baseline 68% contour in top panel + 68% band & median in bottom panel
        d0 = chains["D0"]
        xc, yc, d, lv = contour_2d(np.log10(d0[:, 8]), d0[:, 9], 0.0, np.log10(30.0), 0.5, 4.0, bins=36, sigma=1.9)
        ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[SLATE], linewidths=[0.85], linestyles=["--"], alpha=0.7, zorder=1.2)
        ax_t.axhline(NS, color=INK, ls=":", lw=0.75, alpha=0.8, zorder=1.0)

        sub_d0 = d0[:: max(1, len(d0) // 4000)]
        rat_d0 = log10_pk_ratio(k_grid, sub_d0[:, 8], sub_d0[:, 9])
        q16_d0, q50_d0, q84_d0 = np.percentile(rat_d0, [16, 50, 84], axis=0)
        ax_b.fill_between(k_grid, q16_d0, q84_d0, color=SLATE, alpha=0.11, lw=0, zorder=1.1)
        ax_b.plot(k_grid, q16_d0, color=SLATE, ls="--", lw=0.55, alpha=0.55, zorder=1.3)
        ax_b.plot(k_grid, q84_d0, color=SLATE, ls="--", lw=0.55, alpha=0.55, zorder=1.3)
        ax_b.plot(
            k_grid, q50_d0, color=SLATE, ls="--", lw=1.25, alpha=0.95,
            label=r"$D_0$ (LF+$\tau_e$+$x_{\rm HI}$)", zorder=1.8,
        )

        for short, lbl, col in pair:
            tr = truths[short]
            o21 = chains[f"only21_{short}"]
            jnt = chains[f"D1_{short}"]

            # Top: 2D (log10 k_p, m_s) — clean 68% comparison without spaghetti
            xc, yc, d, lv = contour_2d(np.log10(o21[:, 8]), o21[:, 9], 0.0, np.log10(30.0), 0.5, 4.0, bins=36, sigma=1.9)
            ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[0.95], linestyles=["-."], alpha=0.85, zorder=2.2)

            xc, yc, d, lv = contour_2d(np.log10(jnt[:, 8]), jnt[:, 9], 0.0, np.log10(30.0), 0.5, 4.0, bins=38, sigma=1.7)
            top_l = float(d.max()) * 1.05 + 1e-12
            ax_t.contourf(xc, yc, d, levels=[lv[1], top_l], colors=[col], alpha=0.18, zorder=2.5)
            ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[1.35], zorder=3.0)

            # Uniform k_p reweighted 68% dotted
            xc, yc, d, lv = contour_2d(np.log10(jnt[:, 8]), jnt[:, 9], 0.0, np.log10(30.0), 0.5, 4.0, w=jnt[:, 8], bins=36, sigma=1.9)
            ax_t.contour(xc, yc, d, levels=[lv[1]], colors=[col], linewidths=[0.9], linestyles=[":"], alpha=0.9, zorder=3.3)

            if tr[9] > NS:
                ax_t.plot(np.log10(tr[8]), tr[9], marker="*", ms=7.0, mfc=col, mec="white", mew=0.45, ls="none", zorder=5.0)

            # Bottom: reconstructed log10(P/P_PL)
            sub_j = jnt[:: max(1, len(jnt) // 4000)]
            sub_21 = o21[:: max(1, len(o21) // 4000)]
            rat_j = log10_pk_ratio(k_grid, sub_j[:, 8], sub_j[:, 9])
            rat_21 = log10_pk_ratio(k_grid, sub_21[:, 8], sub_21[:, 9])
            q16, q50, q84 = np.percentile(rat_j, [16, 50, 84], axis=0)
            q50_21 = np.percentile(rat_21, 50, axis=0)
            ax_b.fill_between(k_grid, q16, q84, color=col, alpha=0.20, lw=0, zorder=2.0)
            ax_b.plot(k_grid, q50, color=col, ls="-", lw=1.35, label=rf"{lbl} Joint", zorder=3.2)
            ax_b.plot(k_grid, q50_21, color=col, ls="-.", lw=1.0, alpha=0.85, zorder=2.8)
            rat_tr = log10_pk_ratio(k_grid, tr[8:9], tr[9:10])[0]
            ax_b.plot(k_grid, rat_tr, color=col, ls=":", lw=1.45, zorder=4.2)

        ax_t.set_xlim(0.0, np.log10(30.0))
        ax_t.set_xticks([0.0, np.log10(3.0), np.log10(10.0), np.log10(30.0)])
        ax_t.set_xticklabels(["1", "3", "10", "30"])
        ax_t.set(ylim=(0.5, 4.0), xlabel=r"Break wavenumber $k_p\ [h\,\mathrm{Mpc}^{-1}]$", ylabel=r"Small-scale slope $m_s$" if col_i == 0 else "")
        ax_t.text(0.0, 1.04, "(a) PL 1 & BT10 1" if col_i == 0 else "(b) BT10 2 & BT3 1", transform=ax_t.transAxes, fontsize=8.8, fontweight="bold")
        format_box_axes(ax_t)

        ax_b.axvspan(k_ny, 30.0, color=EXTRAP_TINT, alpha=0.95, zorder=0)
        ax_b.axvline(k_ny, color=SPINE, ls=":", lw=0.75, zorder=1.0)
        ax_b.axhline(0.0, color=INK, ls=":", lw=0.7, zorder=1.0)
        ax_b.text(10.3, 1.30, r"Above IC $k_{\rm Ny}$", fontsize=7.0, color=SLATE)
        ax_b.set(
            xscale="log", xlim=(1.0, 30.0), ylim=(-0.22, 1.48),
            xlabel=r"Wavenumber $k\ [h\,\mathrm{Mpc}^{-1}]$",
            ylabel=r"$\log_{10}[P_{\rm lin}(k)/P_{\rm PL}(k)]$" if col_i == 0 else "",
        )
        ax_b.set_xticks([1, 3, 10, 30])
        ax_b.set_xticklabels(["1", "3", "10", "30"])
        ax_b.text(0.0, 1.04, r"(c) Reconstructed $P_{\rm lin}(k)$" if col_i == 0 else r"(d) Reconstructed $P_{\rm lin}(k)$", transform=ax_b.transAxes, fontsize=8.8, fontweight="bold")
        ax_b.legend(loc="upper left", fontsize=7.2, handlelength=1.7, labelspacing=0.25)
        format_box_axes(ax_b)

    handles = [
        Line2D([0], [0], color=SLATE, ls="--", lw=1.15, label=r"$D_0$: LF+$\tau_e$+$x_{\rm HI}$ (68%/med)"),
        Line2D([0], [0], color=INK, ls="-.", lw=1.1, label="21-cm only (68%/med)"),
        Line2D([0], [0], color=INK, ls="-", lw=1.35, label=r"Joint $D_1$ (68%/med, log-u.)"),
        Line2D([0], [0], color=INK, ls=":", lw=1.25, label=r"Unif. $k_p$ (a–b) / Input (c–d)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.992),
        ncol=4, fontsize=7.6, handlelength=2.0, columnspacing=1.0,
    )
    save_fig(fig, "fig_park_kpms_pk")


def draw_fig5_thermal_match(ref: dict) -> None:
    """2x3 native thermal-history & 21-cm PS match for BT10 1 (D=50.99->0.95) and BT10 2 (D=7.83->0.47)."""
    with np.load(INPUTS / "thermal_pairs.npz") as tp, np.load(INPUTS / "joint_pairs.npz") as jp:
        z = tp["z"]
        rows_cfg = [
            ("BT10 1", tp["hist"][0].mean(0), tp["hist"][1].mean(0), jp["hist"][1].mean(0),
             tp["ps"][0].mean(0), tp["ps"][1].mean(0), jp["ps"][1].mean(0), "50.99", "0.95"),
            ("BT10 2", tp["hist"][2].mean(0), tp["hist"][3].mean(0), jp["hist"][7].mean(0),
             tp["ps"][2].mean(0), tp["ps"][3].mean(0), jp["ps"][7].mean(0), "7.83", "0.47"),
        ]

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 100.0 * MM_TO_IN))
    gs = gridspec.GridSpec(2, 3, left=0.075, right=0.985, top=0.87, bottom=0.11, wspace=0.38, hspace=0.30)
    zsel = (z >= 6.0) & (z <= 15.0)
    mask_idx = np.flatnonzero(ref["mask_1024"])
    iz10 = int(np.argmin(np.abs(ref["z32"] - 10.0)))
    sel10 = mask_idx // 32 == iz10
    k10 = ref["k32"][mask_idx[sel10] % 32]
    sig_h = ref["sigma_obs"][sel10]
    with np.load(INPUTS / "v4_inference.npz") as vf:
        sig_e = vf["oof_bin_floor"][sel10]

    for r_i, (name, h_bt, h_fix, h_jnt, p_bt, p_fix, p_jnt, d_fix, d_jnt) in enumerate(rows_cfg):
        # Col 1: x_HI(z)
        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.plot(z[zsel], h_bt[zsel, 0], color=NAVY, lw=1.5, label=name)
        ax0.plot(z[zsel], h_fix[zsel, 0], color=CRIMSON, ls="--", lw=1.25, label=f"Fixed PL")
        ax0.plot(z[zsel], h_jnt[zsel, 0], color=TEAL, ls="-.", lw=1.35, label=f"Joint PL")
        ax0.set(xlim=(6, 15), ylim=(-0.03, 1.05), ylabel=rf"{name}: $\bar{{x}}_{{\rm HI}}$", xlabel=r"Redshift $z$" if r_i == 1 else "")
        if r_i == 0:
            ax0.set_title("(a) Ionization history", fontsize=8.8, fontweight="bold", pad=4.0)
        format_box_axes(ax0)

        # Col 2: T_k & T_s (K)
        ax1 = fig.add_subplot(gs[r_i, 1])
        ax1.plot(z[zsel], h_bt[zsel, 1], color=NAVY, lw=1.45)
        ax1.plot(z[zsel], h_fix[zsel, 1], color=CRIMSON, ls="--", lw=1.15)
        ax1.plot(z[zsel], h_jnt[zsel, 1], color=TEAL, ls="-.", lw=1.25)
        ax1.plot(z[zsel], h_bt[zsel, 2], color=NAVY, lw=1.0, alpha=0.55)
        ax1.plot(z[zsel], h_fix[zsel, 2], color=CRIMSON, ls="--", lw=0.85, alpha=0.6)
        ax1.plot(z[zsel], h_jnt[zsel, 2], color=TEAL, ls="-.", lw=0.95, alpha=0.7)
        ax1.text(0.96, 0.87, r"$T_k$ (bold), $T_s$ (light)", transform=ax1.transAxes, fontsize=6.7, color=SLATE, ha="right")
        ax1.set(yscale="log", xlim=(6, 15), ylim=(2.5, 1600.0) if r_i == 1 else (2.5, 350.0), ylabel=r"$T_k,\ T_s\ [\mathrm{K}]$", xlabel=r"Redshift $z$" if r_i == 1 else "")
        if r_i == 0:
            ax1.set_title("(b) Gas & spin temperatures", fontsize=8.8, fontweight="bold", pad=4.0)
        format_box_axes(ax1)

        # Col 3: z=10 HERA-272 PS
        ax2 = fig.add_subplot(gs[r_i, 2])
        yb, yf, yj = p_bt[sel10], p_fix[sel10], p_jnt[sel10]
        sig_tot = np.sqrt(sig_h**2 + (0.2 * yb) ** 2 + sig_e**2)
        ax2.fill_between(k10, np.maximum(yb - sig_tot, 0.1), yb + sig_tot, color=BAND_J95, alpha=0.85, zorder=1)
        ax2.plot(k10, np.maximum(yb, 0.1), color=NAVY, lw=1.45, zorder=3)
        ax2.plot(k10, np.maximum(yf, 0.1), color=CRIMSON, ls="--", lw=1.25, zorder=2.5)
        ax2.plot(k10, np.maximum(yj, 0.1), color=TEAL, ls="-.", lw=1.35, zorder=3.5)
        ax2.text(
            0.05, 0.10, rf"$D_{{\rm fixed}}={d_fix}$ $\to$ $D_{{\rm joint}}={d_jnt}$",
            transform=ax2.transAxes, fontsize=7.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=SPINE, lw=0.45, alpha=0.92),
        )
        ax2.set(xscale="log", yscale="log", xlim=(0.095, 1.05), ylim=(0.3, 240.0), ylabel=r"$\Delta^2_{21}(z=10)\ [\mathrm{mK}^2]$", xlabel=r"$k\ [\mathrm{Mpc}^{-1}]$" if r_i == 1 else "")
        if r_i == 0:
            ax2.set_title("(c) 21-cm power (z=10)", fontsize=8.8, fontweight="bold", pad=4.0)
        format_box_axes(ax2)

    handles = [
        Line2D([0], [0], color=NAVY, ls="-", lw=1.5, label=r"Native BT10 (2-phase mean)"),
        Line2D([0], [0], color=CRIMSON, ls="--", lw=1.3, label=r"Fixed-astro PL control"),
        Line2D([0], [0], color=TEAL, ls="-.", lw=1.4, label=r"Joint-refit PL control (matches $x_{\rm HI}, T_k, T_s$)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=3, fontsize=8.3, handlelength=2.2, columnspacing=1.5)
    save_fig(fig, "fig_thermal_match")


CACHE_PATH = CHAINS_DIR / "park_pp_cache.npz"


def load_all_chains() -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    chain_files = {
        "D0": CHAINS_DIR / "D0.npz",
        "only21_pl_0": CHAINS_DIR / "only21_pl_0.npz",
        "only21_bt10_0": CHAINS_DIR / "only21_bt10_0.npz",
        "only21_bt10_1": CHAINS_DIR / "only21_bt10_1.npz",
        "only21_bt3_0": CHAINS_DIR / "only21_bt3_0.npz",
        "D1_pl_0": CHAINS_DIR / "D1_pl_0.npz",
        "D1_bt10_0": CHAINS_DIR / "D1_bt10_0.npz",
        "D1_bt10_1": CHAINS_DIR / "D1_bt10_1.npz",
        "D1_bt3_0": CHAINS_DIR / "D1_bt3_0.npz",
    }
    chains = {}
    metas = {}
    for key, path in chain_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing chain: {path}")
        arr, meta = load_flat_chain(path)
        chains[key] = arr
        metas[key] = meta
    return chains, metas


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
        print(
            f"Loaded {key:15s}: n={len(arr):6d}  pblue(log)={summary['chains'][key]['log']['pblue']:.4f}  "
            f"ms={summary['chains'][key]['log']['params']['ms']['med']:.2f}  "
            f"kp={summary['chains'][key]['log']['params']['kp']['med']:.2f}  meta={metas[key]}"
        )
    write_json(QA / "park_10d_summary.json", summary)
    print(f"Wrote {QA / 'park_10d_summary.json'}")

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
    for tag, cname in [("D0", "D0"), ("only21", "only21_bt10_0"), ("joint", "D1_bt10_0")]:
        arr = chains[cname]
        sub = arr[rng.integers(0, len(arr), size=n_pp)]
        payload[f"pp_{tag}_lf6"] = eval_uvlf_curves(uvlf, sub, 6.0, muv_pp)
        payload[f"pp_{tag}_lf10"] = eval_uvlf_curves(uvlf, sub, 10.0, muv_pp)
        payload[f"pp_{tag}_xh"] = surr.predict_history(sub)
        ps, _ = surr.predict_ps_and_sig(sub)
        payload[f"pp_{tag}_ps10"] = ps[:, sel10]

    np.savez_compressed(CACHE_PATH, **payload)
    print(f"Wrote cache {CACHE_PATH}")


def run_plot(chains: dict[str, np.ndarray], truths: dict[str, np.ndarray], ref: dict, obs34: dict) -> None:
    global gridspec, plt, Line2D, Patch
    global AMBER, DOUBLE_COL_MM, EXTRAP_TINT, GRID_FAINT, INK, MM_TO_IN, NAVY, SLATE, SPINE, apply_prd_style, format_box_axes
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from style_prd import (
        AMBER,
        DOUBLE_COL_MM,
        EXTRAP_TINT,
        GRID_FAINT,
        INK,
        MM_TO_IN,
        NAVY,
        SLATE,
        SPINE,
        apply_prd_style,
        format_box_axes,
    )

    apply_prd_style()
    with np.load(CACHE_PATH) as c:
        cache = dict(c)

    draw_fig1_setup(cache, obs34, ref)
    draw_fig2_corner(chains, truths["bt10_0"], cache, ref, obs34)
    draw_fig3_kpms_pk(chains, truths)
    draw_fig5_thermal_match(ref)
    print("ALL_4_NEW_PARK_FIGURES_DONE")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("all", "compute", "plot"), default="all")
    args = ap.parse_args()

    with np.load(INPUTS / "ref_bundle_v3.npz") as r:
        ref = dict(r)
    obs34 = json.loads((INPUTS / "obs_34.json").read_text())
    truths = load_truths()
    chains, metas = load_all_chains()

    if args.mode in ("all", "compute"):
        run_compute(chains, metas, truths, ref)
    if args.mode in ("all", "plot"):
        run_plot(chains, truths, ref, obs34)


if __name__ == "__main__":
    main()
