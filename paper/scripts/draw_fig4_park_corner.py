"""Generate Fig. 4 (168 mm): Park+19 Fig. 4 style 6D corner plot comparing
UV LF only -> UV LF + tau + xHI(5.9) -> + HERA-272 21-cm PS (PL & BT10),
with a complete 2x2 upper-right observable quartet:
  (top-left) z=6 UV LF + HST data
  (top-right) z=10 UV LF + JWST/HST data
  (bottom-left) Neutral fraction x_HI(z) + McGreer dark-pixel bound
  (bottom-right) Aligned z=10 HERA-272 21-cm power spectrum Delta^2_21(k)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import gaussian_filter1d

from style_prd import (
    AMBER,
    BAND_68,
    BAND_95,
    DOUBLE_COL_MM,
    GRID_FAINT,
    INK,
    MM_TO_IN,
    NAVY,
    SLATE,
    SPINE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    hpd_levels_2d,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
CH_DIR = BASE / "output/ps_models_and_chains_20261126/chains"
ATLAS_DIR = BASE / "21cm-reionization-3d/atlas-data"
PS_JSON = BASE / "output/merged_ab_prd_manuscript/qa/hera272_benchmark_ps.json"
OUT_DIR = BASE / "output/merged_ab_prd_manuscript/figures"

BT10_COL = "#1b7f6e"
CRIMSON = "#b44332"

PARAM_SPECS = [
    (r"$\log_{10}f_{\star,10}$", (-2.25, -0.75), [-2.0, -1.5, -1.0], -1.301),
    (r"$\alpha_\star$", (0.20, 0.85), [0.3, 0.5, 0.7], 0.50),
    (r"$\log_{10}M_{\mathrm{turn}}$", (8.00, 9.55), [8.2, 8.8, 9.4], 8.699),
    (r"$t_\star$", (0.01, 1.00), [0.2, 0.5, 0.8], 0.50),
    (r"$\log_{10}f_{\mathrm{esc},10}$", (-2.75, -0.05), [-2.4, -1.4, -0.4], -1.00),
    (r"$\alpha_{\mathrm{esc}}$", (-1.00, 0.50), [-0.8, -0.2, 0.4], -0.50),
]


def _load_chain(fname: str, col_order: list[int], max_n: int = 80000) -> np.ndarray:
    d = np.load(CH_DIR / fname)
    b = int(d["burnin"]) // int(d["thin"])
    s = d["chain"][b:].reshape(-1, d["chain"].shape[-1])[:, col_order]
    if len(s) > max_n:
        rng = np.random.default_rng(20261128)
        s = s[rng.choice(len(s), size=max_n, replace=False)]
    return s


def _smooth_1d(x: np.ndarray, lo: float, hi: float, bins: int = 56, sigma: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(x, bins=bins, range=(lo, hi), density=True)
    xc = 0.5 * (edges[:-1] + edges[1:])
    y = gaussian_filter1d(hist.astype(float), sigma=sigma, mode="nearest")
    m = float(np.max(y))
    return xc, y / max(m, 1e-30)


def draw_fig4_park_corner() -> dict[str, str]:
    s_lf = _load_chain("pl_lf_only_chain.npz", [0, 1, 2, 3])
    s_non21 = _load_chain("pl_lf_tau_xhi_chain.npz", [0, 1, 2, 3, 4, 5])
    s_pl21 = _load_chain("hera272_pl_kp10_ms0p968_80k_chain.npz", [0, 1, 4, 5, 2, 3])
    s_bt10 = _load_chain("hera272_bt_kp10_ms2p5_80k_chain.npz", [0, 1, 4, 5, 2, 3])

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 174.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        6, 6,
        figure=fig,
        left=0.105, right=0.985, top=0.888, bottom=0.075,
        wspace=0.085, hspace=0.085,
    )

    bottom_axes = []
    for i in range(6):
        lbl_y, (lo_y, hi_y), ticks_y, truth_y = PARAM_SPECS[i]
        for j in range(i + 1):
            lbl_x, (lo_x, hi_x), ticks_x, truth_x = PARAM_SPECS[j]
            ax = fig.add_subplot(gs[i, j])
            if i == 5:
                bottom_axes.append(ax)

            if i == j:
                if i < 4:
                    xc, y = _smooth_1d(s_lf[:, i], lo_x, hi_x)
                    ax.plot(xc, y, color=SLATE, ls="--", lw=1.05, zorder=2.0)
                xc, y = _smooth_1d(s_non21[:, i], lo_x, hi_x)
                ax.plot(xc, y, color=AMBER, ls="-.", lw=1.15, zorder=2.5)
                xc, y = _smooth_1d(s_pl21[:, i], lo_x, hi_x)
                ax.fill_between(xc, 0, y, color=BAND_95, alpha=0.65, lw=0, zorder=1.5)
                ax.plot(xc, y, color=NAVY, ls="-", lw=1.30, zorder=3.0)
                xc, y = _smooth_1d(s_bt10[:, i], lo_x, hi_x)
                ax.plot(xc, y, color=BT10_COL, ls="-", lw=1.10, zorder=3.3)
                ax.axvline(truth_x, color=INK, ls=":", lw=0.75, alpha=0.75, zorder=4.0)
                ax.set(xlim=(lo_x, hi_x), ylim=(0.0, 1.12), xticks=ticks_x, yticks=[])
                for sp_name in ("top", "right", "left"):
                    ax.spines[sp_name].set_visible(False)
                ax.spines["bottom"].set_linewidth(0.75)
                ax.spines["bottom"].set_color(SPINE)
                ax.tick_params(axis="x", direction="in", length=2.5, width=0.65, labelsize=7.5)
            else:
                if i < 4 and j < 4:
                    xc, yc, d, lv = hpd_levels_2d(s_lf[:, j], s_lf[:, i], (lo_x, hi_x), (lo_y, hi_y), bins=34, sigma=1.1)
                    ax.contour(xc, yc, d, levels=[lv[1]], colors=[SLATE], linewidths=0.85, linestyles=["--"], zorder=2.0)
                xc, yc, d, lv = hpd_levels_2d(s_non21[:, j], s_non21[:, i], (lo_x, hi_x), (lo_y, hi_y), bins=34, sigma=1.1)
                ax.contour(xc, yc, d, levels=[lv[1]], colors=[AMBER], linewidths=0.95, linestyles=["-."], zorder=2.4)

                xc, yc, d, lv = hpd_levels_2d(s_pl21[:, j], s_pl21[:, i], (lo_x, hi_x), (lo_y, hi_y), bins=36, sigma=1.1)
                top_l = float(np.max(d)) * 1.05 + 1e-12
                ax.contourf(xc, yc, d, levels=[lv[0], lv[1], top_l], colors=[BAND_95, BAND_68], alpha=0.78, zorder=1.6)
                ax.contour(xc, yc, d, levels=[lv[0], lv[1]], colors=[NAVY, NAVY], linewidths=[0.7, 1.1], linestyles=["-", "-"], zorder=2.8)

                xc, yc, d, lv = hpd_levels_2d(s_bt10[:, j], s_bt10[:, i], (lo_x, hi_x), (lo_y, hi_y), bins=36, sigma=1.1)
                ax.contour(xc, yc, d, levels=[lv[1]], colors=[BT10_COL], linewidths=1.05, linestyles=["-"], zorder=3.2)

                ax.plot(truth_x, truth_y, marker="*", ms=4.5, mfc=INK, mec="white", mew=0.35, ls="none", zorder=4.2)
                ax.set(xlim=(lo_x, hi_x), ylim=(lo_y, hi_y), xticks=ticks_x, yticks=ticks_y)
                format_box_axes(ax, top_ticks=True, right_ticks=True, minor_x=False, minor_y=False, tick_size=7.5)

            if i < 5:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(lbl_x, fontsize=10.0, labelpad=3)
            if j > 0 or i == 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(lbl_y, fontsize=10.0, labelpad=3)

    # Upper-right 2x2 Park+19 observable quartet: z=6 UV LF, z=10 UV LF, x_HI(z), z=10 HERA-272 21-cm PS
    idx_atlas = json.loads((ATLAS_DIR / "index.json").read_text())
    r_bt10 = json.loads((ATLAS_DIR / "runs/run_736b0bfde6c2.json").read_text())
    r_bt3 = json.loads((ATLAS_DIR / "runs/run_3c8b696679a6.json").read_text())
    pl_id = r_bt10["pl_reference"]["pl_id"]
    r_pl = json.loads((ATLAS_DIR / "pl" / f"{pl_id}.json").read_text())

    gs_in = gridspec.GridSpec(
        2, 2,
        figure=fig,
        left=0.585, right=0.980, top=0.875, bottom=0.515,
        wspace=0.40, hspace=0.44,
    )

    # Top row: z=6 and z=10 UV LFs (unified global palette: PL=Navy, BT10=Teal, BT3=Amber)
    lf_models = [(r_pl, NAVY, "-", 1.25), (r_bt10, BT10_COL, "-", 1.25), (r_bt3, AMBER, "-.", 1.15)]
    for col_i, z_str in enumerate(["6", "10"]):
        ax_lf = fig.add_subplot(gs_in[0, col_i])
        z_idx = r_pl["luminosity_function"]["redshift"].index(int(z_str))
        for mjson, col, ls, lw in lf_models:
            c = mjson["luminosity_function"]["curves"][z_idx]
            muv = np.asarray(c["muv"], dtype=float)
            lphi = np.asarray(c["log10_phi"], dtype=float)
            ok = np.isfinite(lphi) & (muv >= -21.0) & (muv <= -12.5)
            ax_lf.plot(muv[ok], lphi[ok], color=col, ls=ls, lw=lw, zorder=3.0)
        # Observed points at M_UV > -20
        for pt in idx_atlas["lf_observations"]["by_display_redshift"][z_str]:
            if pt["muv"] < -20.2 or pt["phi"] <= 0:
                continue
            yval = np.log10(pt["phi"])
            if pt.get("upper_limit"):
                continue
            s_hi = np.log10(pt["phi"] + pt["sigma_plus"]) - yval
            s_lo = yval - np.log10(max(pt["phi"] - pt["sigma_minus"], 1e-8))
            s_lo = min(s_lo, 0.8)
            ax_lf.errorbar(
                pt["muv"], yval, yerr=[[s_lo], [s_hi]],
                fmt="o", ms=2.4, mfc="white", mec=INK, mew=0.6, ecolor=INK, elinewidth=0.6, capsize=1.0, zorder=4.0,
            )
        ax_lf.text(0.06, 0.90, f"UV LF ($z={z_str}$)", transform=ax_lf.transAxes, fontsize=8.4, color=INK, ha="left", va="top")
        ax_lf.set(xlim=(-20.5, -13.0), ylim=(-4.6, -0.3), xticks=[-20, -17, -14], yticks=[-4, -2])
        ax_lf.set_xlabel(r"$M_{\mathrm{UV}}$", fontsize=10.0, labelpad=1.5)
        if col_i == 0:
            ax_lf.set_ylabel(r"$\log_{10}\phi$", fontsize=10.0, labelpad=2.0)
        ax_lf.xaxis.grid(True, color=GRID_FAINT, lw=0.45)
        ax_lf.yaxis.grid(True, color=GRID_FAINT, lw=0.45)
        format_box_axes(ax_lf, top_ticks=True, right_ticks=True, minor_x=False, minor_y=False, tick_size=7.4)

    # Bottom-left: Neutral fraction x_HI(z) + McGreer dark-pixel bound
    ax_xhi = fig.add_subplot(gs_in[1, 0])
    for mjson, col, ls, lw in lf_models:
        zi = np.asarray(mjson["ionization_history"]["redshift"], dtype=float)
        xhi = 1.0 - np.asarray(mjson["ionization_history"]["ionized_fraction"], dtype=float)
        ax_xhi.plot(zi, xhi, color=col, ls=ls, lw=lw, zorder=3.0)
    # McGreer+15 dark-pixel upper limit at z=5.9, x_HI < 0.06 + 0.05
    ax_xhi.plot(5.9, 0.06, marker="v", ms=4.5, mfc=INK, mec=INK, ls="none", zorder=4.5)
    ax_xhi.text(0.95, 0.10, r"Neutral $x_{\mathrm{HI}}(z)$", transform=ax_xhi.transAxes, fontsize=10.0, color=INK, ha="right", va="bottom")
    ax_xhi.set(xlim=(5.2, 15.5), ylim=(-0.05, 1.08), xticks=[6, 10, 14], yticks=[0.0, 0.5, 1.0])
    ax_xhi.set_xlabel(r"Redshift $z$", fontsize=8.6, labelpad=1.5)
    ax_xhi.set_ylabel(r"$x_{\mathrm{HI}}$", fontsize=10.0, labelpad=2.0)
    ax_xhi.xaxis.grid(True, color=GRID_FAINT, lw=0.45)
    ax_xhi.yaxis.grid(True, color=GRID_FAINT, lw=0.45)
    format_box_axes(ax_xhi, top_ticks=True, right_ticks=True, minor_x=False, minor_y=False, tick_size=7.4)

    # Bottom-right: Aligned z=10 HERA-272 21-cm PS
    ps = json.loads(PS_JSON.read_text())
    z272 = np.asarray(ps["z_272"], dtype=float)
    k272 = np.asarray(ps["k_272"], dtype=float)
    sig272 = np.asarray(ps["sigma_hera"], dtype=float)
    pl_ps = np.asarray(ps["ref_pl"], dtype=float)
    b10_ps = np.asarray(ps["ref_bt10"], dtype=float)
    b3_ps = np.asarray(ps["ref_bt3"], dtype=float)

    ax_ps = fig.add_subplot(gs_in[1, 1])
    m10 = np.isclose(z272, 10.0)
    kk = k272[m10]
    yp, yb10, yb3 = pl_ps[m10], b10_ps[m10], b3_ps[m10]
    err = np.hypot(sig272[m10], 0.20 * yp)
    ax_ps.fill_between(kk, np.maximum(yp - err, 0.25), yp + err, color="#c4d6e8", alpha=0.50, lw=0, zorder=1.5)
    ax_ps.plot(kk, yp, color=NAVY, lw=1.25, ls="-", zorder=3.0)
    st = np.arange(0, len(kk), 4)
    ax_ps.errorbar(kk[st], yp[st], yerr=err[st], fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.4, alpha=0.85, zorder=3.2)
    ax_ps.plot(kk, yb10, color=BT10_COL, lw=1.25, ls="-", zorder=3.5)
    ax_ps.plot(kk, yb3, color=AMBER, lw=1.15, ls="-.", zorder=3.6)
    ax_ps.text(0.95, 0.08, r"21-cm PS ($z=10$)", transform=ax_ps.transAxes, fontsize=8.4, color=INK, ha="right", va="bottom")
    ax_ps.set_xscale("log")
    ax_ps.set_yscale("log")
    ax_ps.set(xlim=(0.11, 1.05), ylim=(0.9, 28.0), xticks=[0.2, 0.5, 1.0], yticks=[1, 3, 10])
    ax_ps.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax_ps.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax_ps.set_xlabel(r"$k\ (\mathrm{Mpc}^{-1})$", fontsize=10.0, labelpad=1.5)
    ax_ps.set_ylabel(r"$\Delta^2_{21}\ (\mathrm{mK}^2)$", fontsize=10.0, labelpad=2.0)
    ax_ps.xaxis.grid(True, color=GRID_FAINT, lw=0.45)
    ax_ps.yaxis.grid(True, color=GRID_FAINT, lw=0.45)
    format_box_axes(ax_ps, top_ticks=True, right_ticks=True, minor_x=True, minor_y=True, tick_size=7.4)

    handles = [
        Line2D([], [], color=SLATE, ls="--", lw=1.1, label="UV LF only"),
        Line2D([], [], color=AMBER, ls="-.", lw=1.15, label=r"UV LF + $\tau$ + $x_{\mathrm{HI}}$"),
        Patch(facecolor=BAND_68, edgecolor=NAVY, lw=1.0, label="PL + HERA-272 (68%/95%)"),
        Line2D([], [], color=BT10_COL, ls="-", lw=1.35, label="BT (10, 2.5) + HERA-272 (68%)"),
        Line2D([], [], color=AMBER, ls="-.", lw=1.15, label="BT (3, 2.0) curves"),
        Line2D([], [], ls="none", marker="*", ms=5.5, color=INK, label="Fiducial truth"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.992),
        ncol=3,
        fontsize=10.0,
        columnspacing=0.95,
        handletextpad=0.35,
        labelspacing=0.25,
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig4_park_corner",
        alignment_kwargs={"axes": bottom_axes},
    )


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {"fig4_park_corner": draw_fig4_park_corner()}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
