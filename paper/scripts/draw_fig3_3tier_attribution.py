"""Generate Fig. 3 (168 mm): Unified three-tier 10x10 (k_p, m_s) attribution grids
on the 34-point HST+JWST z=6-10 UV LF + 10D emulator prior box (Palette A: RdBu-refined):
  (a) UV LF (4D astro refit)
  (b) + tau_e + x_HI(5.9) (6D astro refit)
  (c) + HERA-272 (8D astro refit, fixed-PL covariance)
"""
from __future__ import annotations

import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np

from style_prd import (
    DOUBLE_COL_MM,
    MM_TO_IN,
    SLATE,
    SPINE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    panel_header,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
MANUSCRIPT_DIR = BASE / "output/merged_ab_prd_manuscript"
OUT_DIR = MANUSCRIPT_DIR / "figures"
DATA_JSON = MANUSCRIPT_DIR / "qa/prd_3tier_attribution_10x10_jwst34.json"

# Palette A: Classic Crimson-Ivory-Steel Blue (RdBu-refined)
RESID_CONTOUR = "#102a43"
FIXED_CONTOUR = "#222222"
BT_COL = "#0f766e"
THRESH_COL = "#d97706"
SUB_COL = "#475569"
CRIMSON = "#991b1b"


def _log_edges(centers: np.ndarray) -> np.ndarray:
    log_c = np.log10(centers)
    mid = 0.5 * (log_c[:-1] + log_c[1:])
    left = log_c[0] - 0.5 * (log_c[1] - log_c[0])
    right = log_c[-1] + 0.5 * (log_c[-1] - log_c[-2])
    return 10.0 ** np.r_[left, mid, right]


def _lin_edges(centers: np.ndarray, *, lo_min: float = 0.28, hi_max: float = 4.22) -> np.ndarray:
    mid = 0.5 * (centers[:-1] + centers[1:])
    left = max(lo_min, centers[0] - 0.5 * (centers[1] - centers[0]))
    right = min(hi_max, centers[-1] + 0.5 * (centers[-1] - centers[-2]))
    return np.r_[left, mid, right]


def main() -> None:
    apply_prd_style()
    payload = json.loads(DATA_JSON.read_text())
    kp_vals = np.array(payload["kp_vals"], dtype=float)
    ms_vals = np.array(payload["ms_vals"], dtype=float)
    kp_edges = _log_edges(kp_vals)
    ms_edges = _lin_edges(ms_vals)

    cmap = LinearSegmentedColormap.from_list(
        "prd_resid_A",
        [
            (0.00, "#67001f"),
            (0.24, "#b2182b"),
            (0.43, "#e69a83"),
            (0.50, "#f7f7f7"),
            (0.72, "#a4cbe3"),
            (1.00, "#2466a8"),
        ],
    )
    norm = TwoSlopeNorm(vmin=-30.0, vcenter=-2.0, vmax=3.0)

    tier_specs = [
        ("lf", "(a)", "UV LF (4D)"),
        ("lf_reion", "(b)", r"$+\,\tau_e + x_{\mathrm{HI}}$ (6D)"),
        ("lf_reion_hera272", "(c)", r"$+\,\mathrm{HERA}$-272 (8D)"),
    ]

    # Representative 10D benchmarks mapped onto the grid
    bench_pts = [
        (3.0, 2.0, BT_COL, "o", 4.6),
        (10.0, 1.8, BT_COL, "o", 4.6),
        (10.0, 2.5, BT_COL, "o", 4.6),
        (15.0, 2.5, BT_COL, "o", 4.6),
        (20.0, 3.0, THRESH_COL, "D", 4.4),
        (20.0, 2.5, SUB_COL, "s", 4.3),
        (5.0, 0.5, CRIMSON, "v", 4.7),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 89.0 * MM_TO_IN))
    gs = fig.add_gridspec(1, 3, left=0.068, right=0.892, bottom=0.145, top=0.735, wspace=0.12)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cbar_ax = fig.add_axes([0.905, 0.145, 0.015, 0.590])

    pcm = None
    for idx, (tkey, letter, title) in enumerate(tier_specs):
        ax = axes[idx]
        t = payload["tiers"][tkey]
        resid = np.array([r["delta_lnL_resid_vs_PL"] for r in t["grid"]], dtype=float).reshape(len(ms_vals), len(kp_vals))
        fixed = np.array([r["delta_lnL_fixed_vs_PL"] for r in t["grid"]], dtype=float).reshape(len(ms_vals), len(kp_vals))

        pcm = ax.pcolormesh(
            kp_edges,
            ms_edges,
            np.clip(resid, -30.0, 3.0),
            cmap=cmap,
            norm=norm,
            shading="flat",
            edgecolors="#ffffff",
            linewidth=0.35,
            zorder=1.0,
        )
        ax.contour(kp_vals, ms_vals, resid, levels=[-2.0], colors=[RESID_CONTOUR], linestyles=["solid"], linewidths=1.35, zorder=3.2)
        ax.contour(kp_vals, ms_vals, fixed, levels=[-100.0], colors=[FIXED_CONTOUR], linestyles=["dashed"], linewidths=1.10, zorder=3.4)
        ax.axhline(0.968, color=SLATE, ls=":", lw=0.90, zorder=2.8)
        ax.axvline(10.0, color=SLATE, ls=":", lw=0.85, zorder=2.8)

        for kp_p, ms_p, col, mk, msz in bench_pts:
            ax.plot([kp_p], [ms_p], marker=mk, ms=msz, color=col, mec="white", mew=0.65, ls="none", zorder=4.5)

        n_viab = int(t["n_viable_delta_gt_m2"])
        n_resc = int(t["n_rescued_gt_m2"])
        ax.text(
            0.955,
            0.045,
            "%d/100 viable\n(%d rescued)" % (n_viab, n_resc),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.6,
            color="#111111",
            zorder=5.0,
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": SPINE, "lw": 0.55, "alpha": 0.90},
        )

        ax.set_xscale("log")
        ax.set(xlim=(kp_edges[0], kp_edges[-1]), ylim=(ms_edges[0], ms_edges[-1]))
        ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 30]))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]))
        format_box_axes(ax, top_ticks=False, right_ticks=False, minor_x=False, minor_y=False, tick_size=8.0)
        ax.tick_params(labelleft=(idx == 0))
        panel_header(ax, letter, title, pad=3.5, title_size=10.0)

    axes[0].set_ylabel(r"Small-scale slope $m_s$", fontsize=10.0, labelpad=3.0)
    fig.supxlabel(r"Break wavenumber $k_p\ (h\,\mathrm{Mpc}^{-1})$", x=0.48, y=0.025, fontsize=10.0, fontweight="normal")

    cbar = fig.colorbar(pcm, cax=cbar_ax, extend="min", ticks=[-30, -16, -2, 0, 3])
    cbar.outline.set_edgecolor(SPINE)
    cbar.outline.set_linewidth(0.65)
    cbar.ax.tick_params(labelsize=8.0, length=2.0, width=0.55, color="#111111", pad=2.0)
    cbar.set_label(r"$\Delta\ln\mathcal{L}_{\mathrm{resid}}$", fontsize=10.0, labelpad=3.0)

    # Top unified legend (fontsize=10.0 so math sub/superscripts stay >= 7.00 pt)
    handles = [
        Line2D([], [], color=RESID_CONTOUR, lw=1.35, ls="-", label=r"$\Delta\ln\mathcal{L}_{\mathrm{resid}}=-2$"),
        Line2D([], [], color=FIXED_CONTOUR, lw=1.10, ls="--", label=r"Fixed $\Delta\ln\mathcal{L}=-100$"),
        Line2D([], [], color=SLATE, lw=0.90, ls=":", label=r"$m_s=0.968$ / $k_p=10$"),
        Line2D([], [], marker="o", ms=4.8, color="none", mfc=BT_COL, mec="white", label=r"Strong BT ($\mathrm{BF}>25$)"),
        Line2D([], [], marker="D", ms=4.5, color="none", mfc=THRESH_COL, mec="white", label=r"Threshold ($\mathrm{BF}=3.1$)"),
        Line2D([], [], marker="s", ms=4.4, color="none", mfc=SUB_COL, mec="white", label=r"Sub-horizon"),
        Line2D([], [], marker="v", ms=4.8, color="none", mfc=CRIMSON, mec="white", label=r"Red tilt ($\mathrm{BF}_{\mathrm{RT}}=10.2$)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.992),
        ncol=4,
        fontsize=10.0,
        columnspacing=0.9,
        handletextpad=0.35,
        handlelength=1.45,
        labelspacing=0.25,
        frameon=False,
    )

    res = export_prd_figure(
        fig,
        OUT_DIR,
        "fig3_3tier_attribution",
        alignment_kwargs={"exclude_axes": [cbar_ax]},
    )
    print("EXPORTED fig3_3tier_attribution:", res)


if __name__ == "__main__":
    main()
