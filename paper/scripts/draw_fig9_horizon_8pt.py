"""Generate Fig. 9 (168 mm): Full 10D HERA-272 detection horizon & 8-point P_lin(k) reconstruction."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np

from style_prd import (
    AMBER,
    DOUBLE_COL_MM,
    EXTRAP_TINT,
    GRID_FAINT,
    INK,
    MM_TO_IN,
    NAVY,
    SLATE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    panel_header,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
MANUSCRIPT_DIR = BASE / "output/merged_ab_prd_manuscript"
OUT_DIR = MANUSCRIPT_DIR / "figures"
SUMMARY_JSON = MANUSCRIPT_DIR / "qa/prd_horizon_8pt_10d_summary.json"
A2_CSV = BASE / "early-galaxies-reionization-bt/validation/review_blockers_20261121/a2_grid.csv"

BT_COL = "#1b7f6e"
CRIMSON = "#b44332"


def _load_uvlf_grid():
    rows = list(csv.DictReader(A2_CSV.open()))
    kp_vals = np.array(sorted({float(r["kp"]) for r in rows}), dtype=float)
    ms_vals = np.array(sorted({float(r["ms"]) for r in rows}), dtype=float)
    resid = np.empty((len(ms_vals), len(kp_vals)), dtype=float)
    kp_idx = {v: i for i, v in enumerate(kp_vals)}
    ms_idx = {v: j for j, v in enumerate(ms_vals)}
    for r in rows:
        resid[ms_idx[float(r["ms"])], kp_idx[float(r["kp"])]] = float(r["delta_lnL_resid_vs_PL_refit"])
    return kp_vals, ms_vals, resid


def main() -> None:
    apply_prd_style()
    summary = json.loads(SUMMARY_JSON.read_text())
    kp_grid, ms_grid, resid = _load_uvlf_grid()

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 94.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.072, right=0.985, top=0.735, bottom=0.130,
        wspace=0.255,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel (a): 10D Detection Horizon in (k_p, m_s) ---
    ax_a.axvspan(10.0, 36.0, color="#e9f4f2", alpha=0.65, zorder=0.2)
    ax_a.contourf(
        kp_grid, ms_grid, resid,
        levels=[-1e6, -2.0], colors=["#f3e4d5"], alpha=0.75, zorder=0.4,
    )
    ax_a.contour(
        kp_grid, ms_grid, resid,
        levels=[-2.0], colors=[AMBER], linewidths=1.0, linestyles="-", zorder=1.0,
    )
    ax_a.axvline(10.0, color=SLATE, ls=":", lw=0.95, zorder=1.2)
    ax_a.axhline(0.968, color=SLATE, ls="--", lw=1.0, zorder=1.3)

    # Category specs & exact non-overlapping label placements (dx, dy in pts, ha, va)
    specs_a = [
        ("bt3_10d",   BT_COL,  "o", 6.2, "(3, 2.0)\n>99.9%",    (7, 5),     "left",   "bottom"),
        ("bt10_10d",  BT_COL,  "o", 6.2, "(10, 2.5)\n99.8%",   (-6, 8),    "right",  "bottom"),
        ("bt_15_2p5", BT_COL,  "o", 6.2, "(15, 2.5)\n99.6%",   (-4, -11),  "center", "top"),
        ("bt_10_1p8", BT_COL,  "o", 6.2, "(10, 1.8)\n99.5%",   (-8, -10),  "right",  "top"),
        ("bt_20_3p0", AMBER,   "D", 5.8, "(20, 3.0)\n95.3%",   (-4, 9),    "center", "bottom"),
        ("bt_20_2p5", SLATE,   "s", 5.6, "(20, 2.5)\n83.4%",   (4, -10),   "left",   "top"),
        ("pl_10d",    NAVY,    "*", 9.0, "PL (60.2%)",         (7, 7),     "left",   "bottom"),
        ("rt_5_0p5",  CRIMSON, "v", 6.2, "(5, 0.5) RT\n61.1%", (0, 5),     "center", "bottom"),
    ]

    for key, col, mk, ms_sz, lbl, (dx, dy), ha, va in specs_a:
        d = summary[key]
        x = d["truth"]["kp_h_Mpc"]
        y = d["truth"]["ms"]
        ax_a.plot(
            [x], [y], marker=mk, markersize=ms_sz, color=col,
            markeredgecolor="white", markeredgewidth=0.75, zorder=4.0,
        )
        ax_a.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.4, color=INK, ha=ha, va=va, zorder=4.5,
        )

    ax_a.text(1.12, 3.45, "UV LF\nexcl.", fontsize=8.5, color=AMBER, ha="left", va="top", zorder=3.0)
    ax_a.text(1.10, 1.03, r"$m_s = 0.968$", fontsize=10.0, color=SLATE, ha="left", va="bottom", zorder=3.0)
    ax_a.text(19.0, 0.36, "UV-LF blind spot", fontsize=8.2, color=BT_COL, ha="center", va="bottom", zorder=3.0)

    ax_a.set_xscale("log")
    ax_a.set(
        xlim=(0.88, 35.0), ylim=(0.26, 3.68),
        xlabel=r"Break wavenumber $k_p\ (h\,\mathrm{Mpc}^{-1})$",
        ylabel=r"Small-scale slope $m_s$",
    )
    ax_a.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 30]))
    ax_a.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.yaxis.set_major_locator(FixedLocator([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]))
    ax_a.grid(True, which="major", color=GRID_FAINT, lw=0.45)
    format_box_axes(ax_a, top_ticks=True, right_ticks=True, minor_x=False, minor_y=False, tick_size=8.4)
    panel_header(ax_a, "(a)", r"10D HERA-272 detection horizon")

    # --- Panel (b): 8-point physical power reconstruction at k = 30 h/Mpc ---
    diag_x = np.linspace(-0.54, 1.18, 100)
    ax_b.plot(diag_x, diag_x, color=SLATE, ls="--", lw=1.0, zorder=1.2)
    ax_b.axhline(0.0, color=GRID_FAINT, ls="-", lw=0.8, zorder=0.8)
    ax_b.axvline(0.0, color=GRID_FAINT, ls="-", lw=0.8, zorder=0.8)

    # Explicit clean data-space callouts away from error bars
    specs_b = [
        ("rt_5_0p5",  CRIMSON, "v", "RT(5,0.5)",   (-0.35,  0.20), "center", "bottom", False),
        ("pl_10d",    NAVY,    "*", "PL",          (-0.02,  0.42), "center", "bottom", True),
        ("bt_20_2p5", SLATE,   "s", "(20,2.5)",    ( 0.26, -0.14), "center", "top",    True),
        ("bt_20_3p0", AMBER,   "D", "(20,3.0)",    (-0.02,  0.76), "right",  "bottom", True),
        ("bt_10_1p8", BT_COL,  "o", "(10,1.8)",    ( 0.46,  1.10), "center", "bottom", True),
        ("bt_15_2p5", BT_COL,  "o", "(15,2.5)",    ( 0.52, -0.04), "center", "top",    True),
        ("bt10_10d",  BT_COL,  "o", "(10,2.5)",    ( 0.88,  0.46), "left",   "top",    True),
        ("bt3_10d",   BT_COL,  "o", "(3,2.0)",     ( 0.87,  1.15), "right",  "bottom", True),
    ]

    for key, col, mk, short_lbl, (lx, ly), ha, va, use_arrow in specs_b:
        d = summary[key]
        pk_lu = d["log_uniform_kp_native"]["pk_at_k"]["k_30"]
        pk_un = d["uniform_kp_reweighted"]["pk_at_k"]["k_30"]
        xt = pk_lu["truth_log10_ratio"]

        y_lu = pk_lu["q50"]
        yerr_lu = [[y_lu - pk_lu["q16"]], [pk_lu["q84"] - y_lu]]
        y_un = pk_un["q50"]
        yerr_un = [[y_un - pk_un["q16"]], [pk_un["q84"] - y_un]]

        ms_sz = 8.4 if mk == "*" else 5.5
        ax_b.errorbar(
            [xt - 0.011], [y_lu], yerr=yerr_lu,
            fmt=mk, markersize=ms_sz, color=col, ecolor=col,
            elinewidth=1.15, capsize=2.2, markeredgecolor="white", markeredgewidth=0.65, zorder=3.5,
        )
        ax_b.errorbar(
            [xt + 0.014], [y_un], yerr=yerr_un,
            fmt=mk, markersize=ms_sz * 0.9, color=col, ecolor=col, alpha=0.82,
            elinewidth=0.95, capsize=2.0, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.0, zorder=3.2,
        )
        if use_arrow:
            ax_b.plot([xt - 0.011, lx], [y_lu, ly], color=SLATE, lw=0.65, zorder=2.5)
        ax_b.text(
            lx, ly, short_lbl,
            fontsize=8.2, color=INK, ha=ha, va=va, zorder=4.5,
        )

    ax_b.set(
        xlim=(-0.56, 1.18), ylim=(-0.38, 1.48),
        xlabel=r"Truth $\log_{10}[P_{\mathrm{lin}}(30)/P_{\mathrm{PL}}(30)]$",
        ylabel=r"Recovered $\log_{10}[P_{\mathrm{lin}}(30)/P_{\mathrm{PL}}(30)]$",
    )
    ax_b.xaxis.set_major_locator(FixedLocator([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    ax_b.yaxis.set_major_locator(FixedLocator([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]))
    ax_b.grid(True, color=GRID_FAINT, lw=0.45)
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, minor_x=False, minor_y=False, tick_size=8.4)
    panel_header(ax_b, "(b)", r"$k=30\,h\,\mathrm{Mpc}^{-1}$ power recovery")

    # Top unified legend across both panels (fontsize=10.0 so sub/superscripts stay >= 7.00 pt)
    handles = [
        Line2D([], [], marker="o", ms=5.8, color="none", mfc=BT_COL, mec="white", label=r"Strong BT ($\mathrm{BF}>25$)"),
        Line2D([], [], marker="D", ms=5.5, color="none", mfc=AMBER, mec="white", label=r"Threshold ($\mathrm{BF}=3.1$)"),
        Line2D([], [], marker="s", ms=5.4, color="none", mfc=SLATE, mec="white", label=r"Sub-horizon ($\mathrm{BF}=0.78$)"),
        Line2D([], [], marker="v", ms=5.8, color="none", mfc=CRIMSON, mec="white", label=r"Red tilt ($\mathrm{BF}_{\mathrm{RT}}=10.2$)"),
        Line2D([], [], marker="*", ms=8.4, color="none", mfc=NAVY, mec="white", label="PL null"),
        Line2D([], [], marker="o", ms=5.4, color="none", mfc="white", mec=INK, mew=1.0, label=r"Open: unif.-$k_p$"),
        Patch(facecolor="#f3e4d5", edgecolor=AMBER, lw=0.8, label=r"UV LF excl."),
        Line2D([], [], color=SLATE, ls="--", lw=1.0, label="PL / 1:1 line"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.992),
        ncol=3,
        fontsize=10.0,
        columnspacing=1.1,
        handletextpad=0.38,
        handlelength=1.5,
        borderaxespad=0.0,
    )

    res = export_prd_figure(fig, OUT_DIR, "fig9_10d_horizon_8pt")
    print("EXPORTED fig9_10d_horizon_8pt:", res)


if __name__ == "__main__":
    main()
