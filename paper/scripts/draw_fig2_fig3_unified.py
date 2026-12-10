"""Redraw Fig. 2 (UV LFs at z=6-10) and Fig. 3 (10x10 attribution grid & benchmarks)
using the exact unified PRD manuscript palette & typography:
  - PL: Navy (#173a5e)
  - BT (10, 2.5): Deep Teal (#1b7f6e)
  - BT (3, 2.0): Burnt Amber (#b95817)
  - BT (1, 2.5): Crimson (#b44332)
  - Panel headers: (a), (b), ...
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np

from style_prd import (
    AMBER,
    BAND_68,
    BAND_95,
    DOUBLE_COL_MM,
    GRID_FAINT,
    INK,
    MM_TO_IN,
    NAVY,
    SINGLE_COL_MM,
    SLATE,
    SPINE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    interp_monotone,
    panel_header,
    plot_lf_obs_with_ul,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
LF_DIR = BASE / "21cm-cosmic-dawn-atlas/web_data/lf_main_comparison"
BLOCKER_DIR = BASE / "early-galaxies-reionization-bt/validation/review_blockers_20261121"
OUT_DIR = BASE / "output/merged_ab_prd_manuscript/figures"

BT10_COL = "#1b7f6e"
CRIMSON = "#b44332"

# Unified global model styles: (label, file_tag, family, color, ls, lw, zorder)
LF_SPECS = [
    ("PL", "kp3_ms2", "pl", NAVY, "-", 1.35, 3.4),
    ("BT (10, 2.5)", "kp10_ms2.5", "bpl", BT10_COL, "--", 1.30, 3.6),
    ("BT (3, 2.0)", "kp3_ms2", "bpl", AMBER, "-.", 1.25, 3.2),
    ("BT (1, 2.5)", "kp1_ms2.5", "bpl", CRIMSON, ":", 1.35, 3.0),
]


def draw_fig2_lf() -> dict[str, str]:
    records = [json.loads((LF_DIR / f"lf_corner_{tag}.json").read_text()) for _, tag, *_ in LF_SPECS]
    curves = [rec[fam] for rec, (_, _, fam, *_) in zip(records, LF_SPECS)]
    obs = records[0]["observations"]

    fig = plt.figure(figsize=(SINGLE_COL_MM * MM_TO_IN, 120.0 * MM_TO_IN))
    gs = fig.add_gridspec(3, 2, left=0.235, right=0.975, bottom=0.110, top=0.945, wspace=0.14, hspace=0.30)

    floor = 3.0e-5
    axes_grid = np.empty((3, 2), dtype=object)
    for i, z in enumerate(range(6, 11)):
        r_idx, c_idx = divmod(i, 2)
        shared = axes_grid[0, 0] if i > 0 else None
        ax = fig.add_subplot(gs[r_idx, c_idx], sharex=shared, sharey=shared)
        axes_grid[r_idx, c_idx] = ax

        for idx, (_, _, _, col, ls, lw, zo) in enumerate(LF_SPECS):
            m, lp = (np.asarray(arr, dtype=float) for arr in curves[idx][f"{z}.0"])
            grid = np.linspace(max(m.min(), -20.5), min(m.max(), -12.35), 450)
            phi = 10.0 ** interp_monotone(grid, m, lp)
            visible = (phi >= floor) & (phi <= 1.5)
            ax.plot(grid, np.where(visible, phi, np.nan), color=col, ls=ls, lw=lw, zorder=zo)

        rows = obs[str(z)]
        muv = np.array([r["muv"] for r in rows], dtype=float)
        phi_obs = np.array([r["phi"] for r in rows], dtype=float)
        s_lo = np.array([r["sigma_minus"] for r in rows], dtype=float)
        s_hi = np.array([r["sigma_plus"] for r in rows], dtype=float)
        plot_lf_obs_with_ul(ax, muv, phi_obs, s_lo, s_hi, log_y=True, ms=2.8, ul_dex=0.44)

        ax.set_yscale("log")
        ax.set(xlim=(-20.5, -12.35), ylim=(floor, 1.45), xticks=[-20, -17, -14], yticks=[1e-4, 1e-3, 1e-2, 1e-1])
        ax.xaxis.grid(True, color=GRID_FAINT, lw=0.45)
        ax.yaxis.grid(True, color=GRID_FAINT, lw=0.45)
        panel_header(ax, f"({'abcde'[i]})", rf"$z={z}$")
        format_box_axes(ax, top_ticks=True, right_ticks=True, minor_x=False, minor_y=False, tick_size=8.0)
        ax.tick_params(axis="y", which="major", labelsize=10.0)
        ax.tick_params(labelleft=(c_idx == 0), labelbottom=(i in (3, 4)))

    leg_ax = fig.add_subplot(gs[2, 1])
    axes_grid[2, 1] = leg_ax
    leg_ax.set_axis_off()
    handles = [
        Line2D([], [], color=col, ls=ls, lw=lw, label=lbl)
        for lbl, _, _, col, ls, lw, _ in LF_SPECS
    ]
    handles.append(Line2D([], [], ls="", marker="o", mfc="white", mec=INK, mew=0.75, ms=3.1, label="UV LF data"))
    leg_ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 1.00),
        fontsize=8.2,
        handlelength=1.8,
        labelspacing=0.26,
        borderaxespad=0.0,
    )
    leg_ax.text(
        0.02, 0.01, r"$\downarrow$: $\phi - 1\sigma \leq 0$",
        transform=leg_ax.transAxes, fontsize=8.2, color=SLATE, ha="left", va="bottom",
    )

    fig.supxlabel(r"$M_{\mathrm{UV}}$", y=0.024, fontsize=10.0, fontweight="normal")
    fig.supylabel(r"$\phi\ (\mathrm{cMpc}^{-3}\,\mathrm{mag}^{-1})$", x=0.032, fontsize=10.0, fontweight="normal")

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig2_lf",
        alignment_kwargs={"exclude_axes": [leg_ax]},
    )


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


def draw_fig3_attribution() -> dict[str, str]:
    rows = list(csv.DictReader((BLOCKER_DIR / "a2_grid.csv").open()))
    a2_json = json.loads((BLOCKER_DIR / "a2_results.json").read_text())

    kp_vals = np.array(sorted({float(r["kp"]) for r in rows}), dtype=float)
    ms_vals = np.array(sorted({float(r["ms"]) for r in rows}), dtype=float)
    resid = np.empty((len(ms_vals), len(kp_vals)), dtype=float)
    fixed = np.empty((len(ms_vals), len(kp_vals)), dtype=float)
    kp_idx = {v: i for i, v in enumerate(kp_vals)}
    ms_idx = {v: j for j, v in enumerate(ms_vals)}
    for r in rows:
        resid[ms_idx[float(r["ms"])], kp_idx[float(r["kp"])]] = float(r["delta_lnL_resid_vs_PL_refit"])
        fixed[ms_idx[float(r["ms"])], kp_idx[float(r["kp"])]] = float(r["lnL_LF_fixed"])

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 92.0 * MM_TO_IN))
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.978, bottom=0.145, top=0.720, wspace=0.58)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    cbar_ax = fig.add_axes([0.432, 0.145, 0.015, 0.575])

    cmap = LinearSegmentedColormap.from_list(
        "prd_resid",
        [
            (0.00, "#753508"),
            (0.25, "#b55d15"),
            (0.43, "#e3b587"),
            (0.50, "#f5f7f9"),
            (0.70, BAND_95),
            (1.00, BAND_68),
        ],
    )
    norm = TwoSlopeNorm(vmin=-30.0, vcenter=-2.0, vmax=3.0)
    kp_edges = _log_edges(kp_vals)
    ms_edges = _lin_edges(ms_vals)
    pcm = ax_a.pcolormesh(
        kp_edges, ms_edges, np.clip(resid, -30.0, 3.0),
        cmap=cmap, norm=norm, shading="flat", edgecolors="#ffffff", linewidth=0.35, zorder=1,
    )
    ax_a.contour(kp_vals, ms_vals, resid, levels=[-2.0], colors=[NAVY], linestyles=["solid"], linewidths=1.30, zorder=3.2)
    ax_a.contour(kp_vals, ms_vals, fixed, levels=[-100.0], colors=[INK], linestyles=["dashed"], linewidths=1.05, zorder=3.4)
    ax_a.axhline(0.968, color=SLATE, ls=":", lw=0.90, zorder=2.8)
    ax_a.text(
        28.0, 1.03, r"$m_s = n_s$",
        ha="right", va="bottom", fontsize=10.0, color=INK, zorder=4.2,
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.78},
    )

    # Unified model colors on benchmark markers
    bench_pts = [
        (1.0, 2.5, CRIMSON, "s", "BT (1, 2.5)"),
        (3.0, 2.0, AMBER, "^", "BT (3, 2.0)"),
        (10.0, 2.5, BT10_COL, "D", "BT (10, 2.5)"),
    ]
    for kp_p, ms_p, color, marker, _ in bench_pts:
        ax_a.plot(kp_p, ms_p, marker=marker, ms=5.2, color=color, mec="white", mew=0.80, ls="none", zorder=5)

    ax_a.set_xscale("log")
    ax_a.set(xlim=(kp_edges[0], kp_edges[-1]), ylim=(ms_edges[0], ms_edges[-1]), yticks=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax_a.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 30]))
    ax_a.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax_a.set_xlabel(r"Break wavenumber $k_p\ (h\,\mathrm{Mpc}^{-1})$", labelpad=3)
    ax_a.set_ylabel(r"Small-scale slope $m_s$", labelpad=3)
    panel_header(ax_a, "(a)", "4D galaxy-refitted LF grid")
    format_box_axes(ax_a, top_ticks=False, right_ticks=False, minor_x=False, minor_y=False, tick_size=8.2)

    cbar = fig.colorbar(pcm, cax=cbar_ax, extend="min", ticks=[-30, -16, -2, 0, 3])
    cbar.outline.set_edgecolor(SPINE)
    cbar.outline.set_linewidth(0.65)
    cbar.ax.tick_params(labelsize=8.0, length=2.0, width=0.55, color=INK, pad=2.0)
    cbar.set_label(r"$\Delta\ln\mathcal{L}_{\mathrm{resid}}$", fontsize=10.0, labelpad=3.0)

    # Panel (b): Fixed PL galaxy vs 4D refit benchmarks
    bench_keys = ["(1,2.5)", "(1,1.5)", "(3,2)", "(5,1.5)", "(10,2.5)", "(20,2.5)", "(30,2.5)"]
    bench_labels = ["(1, 2.5)", "(1, 1.5)", "(3, 2.0)", "(5, 1.5)", "(10, 2.5)", "(20, 2.5)", "(30, 2.5)"]
    p2 = a2_json["part2_benchmarks"]
    pl_neg = -float(p2["PL"]["refitted_galaxy"]["lnL_LF"])

    y_pos = np.arange(len(bench_keys), dtype=float)
    ax_b.axvspan(max(pl_neg - 2.0, 8.5), pl_neg + 2.0, color=BAND_95, alpha=0.65, lw=0, zorder=0.5)
    ax_b.axvline(pl_neg, color=SLATE, ls=":", lw=0.95, zorder=1.2)
    for y, bk in zip(y_pos, bench_keys):
        v_fix = -float(p2[bk]["fixed_pl_galaxy"]["lnL_LF"])
        v_ref = -float(p2[bk]["refitted_galaxy"]["lnL_LF"])
        ax_b.plot([min(v_fix, v_ref), max(v_fix, v_ref)], [y, y], color=SLATE, lw=1.25, zorder=2.2)
        ax_b.plot(v_fix, y, marker="o", ms=4.5, mfc="white", mec=AMBER, mew=1.15, ls="none", zorder=3.5)
        ax_b.plot(v_ref, y, marker="D", ms=4.3, mfc=NAVY, mec="white", mew=0.50, ls="none", zorder=4.2)

    ax_b.set_xscale("log")
    ax_b.set(
        xlim=(8.0, 3.0e6),
        ylim=(-0.6, len(bench_keys) - 0.4),
        yticks=y_pos,
        yticklabels=bench_labels,
    )
    ax_b.invert_yaxis()
    ax_b.xaxis.set_major_locator(FixedLocator([1e1, 1e2, 1e3, 1e4, 1e5, 1e6]))
    ax_b.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_b.set_xlabel(r"$-\ln\mathcal{L}_{\mathrm{LF}}$ (log scale)", labelpad=3)
    ax_b.set_ylabel(r"$(k_p, m_s)$", labelpad=3)
    panel_header(ax_b, "(b)", "Fixed PL galaxy vs. 4D refit")
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.2)
    ax_b.tick_params(axis="x", which="major", labelsize=10.0)

    # Top legends
    ax_a.legend(
        handles=[
            Line2D([], [], color=NAVY, lw=1.30, ls="-", label=r"$\Delta\ln\mathcal{L}_{\mathrm{resid}}=-2$"),
            Line2D([], [], color=INK, lw=1.05, ls="--", label=r"$\ln\mathcal{L}_{\mathrm{fixed}}=-100$"),
            Line2D([], [], ls="none", marker="s", ms=4.5, color=CRIMSON, label="(1, 2.5)"),
            Line2D([], [], ls="none", marker="^", ms=4.8, color=AMBER, label="(3, 2.0)"),
            Line2D([], [], ls="none", marker="D", ms=4.5, color=BT10_COL, label="(10, 2.5)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.54, 1.15),
        ncol=2,
        fontsize=10.0,
        columnspacing=0.80,
        handletextpad=0.30,
        labelspacing=0.22,
    )
    ax_b.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=AMBER, mew=1.15, label="Fixed PL galaxy"),
            Line2D([], [], ls="none", marker="D", ms=4.3, mfc=NAVY, mec="white", mew=0.5, label="4D galaxy refit"),
            Line2D([], [], color=SLATE, ls=":", lw=1.0, label="PL reference"),
            Patch(facecolor=BAND_95, edgecolor=NAVY, lw=0.6, label=r"$\Delta\ln\mathcal{L}_{\mathrm{resid}} \geq -2$"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.48, 1.15),
        ncol=2,
        fontsize=10.0,
        columnspacing=0.85,
        handletextpad=0.30,
        labelspacing=0.22,
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig3_attribution",
        alignment_kwargs={"axes": [ax_a, ax_b]},
    )


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "fig2_lf": draw_fig2_lf(),
        "fig3_attribution": draw_fig3_attribution(),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
