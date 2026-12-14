"""Redraw Fig. 2 (UV LFs at z=6-10)
using the exact unified PRD manuscript palette & typography:
  - PL: Navy (#173a5e)
  - BT (10, 2.5): Deep Teal (#1b7f6e)
  - BT (3, 2.0): Burnt Amber (#b95817)
  - BT (1, 2.5): Crimson (#b44332)
  - Panel headers: (a), (b), ...
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from style_prd import (
    AMBER,
    GRID_FAINT,
    INK,
    MM_TO_IN,
    NAVY,
    SINGLE_COL_MM,
    SLATE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    interp_monotone,
    panel_header,
    plot_lf_obs_with_ul,
)

from products import ROOT, OUTPUT
OUT_DIR = OUTPUT / "figures"
LF_DIR = ROOT / "atlas/web_data/lf_main_comparison"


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


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "fig2_lf": draw_fig2_lf(),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
