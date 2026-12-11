"""Generate Fig. 3 (86 mm single column): Clean overlaid marginalized 3-tier
Delta ln L_resid = -2 contours on the 34-point HST+JWST z=6-10 UV-LF + 10D emulator prior box
(no background cell grid, no benchmark scatter dots; Palette A tones):
  - UV LF (4D): 76/100 viable
  - + tau_e + x_HI(5.9) (6D): 76/100 viable (coincident)
  - + HERA-272 (8D): 59/100 viable
"""
from __future__ import annotations

import json
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, StrMethodFormatter
import numpy as np

from style_prd import (
    INK,
    MM_TO_IN,
    SINGLE_COL_MM,
    SLATE,
    SPINE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
MANUSCRIPT_DIR = BASE / "output/merged_ab_prd_manuscript"
OUT_DIR = MANUSCRIPT_DIR / "figures"
DATA_JSON = MANUSCRIPT_DIR / "qa/prd_3tier_attribution_10x10_jwst34.json"

# Palette A contour tones
CRIMSON = "#b2182b"
CRIMSON_DARK = "#7f111f"
COINC_INK = "#111827"
STEEL = "#1d5fa7"
STEEL_DARK = "#144378"


def main() -> None:
    apply_prd_style()
    payload = json.loads(DATA_JSON.read_text())
    kp_vals = np.array(payload["kp_vals"], dtype=float)
    ms_vals = np.array(payload["ms_vals"], dtype=float)

    r_lf = np.array([r["delta_lnL_resid_vs_PL"] for r in payload["tiers"]["lf"]["grid"]], dtype=float).reshape(len(ms_vals), len(kp_vals))
    r_reion = np.array([r["delta_lnL_resid_vs_PL"] for r in payload["tiers"]["lf_reion"]["grid"]], dtype=float).reshape(len(ms_vals), len(kp_vals))
    r_hera = np.array([r["delta_lnL_resid_vs_PL"] for r in payload["tiers"]["lf_reion_hera272"]["grid"]], dtype=float).reshape(len(ms_vals), len(kp_vals))

    n_lf = int(payload["tiers"]["lf"]["n_viable_delta_gt_m2"])
    n_re = int(payload["tiers"]["lf_reion"]["n_viable_delta_gt_m2"])
    n_he = int(payload["tiers"]["lf_reion_hera272"]["n_viable_delta_gt_m2"])

    fig = plt.figure(figsize=(SINGLE_COL_MM * MM_TO_IN, 83.0 * MM_TO_IN))
    ax = fig.add_axes([0.165, 0.155, 0.800, 0.625])

    # Subtle continuous wash showing excluded domains without pixel grid or clutter
    ax.contourf(kp_vals, ms_vals, r_hera, levels=[-1e6, -2.0], colors=["#2466a8"], alpha=0.14, zorder=1.0)
    ax.contourf(kp_vals, ms_vals, r_lf, levels=[-1e6, -2.0], colors=["#b2182b"], alpha=0.15, zorder=1.1)

    # Subtle reference guides
    ax.axhline(0.968, color=SLATE, ls=":", lw=0.85, zorder=2.0)
    ax.axvline(10.0, color=SLATE, ls=":", lw=0.85, zorder=2.0)

    # Three marginalized Delta ln L_resid = -2 boundaries
    ax.contour(kp_vals, ms_vals, r_lf, levels=[-2.0], colors=[CRIMSON], linestyles=["solid"], linewidths=2.5, zorder=3.2)
    ax.contour(kp_vals, ms_vals, r_reion, levels=[-2.0], colors=[COINC_INK], linestyles=[(0, (3.2, 2.5))], linewidths=1.35, zorder=3.5)
    ax.contour(kp_vals, ms_vals, r_hera, levels=[-2.0], colors=[STEEL], linestyles=["solid"], linewidths=2.3, zorder=3.8)

    # Clean in-panel labels (plaintext >= 8pt or >= 10pt with math sub/superscripts)
    ax.text(1.42, 3.52, "UV LF\nexcluded", color=CRIMSON_DARK, fontsize=8.2, fontweight="bold", ha="left", va="center", zorder=4.5)
    ax.text(6.65, 3.62, "+HERA-272\nexcluded", color=STEEL_DARK, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=4.5,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.78})
    ax.text(18.0, 1.50, "Viable\n%d/100" % n_he, color=INK, fontsize=8.2, ha="center", va="center", zorder=4.5,
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": SPINE, "lw": 0.55, "alpha": 0.92})
    ax.text(28.0, 1.03, r"$m_s = 0.968$", color=SLATE, fontsize=10.0, ha="right", va="bottom", zorder=4.2)

    ax.set_xscale("log")
    ax.set(xlim=(1.0, 30.0), ylim=(0.5, 4.0))
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 30]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]))
    format_box_axes(ax, top_ticks=False, right_ticks=False, minor_x=False, minor_y=False, tick_size=8.0)

    ax.set_xlabel(r"Break wavenumber $k_p\ (h\,\mathrm{Mpc}^{-1})$", fontsize=10.0, labelpad=4.0)
    ax.set_ylabel(r"Small-scale slope $m_s$", fontsize=10.0, labelpad=4.0)

    # Clean top legend (fontsize=10.0 so all math sub/superscripts remain >= 7.00 pt)
    handles = [
        Line2D([], [], color=CRIMSON, lw=2.5, ls="-", label=r"UV LF (4D): %d/100 viable" % n_lf),
        Line2D([], [], color=COINC_INK, lw=1.35, ls=(0, (3.2, 2.5)), label=r"$+\,\tau_e+x_{\mathrm{HI}}$ (6D): %d/100 viable" % n_re),
        Line2D([], [], color=STEEL, lw=2.3, ls="-", label=r"$+\,\mathrm{HERA}$-272 (8D): %d/100 viable" % n_he),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.560, 0.992),
        ncol=1,
        fontsize=10.0,
        handletextpad=0.5,
        handlelength=1.8,
        labelspacing=0.22,
        frameon=False,
    )

    res = export_prd_figure(fig, OUT_DIR, "fig3_3tier_attribution")
    print("EXPORTED fig3_3tier_attribution:", res)


if __name__ == "__main__":
    main()
