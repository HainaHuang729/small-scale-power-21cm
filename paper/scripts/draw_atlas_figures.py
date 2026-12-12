"""Generate Source figure 5 (5-field 256x256 2D spatial slices from the 21cmFAST-beta parameter atlas)
and Fig. 8 (55-run atlas global evolution & orthogonal cosmic-dawn trough plane).
"""
from __future__ import annotations

import json

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from style_prd import (
    DOUBLE_COL_MM,
    INK,
    INNER_SPINE,
    MM_TO_IN,
    SLATE,
    SPINE,
    apply_prd_style,
    export_prd_figure,
)

from products import INPUTS, OUTPUT
OUT_DIR = OUTPUT / "figures"
ATLAS_DIR = INPUTS / "atlas"

BT10_COL = "#1b7f6e"
CRIMSON = "#b44332"
GOLD = "#c79424"


def draw_fig5_atlas_5field_slices() -> dict[str, str]:
    """Source figure 5 (168 mm): Matched-seed 5-field 256x256 (250 cMpc) slices from the 21cmFAST-beta atlas.
    Top 3 rows (z = 14.35): Matched PL, blind-spot BT (10, 2.5), strong BT (10, 4.0).
    Bottom 2 rows (z = 8.17): Matched PL, blind-spot BT (10, 2.5).
    """
    r_bt10 = json.loads((ATLAS_DIR / "runs/run_736b0bfde6c2.json").read_text())
    zs = np.asarray(r_bt10["slices"]["redshift"], dtype=float)
    iz14 = int(np.argmin(np.abs(zs - 14.0)))
    iz8 = int(np.argmin(np.abs(zs - 8.0)))

    field_specs = [
        ("density", "density_i16_le", "density_quantization", r"$\delta = \rho/\bar{\rho}-1$", "cividis", (-0.6, 1.8), None),
        ("tk", "kinetic_temperature_log10_i16_le", "temperature_log10_quantization", r"$\log_{10}(T_k/\mathrm{K})$", "magma", (0.5, 2.6), None),
        ("ts", "spin_temperature_log10_i16_le", "temperature_log10_quantization", r"$\log_{10}(T_s/\mathrm{K})$", "viridis", (0.8, 2.5), None),
        ("xhii", "ionized_fraction_i16_le", "ionized_fraction_quantization", r"$x_{\mathrm{HII}}$", "Blues", (0.0, 1.0), None),
        ("dtb", "brightness_i16_le", "brightness_quantization_mk", r"$\delta T_b\ (\mathrm{mK})$", "RdBu_r", (-110.0, 35.0), 0.0),
    ]

    with np.load(ATLAS_DIR / "slices.npz") as archive:
        data_cache = dict(archive)

    row_specs = [
        ("pl", iz14, "Matched PL\n($z=14.35$)"),
        ("bt10", iz14, "BT (10, 2.5)\n($z=14.35$)"),
        ("bt10_4", iz14, "BT (10, 4.0)\n($z=14.35$)"),
        ("pl", iz8, "Matched PL\n($z=8.17$)"),
        ("bt10", iz8, "BT (10, 2.5)\n($z=8.17$)"),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 182.0 * MM_TO_IN))
    # Outer layout: top colorbar row, 3 rows for z=14.35, small gap, 2 rows for z=8.17
    gs = gridspec.GridSpec(
        7, 5,
        figure=fig,
        height_ratios=[0.11, 1.0, 1.0, 1.0, 0.22, 1.0, 1.0],
        left=0.138, right=0.985, top=0.922, bottom=0.052,
        wspace=0.145, hspace=0.095,
    )

    grid_rows = [1, 2, 3, 5, 6]
    mappables = []
    axes_row0 = []

    for col_idx, (fname, _, _, label, cmap, (vmin, vmax), vcenter) in enumerate(field_specs):
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax) if vcenter is not None else None
        im_ref = None
        for r_i, (mkey, iz, rlabel) in enumerate(row_specs):
            ax = fig.add_subplot(gs[grid_rows[r_i], col_idx])
            if r_i == 0:
                axes_row0.append(ax)
            sl = data_cache[f"{mkey}_{fname}_{iz}"]
            im = ax.imshow(
                sl,
                origin="lower",
                extent=[0, 250, 0, 250],
                cmap=cmap,
                norm=norm,
                vmin=None if norm is not None else vmin,
                vmax=None if norm is not None else vmax,
                interpolation="nearest",
                rasterized=True,
            )
            if im_ref is None:
                im_ref = im
            ax.set_xticks([0, 125, 250])
            ax.set_yticks([0, 125, 250])
            if col_idx == 0:
                ax.set_ylabel(rlabel, fontsize=8.4, labelpad=3)
                ax.set_yticklabels(["0", "125", "250"] if r_i in (2, 4) else ["", "125", "250"], fontsize=7.4)
            else:
                ax.set_yticklabels([])
            if r_i == len(row_specs) - 1:
                ax.set_xticklabels(["0", "125", "250"] if col_idx == 0 else ["", "125", "250"], fontsize=7.4)
                if col_idx == 2:
                    ax.set_xlabel("Comoving transverse coordinate (cMpc)", fontsize=8.6, labelpad=3.0)
            else:
                ax.set_xticklabels([])
            ax.tick_params(direction="out", length=2.2, width=0.6, pad=1.5)
            for sp in ax.spines.values():
                sp.set_linewidth(0.65)
                sp.set_color(SPINE)

            # Compact mean/median annotation badge in bottom-left of key evolving panels
            if fname in ("tk", "ts", "xhii", "dtb"):
                if fname in ("tk", "ts"):
                    val_str = f"{10**np.median(sl):.0f} K"
                elif fname == "xhii":
                    val_str = f"{np.mean(sl):.2f}"
                else:
                    val_str = f"{np.mean(sl):+.0f} mK"
                ax.text(
                    0.04, 0.06, val_str,
                    transform=ax.transAxes,
                    fontsize=7.4,
                    color=INK,
                    ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
                )

        # Shared top colorbar for this column
        cax = fig.add_subplot(gs[0, col_idx])
        cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.xaxis.set_label_position("top")
        cb.set_label(label, fontsize=10.0, labelpad=6.0)
        cb.ax.tick_params(labelsize=7.5, length=2.0, width=0.6, pad=1.8)
        if fname == "dtb":
            cb.set_ticks([-90, -30, 30])
        elif fname == "xhii":
            cb.set_ticks([0.0, 0.5, 1.0])
        elif fname == "density":
            cb.set_ticks([-0.5, 0.5, 1.5])
        elif fname == "tk":
            cb.set_ticks([0.6, 1.5, 2.4])
        elif fname == "ts":
            cb.set_ticks([1.0, 1.7, 2.4])
        mappables.append(cb)

    # Subtle separator banner between z=14.35 (Cosmic Dawn) and z=8.17 (Mid-EoR)
    ax_sep = fig.add_subplot(gs[4, :])
    ax_sep.axis("off")
    ax_sep.axhline(0.55, color=INNER_SPINE, lw=0.8, ls="--")
    ax_sep.text(
        0.5, 0.14,
        r"Mid-reionization epoch ($z = 8.17$, matched seed; BT (10, 4.0) already $x_{\mathrm{HII}}=1.00$)",
        transform=ax_sep.transAxes,
        ha="center", va="center", fontsize=10.0, color=SLATE, style="italic",
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig5_atlas_5field_slices",
        alignment_kwargs={"axes": axes_row0},
    )


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "fig5_atlas_5field_slices": draw_fig5_atlas_5field_slices(),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
