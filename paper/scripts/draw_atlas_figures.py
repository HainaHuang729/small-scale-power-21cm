"""Generate Fig. 7 (5-field 256x256 2D spatial slices from the 21cmFAST-beta parameter atlas)
and Fig. 8 (55-run atlas global evolution & orthogonal cosmic-dawn trough plane).
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from style_prd import (
    AMBER,
    DOUBLE_COL_MM,
    GRID_FAINT,
    INK,
    INNER_SPINE,
    MM_TO_IN,
    NAVY,
    SLATE,
    SPINE,
    TEAL_SLATE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    panel_header,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
ATLAS_DIR = BASE / "21cm-reionization-3d/atlas-data"
OUT_DIR = BASE / "output/merged_ab_prd_manuscript/figures"

BT10_COL = "#1b7f6e"
CRIMSON = "#b44332"
GOLD = "#c79424"


def decode_field(bin_path: Path, meta: dict, fkey: str, skey: str) -> np.ndarray:
    buf = bin_path.read_bytes()
    d = meta["slices"]["binary_fields"][fkey]
    raw = zlib.decompress(buf[d["offset"] : d["offset"] + d["compressed_bytes"]])
    arr = np.frombuffer(raw, dtype="<i2").reshape(32, 256, 256).astype(np.float64)
    return arr * float(meta["slices"][skey])


def draw_fig7_atlas_5field_slices() -> dict[str, str]:
    """Fig. 7 (168 mm): Matched-seed 5-field 256x256 (250 cMpc) slices from the 21cmFAST-beta atlas.
    Top 3 rows (z = 14.35): Matched PL, blind-spot BT (10, 2.5), strong BT (10, 4.0).
    Bottom 2 rows (z = 8.17): Matched PL, blind-spot BT (10, 2.5).
    """
    r_bt10 = json.loads((ATLAS_DIR / "runs/run_736b0bfde6c2.json").read_text())
    r_bt10_4 = json.loads((ATLAS_DIR / "runs/run_95b6837f6d31.json").read_text())
    pl_id = r_bt10["pl_reference"]["pl_id"]
    r_pl = json.loads((ATLAS_DIR / "pl" / f"{pl_id}.json").read_text())

    zs = np.asarray(r_bt10["slices"]["redshift"], dtype=float)
    iz14 = int(np.argmin(np.abs(zs - 14.0)))
    iz8 = int(np.argmin(np.abs(zs - 8.0)))

    bins = {
        "pl": (r_pl, ATLAS_DIR / "pl" / f"{pl_id}.slices.bin"),
        "bt10": (r_bt10, ATLAS_DIR / "runs/run_736b0bfde6c2.slices.bin"),
        "bt10_4": (r_bt10_4, ATLAS_DIR / "runs/run_95b6837f6d31.slices.bin"),
    }

    field_specs = [
        ("density", "density_i16_le", "density_quantization", r"$\delta = \rho/\bar{\rho}-1$", "cividis", (-0.6, 1.8), None),
        ("tk", "kinetic_temperature_log10_i16_le", "temperature_log10_quantization", r"$\log_{10}(T_k/\mathrm{K})$", "magma", (0.5, 2.6), None),
        ("ts", "spin_temperature_log10_i16_le", "temperature_log10_quantization", r"$\log_{10}(T_s/\mathrm{K})$", "viridis", (0.8, 2.5), None),
        ("xhii", "ionized_fraction_i16_le", "ionized_fraction_quantization", r"$x_{\mathrm{HII}}$", "Blues", (0.0, 1.0), None),
        ("dtb", "brightness_i16_le", "brightness_quantization_mk", r"$\delta T_b\ (\mathrm{mK})$", "RdBu_r", (-110.0, 35.0), 0.0),
    ]

    # Pre-decode needed slices
    data_cache: dict[tuple[str, str], np.ndarray] = {}
    for mkey, (meta, bpath) in bins.items():
        for fname, fkey, skey, *_ in field_specs:
            data_cache[(mkey, fname)] = decode_field(bpath, meta, fkey, skey)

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
            sl = data_cache[(mkey, fname)][iz]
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
        "fig7_atlas_5field_slices",
        alignment_kwargs={"axes": axes_row0},
    )


def draw_fig8_atlas_response() -> dict[str, str]:
    """Fig. 8 (168 mm): 55-run 21cmFAST-beta parameter atlas global evolution & orthogonal trough plane."""
    idx = json.loads((ATLAS_DIR / "index.json").read_text())

    # Panel (a): Global dTb(z) & xHII(z) for matched PL and key BT models
    r_bt10 = json.loads((ATLAS_DIR / "runs/run_736b0bfde6c2.json").read_text())
    pl_id = r_bt10["pl_reference"]["pl_id"]

    curve_specs = [
        ("Matched PL", ATLAS_DIR / "pl" / f"{pl_id}.json", NAVY, "-", 1.55),
        ("BT (10, 2.5)", ATLAS_DIR / "runs/run_736b0bfde6c2.json", BT10_COL, "-", 1.55),
        ("BT (10, 3.25)", ATLAS_DIR / "runs/run_ce474e5c5075.json", TEAL_SLATE, "--", 1.25),
        ("BT (10, 4.0)", ATLAS_DIR / "runs/run_95b6837f6d31.json", AMBER, "-", 1.50),
        ("BT (3, 2.0)", ATLAS_DIR / "runs/run_3c8b696679a6.json", CRIMSON, "-.", 1.35),
        ("BT (1, 1.5)", ATLAS_DIR / "runs/run_380acb7f3e11.json", GOLD, ":", 1.35),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 86.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        height_ratios=[1.35, 0.75],
        left=0.082, right=0.985, top=0.775, bottom=0.125,
        wspace=0.25, hspace=0.08,
    )
    ax_tb = fig.add_subplot(gs[0, 0])
    ax_xh = fig.add_subplot(gs[1, 0], sharex=ax_tb)
    ax_b = fig.add_subplot(gs[:, 1])

    for label, jpath, col, ls, lw in curve_specs:
        m = json.loads(jpath.read_text())
        zg = np.asarray(m["global"]["redshift"], dtype=float)
        tb = np.asarray(m["global"]["brightness_mk"], dtype=float)
        zi = np.asarray(m["ionization_history"]["redshift"], dtype=float)
        xh = np.asarray(m["ionization_history"]["ionized_fraction"], dtype=float)
        ax_tb.plot(zg, tb, color=col, ls=ls, lw=lw, label=label)
        ax_xh.plot(zi, xh, color=col, ls=ls, lw=lw)

    ax_tb.axhline(0.0, color=INNER_SPINE, ls="--", lw=0.75, zorder=1.0)
    ax_tb.axvline(14.35, color=SLATE, ls=":", lw=0.8, alpha=0.75)
    ax_tb.axvline(8.17, color=SLATE, ls=":", lw=0.8, alpha=0.75)
    ax_xh.axvline(14.35, color=SLATE, ls=":", lw=0.8, alpha=0.75)
    ax_xh.axvline(8.17, color=SLATE, ls=":", lw=0.8, alpha=0.75)

    ax_tb.set(xlim=(6.0, 32.0), ylim=(-125.0, 32.0), yticks=[-100, -50, 0])
    ax_tb.set_ylabel(r"$\overline{\delta T_b}\ (\mathrm{mK})$", labelpad=3)
    ax_tb.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_tb.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    panel_header(ax_tb, "(a)", "Global 21-cm & ionization evolution")
    format_box_axes(ax_tb, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=7.2)
    plt.setp(ax_tb.get_xticklabels(), visible=False)

    ax_xh.set(xlim=(6.0, 32.0), ylim=(-0.05, 1.08), yticks=[0.0, 0.5, 1.0])
    ax_xh.set_xlabel(r"Redshift $z$", labelpad=3)
    ax_xh.set_ylabel(r"$\bar{x}_{\mathrm{HII}}$", labelpad=3)
    ax_xh.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_xh.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    format_box_axes(ax_xh, top_ticks=False, right_ticks=True, minor_x=True, minor_y=False, tick_size=7.2)

    # Panel (b): Cosmic-dawn trough plane (z_trough, dTb_min) for all 55 runs
    # Group kp_ms_grid by KP
    kp_groups: dict[float, list[tuple[float, float, float]]] = {}
    oat_esc, oat_xray, oat_sf = [], [], []
    base_pt = None
    for r in idx["inventory"]:
        kind = r["role"]["kind"]
        z_tr = float(r["summary"]["trough_redshift"])
        tb_min = float(r["summary"]["trough_brightness_mk"])
        if tb_min >= -5.0:  # exclude already-ionized z=6 zero-trough extreme corners
            continue
        if kind in ("baseline", "kp_ms_grid"):
            kp = float(r["parameters"]["KP_h_Mpc"])
            ms = float(r["parameters"]["MS"])
            kp_groups.setdefault(kp, []).append((ms, z_tr, tb_min))
            if kind == "baseline":
                base_pt = (z_tr, tb_min)
        elif kind == "astro_oat":
            p = r["role"]["parameter"]
            if p in ("F_ESC10", "ALPHA_ESC"):
                oat_esc.append((z_tr, tb_min))
            elif p in ("L_X", "NU_X_THRESH"):
                oat_xray.append((z_tr, tb_min))
            else:
                oat_sf.append((z_tr, tb_min))

    kp_colors = {1.0: GOLD, 3.0: CRIMSON, 10.0: BT10_COL, 20.0: TEAL_SLATE, 30.0: SLATE}
    for kp, pts in sorted(kp_groups.items()):
        pts.sort(key=lambda x: x[0])
        zs_k = [p[1] for p in pts]
        tbs_k = [p[2] for p in pts]
        ax_b.plot(zs_k, tbs_k, color=kp_colors.get(kp, NAVY), lw=1.25, marker="o", ms=3.5, zorder=3.5)

    # Plot OAT astrophysical perturbations
    if oat_sf:
        ax_b.scatter([p[0] for p in oat_sf], [p[1] for p in oat_sf], s=18, color=SLATE, marker="o", alpha=0.65, zorder=2.5)
    if oat_xray:
        ax_b.scatter([p[0] for p in oat_xray], [p[1] for p in oat_xray], s=26, color=CRIMSON, marker="^", zorder=4.0)
    if oat_esc:
        ax_b.scatter([p[0] for p in oat_esc], [p[1] for p in oat_esc], s=28, color="#2d8a4e", marker="x", lw=1.2, zorder=4.2)

    # Matched PL marker & baseline marker
    r_pl = json.loads((ATLAS_DIR / "pl" / f"{pl_id}.json").read_text())
    ax_b.plot(r_pl["summary"]["trough_redshift"], r_pl["summary"]["trough_brightness_mk"], marker="*", ms=8.0, mfc=NAVY, mec="white", mew=0.5, ls="none", zorder=5.0)
    if base_pt:
        ax_b.plot(base_pt[0], base_pt[1], marker="D", ms=5.0, mfc=AMBER, mec=INK, mew=0.6, ls="none", zorder=5.2)

    ax_b.set(xlim=(9.5, 31.5), ylim=(-188.0, -22.0), xticks=[10, 15, 20, 25, 30], yticks=[-180, -140, -100, -60, -20])
    ax_b.set_xlabel(r"Absorption trough redshift $z_{\mathrm{trough}}$", labelpad=3)
    ax_b.set_ylabel(r"Trough depth $\overline{\delta T_b}_{\min}\ (\mathrm{mK})$", labelpad=3)
    ax_b.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_b.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    panel_header(ax_b, "(b)", "55-run orthogonal trough plane")
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=7.2)

    # Unified top legend
    handles = [
        Line2D([], [], color=NAVY, lw=1.5, marker="*", ms=6.0, label="Matched PL"),
        Line2D([], [], color=BT10_COL, lw=1.5, label="BT (10, 2.5)"),
        Line2D([], [], color=AMBER, lw=1.5, label="BT (10, 4.0)"),
        Line2D([], [], color=CRIMSON, lw=1.35, ls="-.", label="BT (3, 2.0)"),
        Line2D([], [], color=GOLD, lw=1.35, ls=":", label="BT (1, 1.5)"),
        Line2D([], [], ls="none", marker="^", ms=4.5, color=CRIMSON, label=r"OAT: $L_X, E_0$"),
        Line2D([], [], ls="none", marker="x", ms=4.8, color="#2d8a4e", mew=1.2, label=r"OAT: $f_{\mathrm{esc}}$"),
        Line2D([], [], ls="none", marker="o", ms=4.0, color=SLATE, label="OAT: SF params"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.992),
        ncol=4,
        fontsize=7.2,
        columnspacing=0.95,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig8_atlas_response",
        alignment_kwargs={"axes": [ax_tb, ax_b]},
    )


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "fig7_atlas_5field_slices": draw_fig7_atlas_5field_slices(),
        "fig8_atlas_response": draw_fig8_atlas_response(),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
