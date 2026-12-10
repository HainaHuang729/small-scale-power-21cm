"""Generate unified 3-panel Fig. 6 (168 mm):
(a) 55-run atlas global dTb(z) & xHII(z) evolution
(b) 55-run orthogonal cosmic-dawn trough plane (z_trough, dTb_min)
(c) 21-cm power spectra Delta^2_21(k) at z=10 with HERA-272 (1000 h + 20% floor) 1-sigma error bars
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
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
    TEAL_SLATE,
    apply_prd_style,
    export_prd_figure,
    format_box_axes,
    panel_header,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
ATLAS_DIR = BASE / "21cm-reionization-3d/atlas-data"
PS_JSON = BASE / "output/merged_ab_prd_manuscript/qa/hera272_benchmark_ps.json"
OUT_DIR = BASE / "output/merged_ab_prd_manuscript/figures"

BT10_COL = "#1b7f6e"
CRIMSON = "#b44332"
GOLD = "#c79424"


def draw_fig6_atlas_and_ps() -> dict[str, str]:
    idx = json.loads((ATLAS_DIR / "index.json").read_text())
    r_bt10 = json.loads((ATLAS_DIR / "runs/run_736b0bfde6c2.json").read_text())
    pl_id = r_bt10["pl_reference"]["pl_id"]

    curve_specs = [
        ("Matched PL", ATLAS_DIR / "pl" / f"{pl_id}.json", NAVY, "-", 1.45),
        ("BT (10, 2.5)", ATLAS_DIR / "runs/run_736b0bfde6c2.json", BT10_COL, "-", 1.45),
        ("BT (10, 4.0)", ATLAS_DIR / "runs/run_95b6837f6d31.json", CRIMSON, "-", 1.35),
        ("BT (3, 2.0)", ATLAS_DIR / "runs/run_3c8b696679a6.json", AMBER, "-.", 1.35),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 86.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 3,
        figure=fig,
        height_ratios=[1.35, 0.75],
        width_ratios=[1.05, 1.05, 1.05],
        left=0.075, right=0.985, top=0.735, bottom=0.135,
        wspace=0.35, hspace=0.09,
    )
    ax_tb = fig.add_subplot(gs[0, 0])
    ax_xh = fig.add_subplot(gs[1, 0], sharex=ax_tb)
    ax_b = fig.add_subplot(gs[:, 1])
    ax_c = fig.add_subplot(gs[:, 2])

    # Panel (a): Global dTb(z) & xHII(z)
    for label, jpath, col, ls, lw in curve_specs:
        m = json.loads(jpath.read_text())
        zg = np.asarray(m["global"]["redshift"], dtype=float)
        tb = np.asarray(m["global"]["brightness_mk"], dtype=float)
        zi = np.asarray(m["ionization_history"]["redshift"], dtype=float)
        xh = np.asarray(m["ionization_history"]["ionized_fraction"], dtype=float)
        ax_tb.plot(zg, tb, color=col, ls=ls, lw=lw)
        ax_xh.plot(zi, xh, color=col, ls=ls, lw=lw)

    ax_tb.axhline(0.0, color=INNER_SPINE, ls="--", lw=0.7, zorder=1.0)
    for zmark in (8.17, 14.35):
        ax_tb.axvline(zmark, color=SLATE, ls=":", lw=0.75, alpha=0.7)
        ax_xh.axvline(zmark, color=SLATE, ls=":", lw=0.75, alpha=0.7)

    ax_tb.set(xlim=(6.0, 31.0), ylim=(-125.0, 32.0), yticks=[-100, -50, 0])
    ax_tb.set_ylabel(r"$\overline{\delta T_b}\ (\mathrm{mK})$", labelpad=2.5)
    ax_tb.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_tb.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    panel_header(ax_tb, "(a)", "Global 21-cm evolution")
    format_box_axes(ax_tb, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.0)
    plt.setp(ax_tb.get_xticklabels(), visible=False)

    ax_xh.set(xlim=(6.0, 31.0), ylim=(-0.05, 1.08), xticks=[10, 20, 30], yticks=[0.0, 0.5, 1.0])
    ax_xh.set_xlabel(r"Redshift $z$", labelpad=3)
    ax_xh.set_ylabel(r"$\bar{x}_{\mathrm{HII}}$", labelpad=2.5)
    ax_xh.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_xh.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    format_box_axes(ax_xh, top_ticks=False, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.0)

    # Panel (b): 55-run orthogonal trough plane
    kp_groups: dict[float, list[tuple[float, float, float]]] = {}
    oat_esc, oat_xray, oat_sf = [], [], []
    base_pt = None
    for r in idx["inventory"]:
        kind = r["role"]["kind"]
        z_tr = float(r["summary"]["trough_redshift"])
        tb_min = float(r["summary"]["trough_brightness_mk"])
        if tb_min >= -5.0:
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

    kp_colors = {1.0: GOLD, 3.0: AMBER, 10.0: BT10_COL, 20.0: TEAL_SLATE, 30.0: SLATE}
    for kp, pts in sorted(kp_groups.items()):
        pts.sort(key=lambda x: x[0])
        ax_b.plot([p[1] for p in pts], [p[2] for p in pts], color=kp_colors.get(kp, NAVY), lw=1.15, marker="o", ms=3.0, zorder=3.5)

    if oat_sf:
        ax_b.scatter([p[0] for p in oat_sf], [p[1] for p in oat_sf], s=14, color=SLATE, marker="o", alpha=0.65, zorder=2.5)
    if oat_xray:
        ax_b.scatter([p[0] for p in oat_xray], [p[1] for p in oat_xray], s=22, color=CRIMSON, marker="^", zorder=4.0)
    if oat_esc:
        ax_b.scatter([p[0] for p in oat_esc], [p[1] for p in oat_esc], s=24, color="#2d8a4e", marker="x", lw=1.1, zorder=4.2)

    r_pl = json.loads((ATLAS_DIR / "pl" / f"{pl_id}.json").read_text())
    ax_b.plot(r_pl["summary"]["trough_redshift"], r_pl["summary"]["trough_brightness_mk"], marker="*", ms=7.2, mfc=NAVY, mec="white", mew=0.45, ls="none", zorder=5.0)
    if base_pt:
        ax_b.plot(base_pt[0], base_pt[1], marker="D", ms=4.5, mfc=AMBER, mec=INK, mew=0.55, ls="none", zorder=5.2)

    ax_b.set(xlim=(9.5, 31.0), ylim=(-188.0, -22.0), xticks=[10, 15, 20, 25, 30], yticks=[-180, -140, -100, -60, -20])
    ax_b.set_xlabel(r"Trough redshift $z_{\mathrm{trough}}$", labelpad=3)
    ax_b.set_ylabel(r"$\overline{\delta T_b}_{\min}\ (\mathrm{mK})$", labelpad=2.5)
    ax_b.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_b.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    panel_header(ax_b, "(b)", "55-run trough plane")
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.0)

    # Panel (c): 21-cm PS redshift evolution Delta^2_21(z) at k ~ 0.244 Mpc^-1 with HERA-272 1-sigma error bars
    ps = json.loads(PS_JSON.read_text())
    z272 = np.asarray(ps["z_272"], dtype=float)
    k272 = np.asarray(ps["k_272"], dtype=float)
    sig272 = np.asarray(ps["sigma_hera"], dtype=float)
    pl_ps = np.asarray(ps["ref_pl"], dtype=float)
    b10_ps = np.asarray(ps["ref_bt10"], dtype=float)
    b3_ps = np.asarray(ps["ref_bt3"], dtype=float)

    mk = np.isclose(k272, 0.2438, atol=1e-3) & (z272 >= 6.0)
    ord_z = np.argsort(z272[mk])
    zz = z272[mk][ord_z]
    y_pl, y_b10, y_b3 = pl_ps[mk][ord_z], b10_ps[mk][ord_z], b3_ps[mk][ord_z]
    err_pl = np.hypot(sig272[mk][ord_z], 0.20 * y_pl)

    # Clip floor at 0.25 mK^2 for clean log-scale display
    flr = 0.25
    ax_c.fill_between(zz, np.maximum(y_pl - err_pl, flr), y_pl + err_pl, color="#c4d6e8", alpha=0.48, lw=0, zorder=1.5)
    ax_c.plot(zz, np.maximum(y_pl, flr), color=NAVY, lw=1.45, marker="o", ms=2.8, ls="-", zorder=3.0)
    ax_c.errorbar(
        zz, np.maximum(y_pl, flr),
        yerr=[np.minimum(err_pl, np.maximum(y_pl, flr) - flr * 0.9), err_pl],
        fmt="none", ecolor=NAVY, elinewidth=0.80, capsize=1.6, alpha=0.80, zorder=3.2,
    )
    ax_c.plot(zz, np.maximum(y_b10, flr), color=BT10_COL, lw=1.45, marker="s", ms=2.6, ls="-", zorder=3.5)
    ax_c.plot(zz, np.maximum(y_b3, flr), color=AMBER, lw=1.35, marker="^", ms=2.8, ls="-.", zorder=3.6)

    mk_z10 = np.isclose(z272, 10.0)
    err_z10_pl = np.hypot(sig272[mk_z10], 0.20 * pl_ps[mk_z10])
    snr_z10_bt10 = float(np.sqrt(np.sum(((b10_ps[mk_z10] - pl_ps[mk_z10]) / err_z10_pl) ** 2)))
    snr_z10_bt3 = float(np.sqrt(np.sum(((b3_ps[mk_z10] - pl_ps[mk_z10]) / err_z10_pl) ** 2)))
    print(f"Z10_FULL_SLICE_24BIN_SNR: BT10={snr_z10_bt10:.3f}, BT3={snr_z10_bt3:.3f} | single_k0.24_SNR: BT10={abs(y_b10[zz==10.0][0]-y_pl[zz==10.0][0])/err_pl[zz==10.0][0]:.3f}, BT3={abs(y_b3[zz==10.0][0]-y_pl[zz==10.0][0])/err_pl[zz==10.0][0]:.3f}")

    ax_c.text(
        0.04, 0.94, r"$k \simeq 0.24\,\mathrm{Mpc}^{-1}$",
        transform=ax_c.transAxes, fontsize=10.0, color=INK, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
    )
    ax_c.set_yscale("log")
    ax_c.set(
        xlim=(5.7, 14.5),
        ylim=(0.35, 95.0),
        xticks=[6, 8, 10, 12, 14],
        yticks=[1, 3, 10, 30],
    )
    ax_c.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax_c.xaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_c.yaxis.grid(True, color=GRID_FAINT, lw=0.5)
    ax_c.set_xlabel(r"Redshift $z$", labelpad=3)
    ax_c.set_ylabel(r"$\Delta^2_{21}(z)\ (\mathrm{mK}^2)$", labelpad=2.5)
    panel_header(ax_c, "(c)", "21-cm PS evolution", title_size=9.2)
    format_box_axes(ax_c, top_ticks=True, right_ticks=True, minor_x=False, minor_y=True, tick_size=8.0)

    handles = [
        Line2D([], [], color=NAVY, lw=1.45, marker="*", ms=5.8, label="PL (10, 0.968) ± 1σ"),
        Line2D([], [], color=BT10_COL, lw=1.45, label="BT (10, 2.5) [blind spot]"),
        Line2D([], [], color=CRIMSON, lw=1.35, label="BT (10, 4.0)"),
        Line2D([], [], color=AMBER, lw=1.35, ls="-.", label="BT (3, 2.0)"),
        Line2D([], [], ls="none", marker="^", ms=4.3, color=CRIMSON, label=r"OAT: $L_X, E_0$"),
        Line2D([], [], ls="none", marker="x", ms=4.6, color="#2d8a4e", mew=1.1, label=r"OAT: $f_{\mathrm{esc}}$"),
        Line2D([], [], ls="none", marker="o", ms=3.8, color=SLATE, label="OAT: SF params"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.992),
        ncol=4,
        fontsize=10.0,
        columnspacing=0.80,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig6_atlas_and_ps",
        alignment_kwargs={"axes": [ax_tb, ax_b, ax_c]},
    )


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {"fig6_atlas_and_ps": draw_fig6_atlas_and_ps()}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
