"""Generate streamlined physics-first Figs. 8 and 9 for the merged Track A+B PRD manuscript:
- Fig. 8 (168 mm): End-to-end surrogate validation summary
    (a) A3 56-run direct-21cmFAST posterior validation vs 100k prior validation
    (b) 10D psx_8seed_ft HERA-272 benchmark & 16-draw native-21cmFAST closed-loop audit
- Fig. 9 (168 mm): Full 10D Joint HERA-272 constraints on (k_p, m_s) & reconstructed P_lin(k)/P_PL(k)
    (a) 3-model 10D (k_p, m_s) contours (PL_10D, BT10_10D, BT3_10D): native log-uniform k_p filled + uniform k_p (w=k_p) 68% outline
    (b) Reconstructed physical linear matter power ratio log10[P_lin(k)/P_PL(k)] over k in [1, 30] h/Mpc
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
import numpy as np

from style_prd import (
    AMBER,
    BAND_68,
    BAND_95,
    DOUBLE_COL_MM,
    EXTRAP_TINT,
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
    hpd_levels_2d,
    panel_header,
)

BASE = Path("/Users/amadeus/Documents/ChatGPT/论文")
OUT_DIR = BASE / "output/merged_ab_prd_manuscript/figures"
QA_DIR = BASE / "output/merged_ab_prd_manuscript/qa"

ARCHIVE_DIR = BASE / "output/ps_models_and_chains_20261126"
JOINT_VAL_JSON = BASE / "output/park_figure_examples/joint_sampling_validation.json"
A3_JSON = BASE / "output/park_figure_examples/review_blockers_20261121/a3_summary.json"
BLIND_V3_JSON = ARCHIVE_DIR / "reports/blind_test_240_v3_report.json"
PHYSICS_JSON = QA_DIR / "mf10d_physics_summary.json"

PL_10D_CHAIN = ARCHIVE_DIR / "chains/chain_mf10d_pl_v3_norm.npz"
BT10_10D_CHAIN = ARCHIVE_DIR / "chains/chain_mf10d_bt10_v3_norm.npz"
BT3_10D_CHAIN = ARCHIVE_DIR / "chains/chain_mf10d_bt3_v3_norm.npz"

# Distinct colorblind-safe accent for BT10_10D (deep teal-green, clearly separated from Navy and Amber)
BT10_COL = "#1b7f6e"
TEAL_FILL_68 = "#8ecdc2"
TEAL_FILL_95 = "#d8f0ec"
AMBER_FILL_68 = "#e8b48a"
AMBER_FILL_95 = "#f7e3d2"


def draw_fig8_validation_summary() -> dict[str, str]:
    """Fig. 1 (168 mm): A3 posterior direct-21cmFAST validation + 264-box (132 2-IC families) blind & closed-loop audit."""
    jval = json.loads(JOINT_VAL_JSON.read_text())["validation"]["100000_matched"]["joint_history_logL"]
    a3 = json.loads(A3_JSON.read_text())
    b3 = json.loads(BLIND_V3_JSON.read_text())
    sv2 = b3["strata_metrics_v2"]
    sv3 = b3["strata_metrics_v3"]

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 94.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.195, right=0.985, top=0.725, bottom=0.130,
        wspace=0.62,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a): Posterior direct-21cmFAST validation (A3) vs 100k prior-box validation
    rows_a = [
        (r"100k prior $|\Delta\ell_{\mathrm{hist}}|$", jval["mae"], jval["q90_abs"], None, SLATE),
        (r"A3 joint8d (28)", a3["by_group"]["joint8d"]["lnL_reion"]["mae"], a3["by_group"]["joint8d"]["lnL_reion"]["q90_abs"], a3["by_group"]["joint8d"]["lnL_reion"]["max_abs"], NAVY),
        (r"A3 fixed-joint (20)", a3["by_group"]["fixed_joint"]["lnL_reion"]["mae"], a3["by_group"]["fixed_joint"]["lnL_reion"]["q90_abs"], a3["by_group"]["fixed_joint"]["lnL_reion"]["max_abs"], NAVY),
        (r"A3 LF+$\tau$ active $\ell_\tau$ (8)", a3["by_group"]["fixed_lf_tau"]["lnL_tau"]["mae"], a3["by_group"]["fixed_lf_tau"]["lnL_tau"]["q90_abs"], a3["by_group"]["fixed_lf_tau"]["lnL_tau"]["max_abs"], NAVY),
        (r"4-IC $|\ell_{\mathrm{emu}}-\ell_{\mathrm{avg}}|$ (8)", None, None, max(abs(p["emu_minus_ic_avg_like_lnL"]) for p in a3["multi_ic_comparisons"]), TEAL_SLATE),
    ]
    y_a = np.arange(len(rows_a), dtype=float)
    ax_a.axhspan(-0.5, 0.5, color=EXTRAP_TINT, lw=0, zorder=0.5)
    ax_a.axhline(0.5, color=INNER_SPINE, ls="-", lw=0.75, zorder=1.0)
    ax_a.axvline(0.05, color=INNER_SPINE, lw=0.85, ls="--", zorder=1.2)
    ax_a.axvline(1.0, color=INNER_SPINE, lw=0.85, ls=":", zorder=1.2)

    for yi, (_, v_med, v_q90, v_max, col) in zip(y_a, rows_a):
        pts = [v for v in (v_med, v_q90, v_max) if v is not None]
        if len(pts) >= 2:
            ax_a.plot([min(pts), max(pts)], [yi, yi], color=col, lw=1.40, alpha=0.85, zorder=2.2)
        if v_med is not None:
            ax_a.scatter([v_med], [yi], s=22, color=col, marker="o", zorder=3.2)
        if v_q90 is not None:
            ax_a.scatter([v_q90], [yi], s=25, color=col, marker="s", zorder=3.6)
        if v_max is not None:
            ax_a.scatter([v_max], [yi], s=27, color="white", edgecolor=col, linewidth=1.05, marker="D", zorder=4.2)

    ax_a.set_xscale("log")
    ax_a.set(
        xlim=(5.0e-3, 3.0),
        ylim=(-0.55, len(rows_a) - 0.45),
        yticks=y_a,
        yticklabels=[r[0] for r in rows_a],
    )
    ax_a.invert_yaxis()
    ax_a.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1.0]))
    ax_a.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax_a.set_xlabel(r"Log-likelihood offset $|\Delta\ell|$ (log scale)", labelpad=3)
    panel_header(ax_a, "(a)", "Posterior direct validation (A3)")
    format_box_axes(ax_a, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.2)
    ax_a.tick_params(axis="y", which="major", labelsize=10.0)

    ax_a.legend(
        handles=[
            Line2D([], [], color=NAVY, marker="o", ls="none", ms=4.1, label="MAE"),
            Line2D([], [], color=NAVY, marker="s", ls="none", ms=4.1, label=r"$q_{90}$"),
            Line2D([], [], color=NAVY, mfc="white", mec=NAVY, marker="D", ls="none", ms=4.2, label="Max"),
            Line2D([], [], color=TEAL_SLATE, mfc="white", mec=TEAL_SLATE, marker="D", ls="none", ms=4.2, label="4-IC max"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.48, 1.13),
        ncol=2,
        fontsize=10.0,
        columnspacing=1.0,
        handletextpad=0.30,
        labelspacing=0.20,
    )

    # Panel (b): 10D zero-overlap 120-family (240-box) blind test + 12-family (24-box) PL_10D_V3 closed-loop audit
    rows_b = [
        ("Blind: All 120 (2-IC)", float(sv2["all_120_2ic"]["hera272_L2"]["L2_p90"]), float(sv3["all_120_2ic"]["hera272_L2"]["L2_p90"]), float(sv3["all_120_2ic"]["hera272_L2"]["ic_floor_p90"])),
        (r"Blind: Unseen (48$\times$2)", float(sv2["unseen_viable_48"]["hera272_L2"]["L2_p90"]), float(sv3["unseen_viable_48"]["hera272_L2"]["L2_p90"]), float(sv3["unseen_viable_48"]["hera272_L2"]["ic_floor_p90"])),
        (r"Blind: PL 10D (24$\times$2)", float(sv2["post_pl_24"]["hera272_L2"]["L2_p90"]), float(sv3["post_pl_24"]["hera272_L2"]["L2_p90"]), float(sv3["post_pl_24"]["hera272_L2"]["ic_floor_p90"])),
        (r"Blind: BT10 (24$\times$2)", float(sv2["post_bt10_24"]["hera272_L2"]["L2_p90"]), float(sv3["post_bt10_24"]["hera272_L2"]["L2_p90"]), float(sv3["post_bt10_24"]["hera272_L2"]["ic_floor_p90"])),
        (r"Blind: BT3 (24$\times$2)", float(sv2["post_bt3_24"]["hera272_L2"]["L2_p90"]), float(sv3["post_bt3_24"]["hera272_L2"]["L2_p90"]), float(sv3["post_bt3_24"]["hera272_L2"]["ic_floor_p90"])),
        (r"Closed: PL v3 (12$\times$2)", float(sv2["post_pl_v3_12"]["hera272_L2"]["L2_p90"]), float(sv3["post_pl_v3_12"]["hera272_L2"]["L2_p90"]), float(sv3["post_pl_v3_12"]["hera272_L2"]["ic_floor_p90"])),
        ("All 132 (2-IC)", None, float(sv3["all_132_2ic"]["hera272_L2"]["L2_p90"]), float(sv3["all_132_2ic"]["hera272_L2"]["ic_floor_p90"])),
    ]
    y_b = np.arange(len(rows_b), dtype=float)
    ax_b.axvline(0.20, color=TEAL_SLATE, ls=":", lw=1.05, zorder=1.5)
    ax_b.axhspan(4.5, 6.55, color=EXTRAP_TINT, lw=0, zorder=0.5)
    ax_b.axhline(4.5, color=INNER_SPINE, ls="-", lw=0.75, zorder=1.0)

    for yi, (_, v_base, v_ft, v_flr) in zip(y_b, rows_b):
        pts = [v for v in (v_base, v_ft, v_flr) if v is not None]
        if len(pts) >= 2:
            ax_b.plot([min(pts), max(pts)], [yi, yi], color=SPINE, lw=1.10, zorder=2.5)
        if v_flr is not None:
            ax_b.plot(v_flr, yi, marker="o", ms=4.1, mfc="white", mec=INK, mew=1.0, ls="none", zorder=3.5)
        if v_base is not None:
            ax_b.plot(v_base, yi, marker="o", ms=4.4, mfc="white", mec=AMBER, mew=1.1, ls="none", zorder=3.8)
        ax_b.plot(v_ft, yi, marker="D", ms=4.3, mfc=NAVY, mec="white", mew=0.5, ls="none", zorder=4.6)

    ax_b.set_xscale("log")
    ax_b.set(
        xlim=(0.016, 0.90),
        ylim=(-0.55, len(rows_b) - 0.45),
        yticks=y_b,
        yticklabels=[r[0] for r in rows_b],
    )
    ax_b.invert_yaxis()
    ax_b.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5]))
    ax_b.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    ax_b.set_xlabel(r"Normalized HERA-272 $L_2\ p_{90}$ residual", labelpad=3)
    panel_header(ax_b, "(b)", "10D blind & closed-loop audit")
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.2)
    ax_b.tick_params(axis="y", which="major", labelsize=8.4)

    ax_b.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=4.3, mfc="white", mec=AMBER, mew=1.1, label="v2 surrogate"),
            Line2D([], [], ls="none", marker="D", ms=4.2, mfc=NAVY, mec="white", mew=0.5, label="v3 surrogate"),
            Line2D([], [], ls="none", marker="o", ms=4.0, mfc="white", mec=INK, mew=1.0, label="2-IC floor"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.48, 1.13),
        ncol=2,
        fontsize=8.6,
        columnspacing=0.95,
        handletextpad=0.30,
        labelspacing=0.20,
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig1_emulation_validation",
        alignment_kwargs={"axes": [ax_a, ax_b]},
    )


def draw_fig9_10d_kpms_and_pk() -> dict[str, str]:
    """Fig. 7 (168 mm): Full 10D Joint HERA-272 (k_p, m_s) contours + fixed-sigma8 P_lin(k)/P_PL(k)."""
    from compute_10d_dual_prior import NORM_CALC
    phys = json.loads(PHYSICS_JSON.read_text())

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 98.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        1, 2,
        figure=fig,
        left=0.088, right=0.985, top=0.720, bottom=0.125,
        wspace=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    model_specs = [
        ("pl_10d", PL_10D_CHAIN, r"PL ($m_s = 0.968$)", NAVY, BAND_68, BAND_95, None, 0.968),
        ("bt10_10d", BT10_10D_CHAIN, "BT10 (10, 2.5)", BT10_COL, TEAL_FILL_68, TEAL_FILL_95, 10.0, 2.5),
        ("bt3_10d", BT3_10D_CHAIN, "BT3 (3, 2.0)", AMBER, AMBER_FILL_68, AMBER_FILL_95, 3.0, 2.0),
    ]

    # Panel (a): 10D Joint (k_p, m_s) contours (native log-uniform k_p filled + uniform k_p w=k_p 68% outline)
    for key, path, _, col, fill68, fill95, truth_kp, truth_ms in model_specs:
        if not path.exists():
            continue
        ch = np.load(path)
        burn_idx = int(ch["burnin"]) // int(ch["thin"])
        samples = ch["chain"][burn_idx:].reshape(-1, 10)
        kp = samples[:, 8]
        lkp = np.log10(kp)
        ms = samples[:, 9]

        # Native chain = log-uniform k_p prior
        xc, yc, dens, lvls = hpd_levels_2d(
            lkp, ms, bounds_x=(0.0, np.log10(30.0)), bounds_y=(0.5, 4.0), bins=40, sigma=1.15
        )
        kp_grid = 10.0 ** xc
        top_lvl = float(np.max(dens)) * 1.05 + 1e-12
        ax_a.contourf(kp_grid, yc, dens, levels=[lvls[0], lvls[1], top_lvl], colors=[fill95, fill68], alpha=0.46, zorder=1.8)
        ax_a.contour(kp_grid, yc, dens, levels=[lvls[0]], colors=[col], linewidths=0.85, linestyles=["--"], zorder=2.5)
        ax_a.contour(kp_grid, yc, dens, levels=[lvls[1]], colors=[col], linewidths=1.35, linestyles=["-"], zorder=2.7)

        # Reweighted w = k_p => uniform k_p prior (68% outline)
        xc_u, yc_u, dens_u, lvls_u = hpd_levels_2d(
            lkp, ms, bounds_x=(0.0, np.log10(30.0)), bounds_y=(0.5, 4.0), bins=40, sigma=1.20, weights=kp
        )
        ax_a.contour(10.0 ** xc_u, yc_u, dens_u, levels=[lvls_u[1]], colors=[col], linewidths=1.10, linestyles=[":"], zorder=3.2)
        if truth_kp is not None:
            ax_a.plot(truth_kp, truth_ms, marker="*", ms=7.2, mfc=col, mec="white", mew=0.45, ls="none", zorder=4.8)

    ax_a.axhline(0.968, color=NAVY, ls="--", lw=1.0, alpha=0.85, zorder=2.8)
    ax_a.set_xscale("log")
    ax_a.set(
        xlim=(1.0, 30.0),
        ylim=(0.5, 4.0),
        xticks=[1, 3, 10, 30],
        yticks=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
    )
    ax_a.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax_a.set_xlabel(r"Break wavenumber $k_p\ (h\,\mathrm{Mpc}^{-1})$", labelpad=3)
    ax_a.set_ylabel(r"Small-scale slope $m_s$", labelpad=3)
    panel_header(ax_a, "(a)", r"10D joint $(k_p, m_s)$ posteriors")
    format_box_axes(ax_a, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.2)

    # Panel (b): Reconstructed physical matter power ratio log10[P_lin(k)/P_PL(k)]
    ax_b.axvspan(1.0, 3.0, color="#edf1f5", lw=0, zorder=0.4)
    ax_b.axvspan(5.0, 10.0, color="#f5efe8", lw=0, zorder=0.4)
    ax_b.axhline(0.0, color=SLATE, ls="--", lw=0.85, alpha=0.85, zorder=1.2)

    for key, _, _, col, fill68, _, truth_kp, truth_ms in model_specs:
        if key not in phys:
            continue
        pc = phys[key]["log_uniform_kp_native"]["pk_curve"]
        kk = np.asarray(pc["k_h_Mpc"], dtype=float)
        q16 = np.asarray(pc["q16"], dtype=float)
        q50 = np.asarray(pc["q50"], dtype=float)
        q84 = np.asarray(pc["q84"], dtype=float)
        if truth_kp is not None:
            truth_amp = float(NORM_CALC.log10_amp_ratio(np.array([truth_kp]), np.array([truth_ms]))[0])
            truth_curve = truth_amp + (truth_ms - 0.968) * np.log10(np.maximum(kk / truth_kp, 1.0))
        else:
            truth_curve = np.zeros_like(kk)

        ax_b.fill_between(kk, q16, q84, color=fill68, alpha=0.42, lw=0, zorder=2.0)
        ax_b.plot(kk, q50, color=col, lw=1.40, ls="-", zorder=3.0)
        ax_b.plot(kk, truth_curve, color=col, lw=1.15, ls="--", zorder=3.6)

    ax_b.text(1.65, 1.33, r"Ly$\alpha$", fontsize=8.4, color=SLATE, ha="center", va="top")
    ax_b.text(7.1, 1.33, "UV LF", fontsize=8.4, color=SLATE, ha="center", va="top")
    ax_b.set_xscale("log")
    ax_b.set(
        xlim=(1.0, 30.0),
        ylim=(-0.25, 1.45),
        xticks=[1, 3, 10, 30],
        yticks=[0.0, 0.4, 0.8, 1.2],
    )
    ax_b.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax_b.xaxis.grid(True, color=GRID_FAINT, lw=0.5, zorder=0)
    ax_b.yaxis.grid(True, color=GRID_FAINT, lw=0.5, zorder=0)
    ax_b.set_xlabel(r"Wavenumber $k\ (h\,\mathrm{Mpc}^{-1})$", labelpad=3)
    ax_b.set_ylabel(r"$\log_{10}[P_{\mathrm{lin}}(k)/P_{\mathrm{PL}}(k)]$", labelpad=3)
    panel_header(ax_b, "(b)", r"Reconstructed small-scale $P_{\mathrm{lin}}(k)$")
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, minor_x=True, minor_y=False, tick_size=8.2)

    handles = [
        Line2D([], [], ls="-", lw=1.4, color=NAVY, label=r"PL ($m_s = 0.968$)"),
        Line2D([], [], ls="-", lw=1.4, marker="*", ms=5.8, color=BT10_COL, label="BT10 (10, 2.5)"),
        Line2D([], [], ls="-", lw=1.4, marker="*", ms=5.8, color=AMBER, label="BT3 (3, 2.0)"),
        Line2D([], [], ls="-", lw=1.3, color=INK, label=r"Log-u. $k_p$ (68% / med)"),
        Line2D([], [], ls=":", lw=1.15, color=INK, label=r"Unif. $k_p$ (68% rewt.)"),
        Line2D([], [], ls="--", lw=1.15, color=INK, label="95% / Injected truth"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.992),
        ncol=2,
        fontsize=10.0,
        columnspacing=1.20,
        handletextpad=0.35,
        labelspacing=0.22,
    )

    return export_prd_figure(
        fig,
        OUT_DIR,
        "fig7_10d_kpms_and_pk",
        alignment_kwargs={"axes": [ax_a, ax_b]},
    )


def main() -> None:
    apply_prd_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {
        "fig8_validation_summary": draw_fig8_validation_summary(),
        "fig9_10d_kpms_and_pk": draw_fig9_10d_kpms_and_pk(),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
