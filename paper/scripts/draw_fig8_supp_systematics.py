"""Generate Fig. 8 (Appendix B, 168 mm): 103-box CHPC systematics, convergence, UV cutoff, and deep blind-spot horizon."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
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
OUT_DIR = BASE / "output/merged_ab_prd_manuscript/figures"
REPORT_JSON = BASE / "output/ps_models_and_chains_20261126/reports/chpc_supp_20261209_report.json"

BT10_COL = "#1b7f6e"


def main() -> None:
    apply_prd_style()
    d = json.loads(REPORT_JSON.read_text())

    fig = plt.figure(figsize=(DOUBLE_COL_MM * MM_TO_IN, 132.0 * MM_TO_IN))
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        left=0.088, right=0.985, top=0.922, bottom=0.098,
        wspace=0.25, hspace=0.44,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel (a): Suite A BT10 & BT3 zero-overlap posterior closed-loop validation
    sa = d["suite_a_bt_closedloop"]
    s_bt10 = sa["strata"]["bt10_v3_12"]["hera272_L2"]
    s_bt3 = sa["strata"]["bt3_v3_12"]["hera272_L2"]
    ll_bt10 = sa["likelihood"]["bt10_v3_12"]
    ll_bt3 = sa["likelihood"]["bt3_v3_12"]
    zs = [float(z) for z in s_bt10["per_z_p90"].keys()]
    y10 = [s_bt10["per_z_p90"][f"{z:.2f}"] for z in zs]
    y3 = [s_bt3["per_z_p90"][f"{z:.2f}"] for z in zs]
    xa = np.arange(len(zs))
    wa = 0.36
    ax_a.grid(True, axis="y", color=GRID_FAINT, lw=0.55, zorder=0)
    ax_a.bar(
        xa - wa / 2, y10, width=wa, color=BT10_COL, alpha=0.88, zorder=2.5,
        label=f"BT10_v3 (L2 p90={s_bt10['L2_p90']:.3f}, |ΔlnL|={ll_bt10['abs_dlnL21_samevar_p50']:.2f})",
    )
    ax_a.bar(
        xa + wa / 2, y3, width=wa, color=AMBER, alpha=0.84, zorder=2.5,
        label=f"BT3_v3 (L2 p90={s_bt3['L2_p90']:.3f}, |ΔlnL|={ll_bt3['abs_dlnL21_samevar_p50']:.2f})",
    )
    ax_a.axhline(
        s_bt10["ic_floor_p90"], color=SLATE, ls=":", lw=0.95, zorder=2.0,
        label=f"2-IC floor p90 ({s_bt10['ic_floor_p90']:.3f} / {s_bt3['ic_floor_p90']:.3f})",
    )
    ax_a.axhline(0.25, color=INNER_SPINE, ls="--", lw=0.80, zorder=1.5)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"{z:g}" for z in zs])
    ax_a.set_ylim(0.0, 0.31)
    ax_a.set_xlabel("Lightcone chunk redshift z", labelpad=2.5)
    ax_a.set_ylabel(r"Per-bin $L_2\ p_{90}$ ($|\Delta P|/\sigma_{\mathrm{HERA}}$)", labelpad=2.5)
    panel_header(ax_a, "(a)", "BT closed-loop replays (48 boxes)")
    format_box_axes(ax_a, top_ticks=True, right_ticks=True, tick_size=8.2)
    ax_a.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=INNER_SPINE, framealpha=0.92, handlelength=1.4, labelspacing=0.25)

    # Panel (b): Suite B Resolution & Volume Convergence
    sb = d["suite_b_res_vol"]
    sd_var = d["suite_d_horizon_and_variance"]["mock_realization_variance"]
    grids = [
        "512/128\n(250, 4-IC)",
        "768/256\n(250, B1)",
        "1024/256\n(250, B2)",
        "1024/256\n(500, B3)",
    ]
    snr_bt10_b = [
        float(np.mean([v["snr_272"] for v in sd_var["bt10"]["snr_4_1ic_matched_pl"]])),
        sb["B1"]["benchmarks"]["bt10"]["snr_vs_same_suite_pl"]["snr_272"],
        sb["B2"]["benchmarks"]["bt10"]["snr_vs_same_suite_pl"]["snr_272"],
        sb["B3"]["benchmarks"]["bt10"]["snr_vs_same_suite_pl"]["snr_272"],
    ]
    snr_bt3_b = [
        float(np.mean([v["snr_272"] for v in sd_var["bt3"]["snr_4_1ic_matched_pl"]])),
        sb["B1"]["benchmarks"]["bt3"]["snr_vs_same_suite_pl"]["snr_272"],
        sb["B2"]["benchmarks"]["bt3"]["snr_vs_same_suite_pl"]["snr_272"],
        sb["B3"]["benchmarks"]["bt3"]["snr_vs_same_suite_pl"]["snr_272"],
    ]
    xb = np.arange(len(grids))
    wb = 0.35
    ax_b.grid(True, axis="y", color=GRID_FAINT, lw=0.55, zorder=0)
    bars10 = ax_b.bar(xb - wb / 2, snr_bt10_b, width=wb, color=BT10_COL, alpha=0.88, zorder=2.5, label="BT10 vs matched PL")
    bars3 = ax_b.bar(xb + wb / 2, snr_bt3_b, width=wb, color=AMBER, alpha=0.84, zorder=2.5, label="BT3 vs matched PL")
    for bar in list(bars10) + list(bars3):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.65, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(grids)
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_ylim(0.0, 42.5)
    ax_b.set_xlabel("Grid DIM/HII_DIM (box size / cMpc)", labelpad=2.5)
    ax_b.set_ylabel("Matched HERA-272 SNR vs PL", labelpad=2.5)
    panel_header(ax_b, "(b)", "Resolution & volume (18 boxes)", title_size=9.4)
    format_box_axes(ax_b, top_ticks=True, right_ticks=True, tick_size=8.2)
    ax_b.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=INNER_SPINE, framealpha=0.92, handlelength=1.4, labelspacing=0.25)

    # Panel (c): Suite C High-k UV Cutoff Sensitivity
    sc = d["suite_c_kmax"]["results"]
    ks_label = ["20", "30", "50", "inf"]
    xc = np.arange(len(ks_label))
    ret10 = [sc["bt10"][k]["snr_retention_vs_inf"] * 100.0 for k in ks_label]
    ret3 = [sc["bt3"][k]["snr_retention_vs_inf"] * 100.0 for k in ks_label]
    ax_c.grid(True, axis="y", color=GRID_FAINT, lw=0.55, zorder=0)
    ax_c.axhline(100.0, color=INNER_SPINE, ls="--", lw=0.85, zorder=1.2)
    ax_c.plot(xc, ret10, "o-", lw=1.45, ms=4.5, color=BT10_COL, zorder=3.0, label="BT10 (10, 2.5)")
    ax_c.plot(xc, ret3, "s--", lw=1.45, ms=4.3, color=AMBER, zorder=3.1, label="BT3 (3, 2.0)")
    for i, (r1, r3) in enumerate(zip(ret10, ret3)):
        ax_c.annotate(f"{r1:.1f}%", (xc[i], r1), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7.6, color=BT10_COL)
        ax_c.annotate(f"{r3:.1f}%", (xc[i], r3), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.6, color=AMBER)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["20 h/Mpc", "30 h/Mpc", "50 h/Mpc", "inf (uncapped)"])
    ax_c.set_ylim(85.0, 105.0)
    ax_c.set_xlim(-0.35, 3.35)
    ax_c.set_xlabel(r"Blue-tilt saturation cutoff $k_{\max}$", labelpad=2.5)
    ax_c.set_ylabel(r"HERA-272 SNR retention vs $\infty$ (%)", labelpad=2.5)
    panel_header(ax_c, "(c)", r"High-$k$ cutoff sensitivity (16 boxes)")
    format_box_axes(ax_c, top_ticks=True, right_ticks=True, tick_size=8.2)
    ax_c.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=INNER_SPINE, framealpha=0.92, handlelength=1.6, labelspacing=0.25)

    # Panel (d): Suite D Deep Blind-Spot SNR Horizon
    dh = d["suite_d_horizon_and_variance"]["deep_horizon"]
    h_keys = ["bt_10_1p8", "bt_15_2p5", "bt_20_2p5", "bt_20_3p0"]
    h_labels = ["(10, 1.8)", "(15, 2.5)", "(20, 2.5)", "(20, 3.0)"]
    snrs_272 = [dh[k]["snr_vs_pl"]["snr_272"] for k in h_keys]
    snrs_z10 = [dh[k]["snr_vs_pl"]["snr_z10"] for k in h_keys]
    xd = np.arange(len(h_keys))
    wd = 0.35
    ax_d.grid(True, axis="y", color=GRID_FAINT, lw=0.55, zorder=0)
    b272 = ax_d.bar(xd - wd / 2, snrs_272, width=wd, color=NAVY, alpha=0.88, zorder=2.5, label="HERA-272 total SNR vs PL")
    bz10 = ax_d.bar(xd + wd / 2, snrs_z10, width=wd, color=TEAL_SLATE, alpha=0.86, zorder=2.5, label="Full z=10 slice SNR vs PL")
    for bar in list(b272) + list(bz10):
        val = bar.get_height()
        kw = {"ha": "center", "va": "bottom", "fontsize": 7.6, "color": INK, "zorder": 4.0}
        if 3.0 <= val <= 4.3:
            kw["bbox"] = {"boxstyle": "square,pad=0.06", "facecolor": "white", "edgecolor": "none", "alpha": 0.92}
        ax_d.text(bar.get_x() + bar.get_width() / 2, val + 0.55, f"{val:.1f}", **kw)
    ax_d.axhline(5.0, color=SLATE, ls="--", lw=0.85, zorder=2.0, label="5σ threshold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(h_labels)
    ax_d.set_ylim(0.0, 29.0)
    ax_d.set_xlabel(r"Deep blind-spot model $(k_p\,/\,h\,\mathrm{Mpc}^{-1},\,m_s)$", labelpad=2.5)
    ax_d.set_ylabel("HERA-272 SNR vs PL (2-IC native)", labelpad=2.5)
    panel_header(ax_d, "(d)", "Deep blind-spot horizon (20 boxes)")
    format_box_axes(ax_d, top_ticks=True, right_ticks=True, tick_size=8.2)
    ax_d.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=INNER_SPINE, framealpha=0.92, handlelength=1.4, labelspacing=0.25)

    res = export_prd_figure(fig, OUT_DIR, "fig8_supp_systematics")
    print("EXPORT_FIG8_OK", res)


if __name__ == "__main__":
    main()
