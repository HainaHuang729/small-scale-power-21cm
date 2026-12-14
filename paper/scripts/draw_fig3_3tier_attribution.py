"""Plot the two explicitly uncalibrated reference conventions for the same 300 fits."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np

from products import OUTPUT, write_json
from profiles import audit
from style_prd import apply_prd_style, export_prd_figure, format_box_axes, MM_TO_IN, SINGLE_COL_MM


def main():
    report = audit()
    tiers = report["tiers"]
    apply_prd_style()
    fig = plt.figure(figsize=(SINGLE_COL_MM * MM_TO_IN, 91 * MM_TO_IN))
    ax = fig.add_axes([0.16, 0.155, 0.79, 0.60])
    styles = [
        ("LF", "#af263b", "-", 2.8),
        ("LF + reion.", "#252c39", (0, (3, 2.5)), 1.2),
        ("+ mock HERA", "#1863a7", "-", 1.7),
    ]
    handles = []
    for t, (name, color, ls, width) in zip(tiers.values(), styles, strict=True):
        cells = t["cells"]
        if t["n_valid"] != len(cells):
            raise ValueError("Incomplete profile grid. Inspect the diagnostic before plotting")
        x = np.unique([c["kp"] for c in cells])
        y = np.unique([c["ms"] for c in cells])
        z = np.array([c["delta_pl"] for c in cells]).reshape(len(y), len(x))
        ax.contour(x, y, z, levels=[-2.0], colors=[color], linestyles=[ls], linewidths=width)
        handles.append(Line2D([], [], color=color, ls=ls, lw=width, label=f"{name}    {t['n_pl']}/100"))
    ax.axhline(0.968, color="#677482", lw=0.8, ls=":")
    ax.text(26, 1.04, r"$m_s = 0.968$", fontsize=10, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set(xlim=(1, 30), ylim=(0.5, 4), xticks=[1, 2, 5, 10, 20, 30], yticks=np.arange(0.5, 4.1, 0.5))
    ax.xaxis.set_major_formatter("{x:g}")
    ax.xaxis.set_minor_formatter(NullFormatter())
    format_box_axes(ax, top_ticks=False, right_ticks=False, minor_x=False, minor_y=False, tick_size=8)
    ax.set_xlabel(r"Break wavenumber $k_p$ ($h\,\mathrm{Mpc}^{-1}$)")
    ax.set_ylabel(r"Small-scale slope $m_s$")
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.997),
        fontsize=8.5,
        labelspacing=0.22,
        handlelength=2.2,
        frameon=False,
        title=r"Refitted cells with $\Delta\ln\mathcal{L}_{\rm PL}>-2$",
        title_fontsize=10,
    )
    write_json(OUTPUT / "qa/profile_diagnostic.json", report)
    print(export_prd_figure(fig, OUTPUT / "figures", "fig3_3tier_attribution"))


if __name__ == "__main__":
    main()
