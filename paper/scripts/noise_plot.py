"""Paired posterior and repeated-noise diagnostics at k = 30 h/Mpc."""
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from noise_release import keys, N_DRAWS, PRIORS
from products import OUTPUT, QA, sha, write_json
from qa_audit_merged import pdf_stats
from style_prd import apply_prd_style, export_prd_figure, NAVY, SLATE, AMBER, DOUBLE_COL_MM, MM_TO_IN

STEM = "fig_native_noise"
LABELS = ("PL 1", "PL 2", "BT10 1", "BT10 2", "BT3 1", "BT3 2")


def draw(data, dest):
    if data["k_h_Mpc"] != [20.0, 30.0] or list(data["targets"]) != keys():
        raise ValueError("Need the six declared injections in order")
    apply_prd_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(DOUBLE_COL_MM * MM_TO_IN, 158 * MM_TO_IN),
        sharex="col",
        sharey=True,
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    fig.subplots_adjust(left=0.128, right=0.97, top=0.796, bottom=0.16, hspace=0.42, wspace=0.16)
    for row, prior in enumerate(PRIORS):
        left, right = axes[row]
        y = np.arange(6)[::-1]
        name = ("Log-uniform", "Uniform")[row]
        for col, ax in enumerate((left, right)):
            ax.set_yticks(y, LABELS)
            ax.set_ylim(-0.6, 5.6)
            ax.spines[["left", "top", "right"]].set_visible(False)
            ax.tick_params(axis="y", length=0, pad=6)
            ax.tick_params(axis="x", length=3, pad=3)
            ax.axhline(1.5, color="#d5dce0", lw=0.5, zorder=0)
            ax.axhline(3.5, color="#d5dce0", lw=0.5, zorder=0)
            title = ("Noiseless intervals", "Independent noise")[col]
            ax.set_title(f"{'abcd'[2*row+col]}   {title}", loc="left", fontsize=9.5, pad=8)
        left.text(
            -0.19,
            1.225,
            name + " break prior",
            color=NAVY,
            weight="bold",
            fontsize=10,
            transform=left.transAxes,
        )
        left.set(xlim=(-0.39, 1.95), xticks=(0, 0.5, 1, 1.5))
        right.set(xlim=(-0.035, 1.035), xticks=(0, 0.25, 0.5, 0.75, 1))
        lo, _, hi = data["D0"][prior]["quantiles"][1]
        left.axvspan(lo, hi, lw=0, color="#edf1f5", zorder=-1)
        for num, (k, target) in enumerate(data["targets"].items()):
            r = target[prior]
            for offset, origin, color, marker in (
                (0.16, "emulator_mock", SLATE, "s"),
                (-0.16, "native_mock", NAVY, "o"),
            ):
                yy = y[num] + offset
                item = r[origin]
                if not item["sampling_pass"]:
                    left.text(0.05, yy, "Unresolved fit", ha="left", va="center", fontsize=7.2, color=AMBER)
                    continue
                a, b, c = item["quantiles"][1]
                if not -0.39 < a <= b <= c < 1.95:
                    raise ValueError("Interval outside panel")
                left.plot([a, c], [yy] * 2, color=color, lw=1.05)
                left.plot(
                    b, yy, marker=marker, ms=3.5, mfc=color if marker == "o" else "white", mec=color, mew=0.9
                )
            left.plot([target["truth"][1]] * 2, [y[num] - 0.32, y[num] + 0.32], lw=1.4, color=AMBER, zorder=4)
            arm = r["arms"]["diagonal"]
            if all(arm[k]["unresolved"] == N_DRAWS for k in ("above95", "contains30")):
                right.text(0.5, y[num], "Unresolved", ha="center", va="center", fontsize=8, color=SLATE)
                continue
            for offset, key, color, marker in (
                (0.16, "contains30", NAVY, "o"),
                (-0.16, "above95", AMBER, "s"),
            ):
                yy = y[num] + offset
                event = arm[key]
                if event["yes"] + event["no"] + event["unresolved"] != N_DRAWS:
                    raise ValueError("Invalid denominator")
                if event["unresolved"] == N_DRAWS:
                    right.text(0.5, yy, "Unresolved", ha="center", va="center", fontsize=7.2, color=color)
                    continue
                right.plot(event["wilson_envelope"], [yy] * 2, lw=0.9, color=color)
                low, high = event["fraction_bounds"]
                if low == high:
                    right.plot(low, yy, marker=marker, color=color, ms=3.5)
                else:
                    right.plot([low, high], [yy] * 2, lw=3, solid_capstyle="butt", color=color)
    axes[1, 0].set_xlabel(r"$\log_{10}(P_m/P_{\rm PL})$", labelpad=4)
    axes[1, 1].set_xlabel("Fraction of 32 trials", labelpad=4)
    fig.text(0.045, 0.955, r"Matched recovery at $k=30\,h\,\mathrm{Mpc}^{-1}$", fontsize=12, weight="bold")
    fig.text(0.97, 0.955, "Above IC Nyquist", ha="right", color=SLATE, fontsize=8.5)
    fig.legend(
        handles=[
            Line2D([], [], lw=1, color=SLATE, marker="s", mfc="white", ms=4, label="Emulator mock"),
            Line2D([], [], lw=1, color=NAVY, marker="o", ms=4, label="Native mock"),
            Line2D([], [], lw=0, color=AMBER, marker="|", ms=8, mew=1.5, label="Input"),
            Patch(facecolor="#e2e9ee", label="Baseline 95%"),
            Line2D([], [], lw=1, color=NAVY, marker="o", ms=4, label="Covers input"),
            Line2D([], [], lw=1, color=AMBER, marker="s", ms=4, label="Blue probability > 0.95"),
        ],
        ncol=6,
        fontsize=7.7,
        handlelength=1.25,
        handletextpad=0.4,
        columnspacing=1.0,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.94),
    )
    fig.text(
        0.045,
        0.056,
        "Left   Median and central 95% interval with observed auxiliary data held fixed.",
        fontsize=8,
        color=SLATE,
    )
    fig.text(
        0.045,
        0.026,
        "Right   Thin lines show 95% Wilson envelopes. Thick segments span unresolved outcomes.",
        fontsize=8,
        color=SLATE,
    )
    result = export_prd_figure(fig, dest, STEM)
    if set(result.values()) != {"PASS"}:
        raise ValueError(result)
    audit = pdf_stats(dest / (STEM + ".pdf"))
    for check in ("alignment", "bbox_check"):
        audit[check] = json.loads((dest / (STEM + "." + check + ".json")).read_text())
    return audit


def main():
    path = QA / "noise_summary.json"
    dest = OUTPUT / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as scratch:
        audit = draw(json.loads(path.read_text()), Path(scratch))
        for ext in ("pdf", "png"):
            shutil.copyfile(Path(scratch) / f"{STEM}.{ext}", dest / f"{STEM}.{ext}")
    audit["data_sha256"] = sha(path)
    write_json(OUTPUT / "qa" / (STEM + ".pdf_audit.json"), audit)


if __name__ == "__main__":
    main()
