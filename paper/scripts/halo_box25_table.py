"""Generate the large-volume paper rows and per-control sensitivity tables."""
import json

from halo_box25_audit import CONTRASTS, LARGE, plan
from halo_plan import SEEDS, SHAPES
from halo_volume_table import METRICS, display
from products import OUTPUT, QA

NAMES = {
    "volume_256": "8 → 25, PM256 start",
    "volume_128": "8 → 25, PM128 start",
    "force_mesh": "8, PM128 → PM256",
    "force_mesh_512": "8, PM256 → PM512",
    "resolution": "8, 240³ → 384³ particles",
}


def summary(report):
    p = plan()
    records = {c["label"]: c for c in p["cases"]}
    if set(report["runs"]) != set(records):
        raise ValueError("Missing runs")
    boxes = {
        (c["seed"], c["shape"]): report["runs"][label]
        for label, c in records.items()
        if (c["side"], c["grid"], c["pm"]) == LARGE
    }
    keys = [(z, m) for z in p["redshifts"] for m in p["thresholds_msun"]]
    if [(t["z"], t["mass"]) for t in report["thresholds"]] != keys:
        raise ValueError("Incorrect thresholds or redshifts")
    for t in report["thresholds"]:
        i = p["thresholds_msun"].index(t["mass"])
        if [row["seed"] for row in t["long_band"]] != list(SEEDS):
            raise ValueError("Missing long-mode data")
        for name, (start, end) in CONTRASTS.items():
            v = t["comparisons"][name]
            if tuple(v["start"]) != start or tuple(v["end"]) != end:
                raise ValueError("Misidentified comparison")
        pairs = []
        for long in t["long_band"]:
            pl, bt = [boxes[long["seed"], s][f"z{t['z']:g}"][i] for s in SHAPES]
            pairs.append(
                dict(
                    seed=long["seed"],
                    halos=pl["halos"],
                    count=bt["halos"] / pl["halos"] if pl["halos"] else None,
                    mass=bt["fcoll"] / pl["fcoll"] if pl["fcoll"] else None,
                    long=long["enhancement"] if long["usable"] else None,
                    mesh=long["mesh_change"],
                )
            )
        yield t, pairs


def span(pairs, field):
    values = [r[field] for r in pairs]
    if None in values:
        return r"\ldots"
    fmt = "d" if field == "halos" else ".3f"
    return "--".join(format(v, fmt) for v in (min(values), max(values)))


def worst(t, metric):
    checks = [t["comparisons"][k]["checks"][metric] for k in ("volume_128", "volume_256")]
    for state in ("sparse", "unresolved"):
        if any(c["decision"] == state for c in checks):
            return state
    c = max(checks, key=lambda c: c["max_change"])
    value = display(dict(c, decision="fail" if c["max_change"] > 0.1 + 1e-12 else "pass"), tex=True)
    return value + (r"$^\dagger$" if any(c["decision"] == "mesh" for c in checks) else "")


def rows(report):
    lines = []
    for t, pairs in summary(report):
        m = {3e8: r"$3\times10^8$", 1e9: r"$10^9$"}[t["mass"]]
        row = [f"{t['z']:g}", m] + [span(pairs, k) for k in ("halos", "count", "mass", "long")]
        row += [worst(t, k) for k in METRICS]
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines) + "\n"


def supplement(report):
    lines = [
        "# Massive halos in the 25 h⁻¹ Mpc runs",
        "",
        "All four large boxes have 750³ particles and an initial cutoff of 80 h/Mpc. "
        "The first table gives the PL count and BT10/PL ratios for count, collapsed mass fraction "
        "and halo–matter cross bias over [2π/25, π/4) h/Mpc. The last column is the maximum absolute "
        "percentage change in this bias for PL, BT10 or their ratio when the measurement cells double in width.",
        "",
        "| z | Mass (M☉) | Seed | PL halos | Count ratio | Mass ratio | Long bias ratio | Mesh (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    entries = list(summary(report))
    for t, pairs in entries:
        for pair in pairs:
            row = [f"{t['z']:g}", f"{t['mass']:.0e}", str(pair["seed"]), str(pair["halos"])]
            for k in ("count", "mass", "long", "mesh"):
                v = pair[k]
                row.append("–" if v is None else (f"{v * 100:.2f}" if k == "mesh" else f"{v:.3f}"))
            lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Sensitivity to box size by tracer",
        "",
        "Entries give the maximum absolute percentage change from 8 to 25 h⁻¹ Mpc across both "
        "small-box mesh choices, both seeds, both redshifts and both mass cuts. The ratio is "
        "formed within each box before calculating its change. The new long band has no comparison.",
        "",
        "| Statistic | Count density | Mass fraction | Cell slope | Low k | Mid k |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    trials = [
        v for t, _ in entries for k in ("volume_128", "volume_256") for v in t["comparisons"][k]["trials"]
    ]
    for tracer, label in (("PL", "PL"), ("BT10", "BT10"), ("enhancement", "BT10/PL")):
        row = [label]
        for key in METRICS:
            if any(not v["resolved"] or v["ratios"][key] is None for v in trials):
                row.append("unresolved")
                continue
            change = max(abs(v["ratios"][key][tracer] - 1) for v in trials)
            value = f"{100 * change:.2f}"
            row.append(f"**{value}**" if change > 0.1 + 1e-12 else value)
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Individual comparisons",
        "",
        "The tables below give maximum absolute percentage changes over PL, BT10, their ratio and "
        "both seeds. Bold entries exceed 10% before rounding. A dagger flags a failed assignment-mesh "
        "check. The 8 h⁻¹ Mpc controls change the long-range force mesh (PM) at 240³ particles, "
        "then particle sampling at PM512. The last column uses the 26 signed even harmonics of "
        "the mid band in the 8 h⁻¹ Mpc controls. No identical wavevector lies in either band "
        "across the two volumes. See the [methods](../HALO_BOX25.md) and "
        "[numerical report](halo_box25.json).",
    ]
    for t, _ in entries:
        lines += [
            "",
            f"### z = {t['z']:g}, minimum mass {t['mass']:.0e} solar masses",
            "",
            "| Side (h⁻¹ Mpc) and change | Count density | Mass fraction | Cell slope | Low k | Mid k | Even subset |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, label in NAMES.items():
            checks = t["comparisons"][name]["checks"]
            row = [label] + [display(checks[k]) for k in METRICS] + [display(checks.get("common"))]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = OUTPUT / "qa/halo_box25.json"
    data = json.loads((path if path.exists() else QA / path.name).read_text())
    path.parent.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "halo_box25.tex").write_text(rows(data))
    (OUTPUT / "qa/halo_box25_summary.md").write_text(supplement(data))
