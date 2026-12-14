"""Generate the main halo comparison rows and the full threshold supplement."""
import json

from halo_volume_stats import contrasts
from products import OUTPUT, QA

METRICS = ("per_mpc3", "fcoll", "cell_slope", "low", "mid")
MAIN = (
    "volume_40",
    "volume_80",
    "volume_120",
    "resolution_8_80",
    "resolution_8_120",
    "cutoff_384_40",
    "cutoff_384_80",
    "cutoff_432_80",
)


def display(item, tex=False):
    if not item:
        return r"\ldots" if tex else "–"
    status = item["decision"]
    if status in ("sparse", "unresolved"):
        return status
    value = f"{100*item['max_change']:.1f}"
    if status == "pass":
        return value
    if status == "fail":
        return r"\textbf{" + value + "}" if tex else "**" + value + "**"
    if status == "mesh":
        return value + (r"$^\dagger$" if tex else "†")
    raise ValueError("Unknown comparison outcome")


def indexed(report):
    records = {}
    for t in report["thresholds"]:
        pair = (t["z"], t["mass"])
        if pair in records:
            raise ValueError("Duplicate thresholds")
        records[pair] = t["comparisons"]
        for key, a, b in contrasts():
            row = t["comparisons"][key]
            if tuple(row["start"]) != a or tuple(row["end"]) != b or len(row["trials"]) != 2:
                raise ValueError("Incorrect comparison")
    if set(records) != {(z, m) for z in (10, 8) for m in (1e8, 3e8, 1e9)}:
        raise ValueError("Missing redshift or mass")
    return records


def rows(report):
    records = indexed(report)
    result = []
    for key, a, b in contrasts():
        if key not in MAIN:
            continue
        if key in ("resolution_8_80", "cutoff_384_40"):
            result.append(r"\hline")
        if a[0] != b[0]:
            heading = rf"$L:\ {a[0]}\to{b[0]}$", rf"$K={a[2]}$"
        elif a[1] != b[1]:
            heading = rf"$n:\ {a[1]}\to{b[1]}$", rf"$K={a[2]}$"
        else:
            heading = rf"$K:\ {a[2]}\to{b[2]}$", rf"$n={a[1]}$"
        row = list(heading)
        for z in (10, 8):
            checks = records[z, 1e8][key]["checks"]
            for k in METRICS:
                if k not in checks and (a[0] == 8 or k not in ("low", "mid") or (a[2] == 120 and k == "mid")):
                    raise ValueError(f"Missing {key} {k}")
                row.append(display(checks.get(k), tex=True))
        result.append(" & ".join(row) + r" \\")
    return "\n".join(result) + "\n"


def supplement(report):
    records = indexed(report)
    lines = [
        "# Volume, sampling and initial-mode comparisons",
        "",
        "Each row changes one control. The two settings give box side L in h⁻¹ Mpc, particles per axis n and upper wavenumber K in h/Mpc. Entries are the maximum absolute percentage changes across both seeds for PL, BT10 and their BT10/PL ratio. The count and mass columns together define the abundance check. Each clustering column has its own check.",
        "",
        "**Bold** entries exceed 10% before rounding. A dagger marks sensitivity to the mesh used to measure bias. Sparse rows miss the count or particle floor, unresolved rows contain an undefined or nonpositive statistic, and a dash indicates an unavailable band. The common column uses the same 26 signed wavevectors in the two boxes. See the [methods](../HALO_VOLUME.md) and [per-seed results](halo_volume.json).",
    ]
    for (z, m), tests in records.items():
        name = {1e8: "10⁸", 3e8: "3 × 10⁸", 1e9: "10⁹"}[m]
        lines += [
            "",
            f"## z = {z:g}, minimum mass {name} solar masses",
            "",
            "| (L, n, K) from | (L, n, K) to | Count density | Mass fraction | Cell slope | Low k | Mid k | Common |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, start, end in contrasts():
            checks = tests[key]["checks"]
            row = [str(start), str(end)] + [display(checks.get(k)) for k in (*METRICS, "common")]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = OUTPUT / "qa/halo_volume.json"
    data = json.loads((path if path.exists() else QA / "halo_volume.json").read_text())
    (OUTPUT / "qa").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "halo_volume.tex").write_text(rows(data))
    (OUTPUT / "qa/halo_volume_summary.md").write_text(supplement(data))
