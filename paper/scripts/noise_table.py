"""TeX rows for the native recovery test. Include the full range of unresolved counts."""
import json
from noise_release import N_DRAWS, PRIORS, keys
from products import OUTPUT, QA


def bounds(d):
    low = d["yes"]
    high = low + d["unresolved"]
    if high + d["no"] != N_DRAWS:
        raise ValueError("Missing trials")
    return str(low) if high == low else f"{low}--{high}"


def rows(data):
    result = []
    for k in keys():
        _, tag, i = k.split("_")
        row = [tag.upper() + " " + str(int(i) + 1)]
        for p in PRIORS:
            summary = data["targets"][k][p]
            fit = summary["native_mock"]
            q = fit["quantiles"][1]
            a = summary["arms"]["diagonal"]
            interval = rf"$[{q[0]:.3f},\,{q[2]:.3f}]$" if fit["sampling_pass"] else "Unresolved"
            row.extend((interval, bounds(a["contains30"]), bounds(a["above95"])))
        result.append(" & ".join(row) + r" \\")
    return "\n".join(result) + "\n"


if __name__ == "__main__":
    (OUTPUT / "native_intervals.tex").write_text(rows(json.loads((QA / "noise_summary.json").read_text())))
