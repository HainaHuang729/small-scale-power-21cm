"""Format the follow-up table from the two stationary ensembles."""
import json
from products import OUTPUT, QA


def rows():
    data = json.loads((QA / "p0_matched.json").read_text())["targets"]
    lines = []
    for name, key in [
        ("$D_0$", "D0"),
        ("PL 1", "D1_pl_0"),
        ("PL 2", "D1_pl_1"),
        ("BT10 1", "D1_bt10_0"),
        ("BT10 2", "D1_bt10_1"),
        ("BT3 1", "D1_bt3_0"),
        ("BT3 2", "D1_bt3_1"),
    ]:
        r = data[key]["production"]
        if not r["sampling_pass"]:
            raise ValueError("Repeat gate failed")
        cells = [name, "---" if key == "D0" else f"${r['truth'][1]:.3f}$"]
        for prior in ("log", "linear"):
            q = r[prior]["combined"]["quantiles"][1]
            cells.append(rf"$[{q[0]:.3f},\,{q[2]:.3f}]$")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (OUTPUT / "p0_intervals.tex").write_text(rows())
