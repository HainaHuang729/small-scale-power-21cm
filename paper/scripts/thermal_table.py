"""Produce the native BT10 comparison for the manuscript."""
import json

from products import QA, OUTPUT


def rows(report):
    result = []
    for key, t in report["targets"].items():
        index = int(key[-1]) + 1
        controls = [
            (t["rows"][tag], name)
            for tag, name in (
                ("fixed", "Fixed"),
                ("neutral", "Neutral fit"),
                ("pl_exchange", "X-ray exchange"),
            )
        ]
        if t["best"] is not None:
            if not t["rows"][t["best"]]["history_pass"] or len(t["repeat"]) != 2:
                raise ValueError("Incomplete selected control")
            controls.append((t["rows"][t["best"]], "Joint fit"))
            controls.extend((r, f"Repeat {j}") for j, r in enumerate(t["repeat"], 1))
        for r, name in controls:
            x, k, s = r["rms"][:3]
            row = [
                str(index),
                name,
                f"{x:.4f}",
                f"{100*k:.2f}",
                f"{100*s:.2f}",
                f"${r['d0_loss']:.2f}$",
                f"{r['common_distance']:.2f}",
                f"${r['normalized_21cm_delta']:.2f}$",
                "Yes" if r["history_pass"] else "No",
            ]
            result.append(" & ".join(row) + r" \\")
        result.append(r"\hline")
    return "\n".join(result[:-1]) + "\n"


if __name__ == "__main__":
    (OUTPUT / "thermal_matches.tex").write_text(rows(json.loads((QA / "thermal_audit.json").read_text())))
