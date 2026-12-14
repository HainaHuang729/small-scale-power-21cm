"""Resolution and band-limit contrasts from the frozen FoF pilot."""
import json
from products import OUTPUT, QA


def span(values):
    if not values or None in values:
        return r"\ldots"
    return rf"${min(values):.3f}\text{{--}}{max(values):.3f}$"


def rows(results):
    out = []
    for r in results["thresholds"]:
        z = r["z"]
        m = {1.0e8: r"10^8", 3.0e8: r"3\times 10^8", 1.0e9: r"10^9"}[r["mass"]]
        changes = r["cutoff_changes"]
        if len(changes) != 4 or len(r["resolution"]) != 2:
            raise ValueError("Incomplete cutoff or resolution checks")

        def drift(check):
            ratios = [v for trial in check["resolution"] for v in trial["ratios"].values()]
            if check["decision"] == "sparse":
                return "Sparse"
            return f"{100*max(abs(v-1.) for v in ratios):.1f}"

        lines = [str(int(z)), f"${m}$", drift(r), drift(r["lower_cutoff"])]
        for key in ("enhancement_halos", "enhancement_fcoll"):
            lines.append(span([a["ratios"][key] for a in changes]))
        out.append(" & ".join(lines) + r" \\")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (OUTPUT / "halo_thresholds.tex").write_text(rows(json.loads((QA / "halo_pilot.json").read_text())))
