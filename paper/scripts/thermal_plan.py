"""Construct controlled thermal interventions with the same input phases."""
import argparse
import json
from copy import deepcopy
import numpy as np
from products import INPUTS, QA, sha, write_json

PARENT = INPUTS / "native_plan.json"
PLAN = INPUTS / "thermal_plan.json"
CROSS = INPUTS / "cross_plan.json"
BASIS = INPUTS / "basis_plan.json"
JOINT = INPUTS / "joint_plan.json"
VALIDATE = INPUTS / "validate_plan.json"


def design():
    parent = json.loads(PARENT.read_text())
    rows = {c["label"]: c for c in parent["cases"]}
    cases = []

    def add(key, arm, **settings):
        row = deepcopy(rows[key])
        for index, name in enumerate(
            ("fstar", "astar", "fesc", "aesc", "mturn", "tstar", "lx", "cut", "kp", "ms")
        ):
            row["theta"][index] = settings.get(name, row["theta"][index])
        cases.append(dict(parent=key, label=key + "_" + arm, theta=row["theta"], seeds=row["seeds"]))

    for key in ("D1_bt10_0", "D1_bt10_1"):
        add(key, "truth")
        add(key, "fixed", ms=0.968)
    key = "D1_bt3_1"
    lx = rows[key]["theta"][6]
    add(key, "truth")
    add(key, "bright", lx=lx + 1)
    add(key, "hard", cut=1200.0)
    add(key, "both", lx=lx + 1, cut=1200.0)
    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        x = np.asarray([c["theta"] for c in cases])
        if not np.all((x >= ref["lo"]) & (x <= ref["hi"])):
            raise ValueError("Outside model support")
    return dict(parent=sha(PARENT), ps_k=parent["ps_k"], record_thermal=True, cases=cases)


def cross():
    """Two PL fits and matched X-ray parameter exchanges per history."""
    base = design()
    path = QA / "history_search.json"
    data = json.loads(path.read_text())
    if any(sha(INPUTS / name) != digest for name, digest in data["sources"].items()):
        raise ValueError("Wrong neutral search input")
    n = data["starts_per_truth"]
    cases = []
    for j in range(2):
        original = base["cases"][2 * j]
        for arm, criterion in (("neutral", "rms"), ("spatial", "distance")):
            options = data["rows"][arm][n * j : n * (j + 1)]
            ok = [
                i
                for i, r in enumerate(options)
                if r["admissible"] and r["rms"] <= 0.02 and r["distance"] is not None
            ]
            best = min(ok, key=lambda i: options[i][criterion])
            cases.append(
                dict(original, label=original["parent"] + "_" + arm, theta=options[best]["theta"], start=best)
            )
        for t, arm in enumerate(("bt_exchange", "pl_exchange")):
            case = deepcopy(base["cases"][2 * j + t])
            case["theta"][6:8] = base["cases"][2 - 2 * j]["theta"][6:8]
            case["label"] = original["parent"] + "_" + arm
            cases.append(case)
    return dict(base, cases=cases, search_sha256=sha(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=["thermal", "cross"])
    a = p.parse_args()
    if a.block == "thermal":
        write_json(PLAN, design())
    else:
        write_json(CROSS, cross())
