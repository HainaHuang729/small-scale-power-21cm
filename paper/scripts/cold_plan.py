"""A bounded two-dimensional X-ray calibration at BT3 history 2."""
import argparse
import json
from itertools import product

import numpy as np

from products import INPUTS, sha, write_json

PARENT = INPUTS / "thermal_plan.json"
PLAN = INPUTS / "cold_plan.json"
REPEAT = INPUTS / "cold_repeat_plan.json"
LUMINOSITY = [38.00, 38.22, 38.52, 38.80]
CUTOFF = [250.0, 500.0, 800.0, 1200.0]
HOLDOUT = [
    (38.07, 380.0),
    (38.13, 675.0),
    (38.20, 1070.0),
    (38.28, 320.0),
    (38.36, 590.0),
    (38.45, 960.0),
    (38.56, 540.0),
    (38.68, 1100.0),
]


def design():
    old = json.loads(PARENT.read_text())
    base = next(c for c in old["cases"] if c["label"] == "D1_bt3_1_truth")
    cases = []

    def add(arm, i, lx, cutoff, seed, shift=0.0):
        point = list(base["theta"])
        point[2] += shift
        point[6:8] = lx, cutoff
        cases.append(
            dict(
                label=f"cold_{arm}_{i:02d}",
                parent=base["parent"],
                arm=arm,
                theta=point,
                seeds=[seed, seed + 1],
            )
        )

    for i, (lx, cutoff) in enumerate(product(LUMINOSITY, CUTOFF)):
        add("train", i, lx, cutoff, 2026121301)
    for i, (lx, cutoff) in enumerate(HOLDOUT):
        add("test", i, lx, cutoff, 2026121311 + 2 * i)
    for i, (lx, cutoff) in enumerate(HOLDOUT):
        add("stress", i, lx, cutoff, 2026121311 + 2 * i, 0.025 if i % 2 else -0.025)
    with np.load(INPUTS / "ref_bundle_v3.npz") as f:
        x = np.array([c["theta"] for c in cases])
        if not np.all((f["lo"] <= x) & (x <= f["hi"])) or len(np.unique(x, axis=0)) != len(x):
            raise ValueError("Invalid campaign inputs")
    return dict(parent=sha(PARENT), ps_k=old["ps_k"], record_thermal=True, cases=cases)


def repeats():
    """Diagnostic after the independent test. Reuse the training phases at every test point."""
    plan = design()
    if plan != json.loads(PLAN.read_text()):
        raise ValueError("The original experiment changed")
    train = plan["cases"][0]
    cases = [
        dict(c, arm="repeat", label=c["label"].replace("_test_", "_repeat_"), seeds=train["seeds"])
        for c in plan["cases"]
        if c["arm"] == "test"
    ]
    return dict(plan, parent=sha(PLAN), cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat", action="store_true")
    if p.parse_args().repeat:
        write_json(REPEAT, repeats())
    else:
        write_json(PLAN, design())
