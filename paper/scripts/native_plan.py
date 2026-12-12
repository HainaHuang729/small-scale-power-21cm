"""Select two-phase native tests without looking at any new native scores."""
import argparse
import json
from pathlib import Path
import numpy as np
from products import INPUTS, QA, sha, write_json

SEEDS = (2026121241, 2026121242)
LABELS = ("pl", "bt10", "bt3")
PLAN = "native_plan.json"


def plan(p0, chains):
    ref = np.load(INPUTS / "ref_bundle_v3.npz")
    cases = []
    hashes = {}

    def add(label, kind, source, theta, *, seeds=SEEDS, **kw):
        if not np.all((ref["lo"] <= theta) & (theta <= ref["hi"])):
            raise ValueError("Outside forecast support")
        cases.append(
            dict(label=label, kind=kind, source=source, theta=theta.tolist(), seeds=list(seeds), **kw)
        )

    hashes["pilot.npz"] = sha(INPUTS / "pilot.npz")
    with np.load(INPUTS / "pilot.npz") as a:
        for tag in LABELS:
            for i, index in enumerate(a[tag + "_selected"]):
                add(f"D1_{tag}_{i}", "injection", "pilot.npz", a[tag][index], row=int(index))
    anchor = np.array(cases[0]["theta"])
    anchor[8] = 1.0
    add("pl_pivot_1", "redundant_pivot", "pilot.npz", anchor, paired_to="D1_pl_0")
    hashes["replays.npz"] = sha(INPUTS / "replays.npz")
    with np.load(INPUTS / "replays.npz") as a:
        add(
            "cpu_anchor",
            "cpu_comparison",
            "replays.npz",
            a["pl_theta"][8],
            seeds=a["pl_seed"][8].tolist(),
            row=8,
        )
    # Avoid crossing the same temperature trajectory between ensembles.
    for j, (group, suffix, arm) in enumerate(
        [("brfull", "projected", "full"), ("dense_tail", "projected", "tail"), ("oldtail", "v4", "tail")]
    ):
        path = p0 / group / "bt3.npz"
        name = group + "/bt3.npz"
        hashes[name] = sha(path)
        receipt = json.loads((QA / f"p0_tail_{suffix}.json").read_text())["arms"][arm]
        if receipt["sha256"] != hashes[name]:
            raise ValueError("Unexpected BT3 chain")
        with np.load(path) as f:
            chain = f["chain"]
        for i in range(2):
            rng = np.random.default_rng(6122550 + 2 * j + i)
            step = int(rng.integers(len(chain)))
            walker = int(rng.integers(chain.shape[2]))
            add(
                f"{group}_{i}",
                "bt3_" + arm,
                name,
                chain[step, i, walker],
                model=suffix,
                index=[step, i, walker],
            )
    name = "chain_mf10d_bt10_v3_norm.npz"
    hashes[name] = sha(chains / name)
    if hashes[name] != json.loads((INPUTS / "chains.json").read_text())["sha256"][name]:
        raise ValueError("Unexpected BT10 chain")
    with np.load(chains / name) as f:
        start = int(f["burnin"]) // int(f["thin"])
        chain, score = f["chain"][start:], f["logp"][start:]
    for i, mask in enumerate(
        (score >= np.quantile(score, 0.95), (chain[..., 9] <= 0.968) & (chain[..., 9] > 0.948))
    ):
        candidates = np.argwhere(mask)
        idx = candidates[np.random.default_rng(6122600 + i).integers(len(candidates))]
        add(
            ("bt10_high", "bt10_near_nonblue")[i],
            "bt10_stratum",
            name,
            chain[tuple(idx)],
            index=(idx + [start, 0, 0]).tolist(),
            eligible=len(candidates),
        )
    return dict(sources=hashes, ps_k=ref["k32"].tolist(), cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("p0", type=Path)
    p.add_argument("chains", type=Path)
    a = p.parse_args()
    data = plan(a.p0, a.chains)
    write_json(INPUTS / PLAN, data)
    # Post hoc phase check at the matched point with the largest mean error.
    focus = data["cases"][5]
    if focus["label"] != "D1_bt3_1":
        raise ValueError("Injection order changed")
    write_json(
        INPUTS / "phase_plan.json",
        dict(
            parent=sha(INPUTS / PLAN),
            ps_k=data["ps_k"],
            cases=[
                dict(
                    focus,
                    label=f"bt3_2_followup_{j}",
                    kind="phase_check",
                    seeds=[2026121243 + 2 * j, 2026121244 + 2 * j],
                )
                for j in range(2)
            ],
        ),
    )
    for i, d in enumerate(data["cases"]):
        print(i, d["label"], np.round(d["theta"][8:], 4))
