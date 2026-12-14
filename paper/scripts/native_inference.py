"""Refit native HERA centroids or a single declared noise realization."""
import argparse
import json
from pathlib import Path

import numpy as np

from freeze_replays import native_pair_member
from p0_results import evaluate, line
from products import INPUTS, sha
from resample import Target, setup
from stationary import run

N_DRAWS = 32
ARMS = ("diagonal", "paired")
PLAN = INPUTS / "native_plan.json"


def pair(root, i, ref, plan=PLAN):
    case = json.loads(plan.read_text())["cases"][i]
    if root.is_file():
        with np.load(root) as f:
            if str(f["plan_sha"]) != sha(plan):
                raise ValueError("Unrelated phase pairs")
            np.testing.assert_array_equal(f["seed"][i], case["seeds"])
            return {k: f[k][i] for k in ("ps", "xhi", "xhi59", "seed")}
    info = json.loads((root / f"source_{i:02d}.json").read_text())
    if (info["plan"], info["index"], info["label"]) != (sha(plan), i, case["label"]):
        raise ValueError("Native source mismatch")
    members = []
    for j, seed in enumerate(case["seeds"]):
        task = 2 * i + j
        folder = root / "tasks" / f"task_{task:03d}"
        report = json.loads((folder / "report.json").read_text())
        check = dict(
            state="PASSED",
            mode="gpu-density",
            task=task,
            seed=seed,
            dim=512,
            hii_dim=128,
            box_len=250,
            step_factor=1.005,
            coeval_z_count=361,
            chunks=12,
        )
        if any(report[k] != v for k, v in check.items()):
            raise ValueError(f"Invalid native task {task}")
        members.append(native_pair_member(folder / "spectra.npz", case["theta"], [seed], ref))
    return {k: np.array(v) for k, v in zip(("ps", "xhi", "xhi59", "seed"), zip(*members), strict=True)}


def noise(ref, index):
    """Draw observation errors only, paired across the two covariance choices."""
    rng = np.random.default_rng(np.random.SeedSequence([6122700, index]))
    z = rng.standard_normal((N_DRAWS, 272))
    alt = z.copy()
    rows = np.flatnonzero(ref["mask_1024"]) // 32
    for row in np.unique(rows):
        bins = np.flatnonzero(rows == row)
        a, b = bins[: len(bins) // 2 * 2].reshape(-1, 2).T
        alt[:, b] = 0.3 * z[:, a] + np.sqrt(1 - 0.3**2) * z[:, b]
    return np.stack((z, alt)) * ref["sigma_obs"]


def fit(p0, native, out, i, device, draw, seed, steps, bank):
    key = json.loads(PLAN.read_text())["cases"][i]["label"]
    like = setup(device)
    target = Target(like, key)
    target.mock = pair(native, i, like.ref)["ps"].mean(0)
    if draw is not None:
        target.mock += noise(like.ref, i).reshape(-1, 272)[draw]
    name = key + ".npz"
    path = out / name
    out.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    run(
        target,
        [p0 / d / name for d in ("m1", "m2")],
        path,
        seed + i,
        walkers=5,
        warm=4800,
        steps=steps,
        thin=10,
        graph=device == "cuda",
        refresh=(bank or p0 / "ptlong") / name,
        retain=4 if draw is None else 1,
    )
    line(key, evaluate(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("p0", "native", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("i", type=int, choices=range(6))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--draw", type=int, choices=range(len(ARMS) * N_DRAWS))
    p.add_argument("--seed", type=int, default=6122800)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--bank", type=Path)
    fit(**vars(p.parse_args()))
