"""Select PL counterfactuals for the two matched BT10 histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from forecast import Likelihood, optical_depth
from products import INPUTS, sha, write_json

SEED = 6123501
STARTS = 12


def observed(lf, tau, x59):
    pull = (tau - 0.0544) / np.where(tau < 0.0544, 0.0081, 0.007)
    d0 = lf - 0.5 * pull**2 - 0.5 * (np.maximum(x59 - 0.06, 0) / 0.05) ** 2
    keep = (lf >= -25.5) & (abs(pull) <= 2) & (x59 <= 0.16)
    return d0, keep


def search(device):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    like = Likelihood(device=device)
    r = like.ref
    rng = np.random.default_rng(SEED)
    z = r["z32"]
    rows = (z >= 6) & (z <= 15)
    pairs = INPUTS / "native_pairs.npz"
    plan = INPUTS / "native_plan.json"
    source = json.loads(plan.read_text())["cases"][2:4]
    x = np.array([c["theta"] for c in source])
    with np.load(pairs) as a:
        if str(a["plan_sha"]) != sha(plan):
            raise ValueError("Unexpected native pairs")
        target = a["xhi"][2:4].mean(1)
        x59 = a["xhi59"][2:4].mean(1)
        ps = a["ps"][2:4].mean(1)
    base, valid = observed(like.jwst.loglike_batch(x), optical_depth(target, z), x59)
    if not valid.all():
        raise ValueError("Inadmissible input")
    low, hi = r["lo"][:8], r["hi"][:8]

    def physical(u):
        return np.column_stack([low + (hi - low) * u, np.tile([10, 0.968], (len(u), 1))])

    def evaluate(u, g):
        points = physical(u)
        h = like.model.predict_history(points)
        rms = np.sqrt(np.mean((h[:, rows] - target[g][:, rows]) ** 2, axis=1))
        d0, ok = observed(like.jwst.loglike_batch(points), optical_depth(h, z), h[:, 1])
        return rms, d0, ok & (d0 >= base[g] - 2)

    def history(u, g):
        rms, _, ok = evaluate(u, g)
        return np.where(ok, rms, np.inf)

    with np.load(INPUTS / "pilot.npz") as pilot:
        u = np.unique((pilot["pl"][:, :8] - low) / (hi - low), axis=0)
    starts = []
    for j in range(2):
        scores = history(u, np.full(len(u), j))
        allowed = np.flatnonzero(np.isfinite(scores))
        ix = rng.choice(allowed, STARTS - 2, replace=False)
        starts.append(np.vstack([(x[j, :8] - low) / (hi - low), u[scores.argmin()], u[ix]]))
    g = np.repeat(np.arange(2), STARTS)
    initial = np.vstack(starts)

    def improve(u, score, scales):
        u = u.copy()
        best = score(u, g)
        for scale in scales:
            step = rng.normal(size=(len(u), 8, 8)) * scale
            # Mix whole-vector and block updates. Keep the current point on failure.
            step[:, 4:, :] *= rng.random((len(u), 4, 8)) < 0.38
            trial = (u[:, None] + step).clip(0, 1)
            values = score(trial.reshape(-1, 8), np.repeat(g, 8)).reshape(len(u), 8)
            k = values.argmin(1)
            val = values.min(1)
            use = val < best
            u[use] = trial[use, k[use]]
            best[use] = val[use]
        return u

    locked = improve(initial, history, np.geomspace(0.06, 0.0003, 128))
    print("Frozen neutral fits", history(locked, g), flush=True)
    variance = r["sigma_obs"] ** 2 + (0.2 * ps) ** 2 + like.model.oof_bin_floor**2

    def spatial(u, idx):
        score = np.full(len(u), np.inf)
        ok = history(u, idx) <= 0.02
        if np.any(ok):
            pred = like.model.predict_ps_and_sig(physical(u[ok]))[0]
            score[ok] = np.sqrt(np.sum((pred - ps[idx[ok]]) ** 2 / variance[idx[ok]], axis=1))
        return score

    refined = improve(locked, spatial, np.geomspace(0.055, 0.00015, 160))
    results = {}
    for name, u in (("initial", initial), ("neutral", locked), ("spatial", refined)):
        rms, d0, ok = evaluate(u, g)
        dist = spatial(u, g)
        results[name] = [
            dict(
                theta=v.tolist(),
                rms=float(a),
                d0=float(b),
                admissible=bool(c),
                distance=float(d) if np.isfinite(d) else None,
            )
            for v, a, b, c, d in zip(physical(u), rms, d0, ok, dist, strict=True)
        ]
    return dict(
        seed=SEED,
        starts_per_truth=STARTS,
        base=base.tolist(),
        rows=results,
        sources={
            n: sha(INPUTS / n)
            for n in (
                "native_plan.json",
                "native_pairs.npz",
                "v4_inference.npz",
                "pilot.npz",
                "ref_bundle_v3.npz",
                "uvlf_10d_hst_jwst34_table.npz",
            )
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a = p.parse_args()
    d = search(a.device)
    write_json(a.out, d)
    print("Selected distances", [r["distance"] for r in d["rows"]["spatial"]])
