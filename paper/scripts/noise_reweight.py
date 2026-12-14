"""Balance four replica levels within each independent ensemble and replay noisy data."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax

from chain_diagnostics import BATCHES
from compute_10d_dual_prior import log10_pk_ratio
from forecast import gaussian_terms
from native_inference import PLAN, noise, pair
from p0_results import K, QUANTILES, PRIORS
from pl_limit import NS, WIDTH
from products import sha
from resample import setup


def balance(power, betas):
    """Equal samples at each beta. Solve relative log Z by convex Newton steps.

    The auxiliary density is identical in each component and cancels.
    The unknown additive offset is fixed at beta=1. Return log cold weights.
    """
    if (
        power.ndim != 3
        or power.shape[1] != len(betas)
        or betas[0] != 1
        or not np.all(np.diff(betas) < 0)
        or not np.isfinite(power).all()
    ):
        raise ValueError("Expected finite step, temperature, walker scores")
    energy = power.ravel() - power.max()
    logits = energy[:, None] * betas
    z = np.zeros(len(betas))
    for _ in range(80):
        p = softmax(logits - z, axis=1)
        grad = p.mean(0) - 1 / len(z)
        if abs(grad).max() < 1e-10:
            return energy - logsumexp(logits - z, axis=1), z - (1 - betas) * power.max()
        h = np.diag(p.mean(0)) - p.T @ p / len(p)
        step = np.linalg.solve(h[1:, 1:], grad[1:])
        z[1:] += step / max(1, abs(step).max() / 4)
    raise ValueError("Temperature overlap failed")


def increments(pred, mock, errors, sigma, floor):
    """Exact change at fixed parameters. Only the data change in the quadratic."""
    inv = 1 / (sigma**2 + (0.2 * pred) ** 2 + floor**2)
    return ((pred - mock) * inv) @ errors.T - 0.5 * inv @ (errors**2).T


def reweight(like, states, power, mock, errors, betas):
    base, z = balance(power, betas)
    x = states.reshape(-1, 10)
    if states.shape[:-1] != power.shape or not np.isfinite(x).all():
        raise ValueError("Bad retained states")
    sigma = like.ref["sigma_obs"]
    floor = like.model.oof_bin_floor
    w = np.empty((len(x), len(errors) + 1))
    w[:, 0] = base
    drift = 0.0
    for start in range(0, len(x), 512):
        part = slice(start, start + 512)
        pred = like.model.predict_ps_and_sig(x[part])[0]
        check = sum(gaussian_terms(pred, mock, sigma, floor))
        drift = max(drift, float(abs(check - power.ravel()[part]).max()))
        w[part, 1:] = base[part, None] + increments(pred, mock, errors, sigma, floor)
    if drift > 0.01 or not np.isfinite(w).all():
        raise ValueError(f"Power replay drift {drift}")
    return w.T, z, drift


def statistics(x, w):
    """Weights sum to one per experiment. The sorted index is shared by trials."""
    spec = log10_pk_ratio(K, x[:, 8], x[:, 9])
    q = []
    for y in spec.T:
        order = np.argsort(y)
        v = y[order]
        q.append([np.interp(QUANTILES, np.cumsum(a[order]), v) for a in w])
    return np.column_stack(
        (w @ (x[:, 9] > NS), np.concatenate(q, axis=1), 1 / np.sum(w * w, axis=1), w.max(1))
    )


def reduction(x, logweights):
    # Keep adjacent temperatures together in each contiguous time block.
    # Record estimates for each independent group and their equal-mass mixture.
    weights = softmax(logweights, axis=-1)
    groups = [statistics(v, w) for v, w in zip(x, weights, strict=True)]
    combined = statistics(x.reshape(-1, 10), np.concatenate(weights, axis=1) / len(x))
    blue = x[:, None, :, 9] > NS
    centered = weights * (blue - np.stack(groups)[:, :, :1])
    blocks = centered.reshape(len(x), len(combined), BATCHES, -1).sum(3)
    mcse = np.sqrt(BATCHES * blocks.var(axis=2, ddof=1).sum(0)) / len(x)
    return np.stack([*groups, combined]), mcse


def compute(like, native, path, out, i):
    case = json.loads(PLAN.read_text())["cases"][i]
    with np.load(path) as f:
        if str(f["key"]) != case["label"] or float(f["width"]) != WIDTH:
            raise ValueError("Wrong case or projection")
        states, power, mock, betas = f["states"], f["power"], f["mock"], f["betas"][:4]
        if states.shape[1:3] != (2, 4) or len(states) % BATCHES:
            raise ValueError("Incomplete replica archive")
        np.testing.assert_array_equal(states[:, :, 0], f["chain"])
    expected = pair(native, i, like.ref)["ps"].mean(0)
    np.testing.assert_array_equal(mock, expected)
    errors = noise(like.ref, i).reshape(-1, 272)
    x = states.transpose(1, 0, 2, 3, 4).reshape(2, -1, 10)
    results = [reweight(like, states[:, j], power[:, j], mock, errors, betas) for j in range(2)]
    logw, z, drift = map(np.asarray, zip(*results))
    print(case["label"], "score residuals", drift, "logZ", z, flush=True)
    values = {}
    for p in PRIORS:
        vals, mcse = reduction(x, logw + (np.log(x[:, None, :, 8]) if p == "linear" else 0))
        values[p], values[p + "_mcse"] = vals, mcse
        good = (np.abs(vals[0, :, :7] - vals[1, :, :7]) <= np.array([0.03] + [0.10] * 6)).all(1)
        print(
            p,
            "repeat passes",
            good.sum(),
            "min ESS",
            vals[:2, :, 7].min(),
            "max w",
            vals[:2, :, 8].max(),
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / path.name, chain_sha=sha(path), plan_sha=sha(PLAN), logZ=z, drift=drift, errors=errors, **values
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "chains", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("index", nargs="+", type=int, choices=range(6))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    model = setup(a.device)
    for i in a.index:
        name = json.loads(PLAN.read_text())["cases"][i]["label"] + ".npz"
        compute(model, a.native, a.chains / name, a.out, i)
