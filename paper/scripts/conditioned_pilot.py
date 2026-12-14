"""Small matched, emulator-only Asimov pilot. Freeze the rule before scoring HERA.

D0 uses the 34-point LF and actual split-normal Planck and dark-pixel terms.
Select two distinct seeded draws per fixed shape with LF chi-square <= 51,
absolute tau residual <= 2 side-specific standard deviations and xHI<=0.16.
No ranking on the injected power or the HERA score. Save all candidates.
The small SMC runs diagnose feasibility and Monte Carlo instability only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from forecast import Likelihood, INPUTS, gaussian_terms


def bridge(rng, u, scores, evaluate, component, trace):
    """Adaptive tempering with systematic resampling and symmetric random walks."""
    n, dim = u.shape
    beta = 0.0
    for _ in range(100):
        log_l = scores[:, component]
        if not np.isfinite(log_l).any():
            raise ValueError("No finite particles")
        # Find the next temperature with incremental ESS approximately 0.6 N.
        low, high = beta, 1.0
        for j in range(30):
            nxt = high if j == 0 else (low + high) / 2
            w = softmax((nxt - beta) * log_l)
            if 1 / (w @ w) >= 0.6 * n:
                low = nxt
                if low == 1.0:
                    break
            else:
                high = nxt
        if low <= beta:
            raise ValueError("Insufficient overlap between temperatures")
        weights = softmax((low - beta) * log_l)
        beta = low
        indices = np.searchsorted(weights.cumsum(), (np.arange(n) + rng.random()) / n)
        u, scores = u[indices], scores[indices]
        chol = np.linalg.cholesky(np.cov(u.T) + 1e-7 * np.eye(dim))
        accepted = 0
        for scale in (2.38, 1.0, 0.5):
            prop = u + (rng.normal(size=u.shape) @ chol.T) * (scale / np.sqrt(dim))
            valid = np.flatnonzero(((prop >= 0) & (prop <= 1)).all(axis=1))
            if not len(valid):
                continue
            new = evaluate(prop[valid])
            delta = new - scores[valid]
            ratio = delta[:, :component].sum(axis=1) + beta * delta[:, component]
            keep = np.log(rng.random(len(valid))) < ratio
            u[valid[keep]], scores[valid[keep]] = prop[valid[keep]], new[keep]
            accepted += int(keep.sum())
        trace.append(
            dict(
                component=component,
                beta=beta,
                incremental_ess=float(1 / (weights @ weights)),
                acceptance=accepted / (3 * n),
                distinct=len(np.unique(u, axis=0)),
            )
        )
        if beta == 1.0:
            return u, scores
    raise RuntimeError("Tempering failed to reach the target")


def run(like, n, seed, output, repeat=None):
    rng = np.random.default_rng(seed)
    r = like.ref
    lo, hi = r["lo"].copy(), r["hi"].copy()
    lo[8], hi[8] = np.log10([lo[8], hi[8]])
    arrays, trace = {}, {}

    def physical(u, tag=None):
        x = np.tile(r["truth_" + (tag or "pl")], (len(u), 1))
        d = u.shape[1]
        x[:, :d] = lo[:d] + (hi - lo)[:d] * u
        if d == 10:
            x[:, 8] = 10 ** x[:, 8]
        return x

    def aux(u, tag=None):
        c = like.components(physical(u, tag))
        return np.column_stack([c[k] for k in ("lf", "tau_term", "xhi_term")])

    for tag in (None,) if repeat else ("pl", "bt10", "bt3", None):
        key = tag or "free"
        u = rng.random((n, 8 if tag else 10))
        scores = aux(u, tag)
        trace[key] = []
        for j, stage in enumerate(("LF", "LF_tau", "D0")):
            u, scores = bridge(rng, u, scores, lambda v: aux(v, tag), j, trace[key])
            if not tag:
                arrays[stage] = physical(u)
        if tag:
            arrays[tag] = physical(u, tag)
    arrays["scores_D0"] = scores
    if repeat:
        with np.load(repeat) as fixed:
            if int(fixed["seed"]) == seed:
                raise ValueError("Use a fresh seed for an independent SMC repeat")
            for name in fixed.files:
                if name.startswith(("pl", "bt10", "bt3")) or name.endswith("_mock"):
                    arrays[name] = fixed[name]
    # Complete selection before the first HERA prediction.
    for tag in ("pl", "bt10", "bt3"):
        if repeat:
            continue
        c = like.components(arrays[tag])
        good = (-2 * c["lf"] <= 51) & (-2 * c["tau_term"] <= 4) & (c["xhi59"] <= 0.16)
        distinct = np.unique(arrays[tag], axis=0, return_index=True)[1]
        pool = distinct[good[distinct]]
        arrays[tag + "_pass"] = good
        arrays[tag + "_diagnostics"] = np.column_stack(
            [c[k] for k in ("lf", "tau", "xhi59", "tau_term", "xhi_term")]
        )
        arrays[tag + "_selected"] = rng.choice(pool, min(2, len(pool)), replace=False)
    pred = like.model.predict_ps_and_sig(arrays["D0"])[0]
    for tag in ("pl", "bt10", "bt3"):
        for i, idx in enumerate(arrays[tag + "_selected"]):
            key = f"D1_{tag}_{i}"
            mock = (
                arrays[key + "_mock"] if repeat else like.model.predict_ps_and_sig(arrays[tag][idx])[0][0]
            )
            arrays[key + "_mock"] = mock

            def ps_score(p):
                quad, norm = gaussian_terms(p, mock, r["sigma_obs"], like.model.oof_bin_floor)
                return quad + norm

            def evaluate(v):
                ps = like.model.predict_ps_and_sig(physical(v))[0]
                return np.column_stack((aux(v), ps_score(ps)))

            trace[key] = []
            v, post = bridge(
                rng, u.copy(), np.column_stack((scores, ps_score(pred))), evaluate, 3, trace[key]
            )
            arrays[key], arrays[key + "_scores"] = physical(v), post
            print(key, idx, len(trace[key]), trace[key][-1], flush=True)
    arrays["trace_json"] = json.dumps(trace, allow_nan=False)
    arrays["seed"] = seed
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, default=INPUTS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument(
        "--repeat", type=Path, help="Reuse frozen injections and mocks with an independent posterior seed"
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(Likelihood(args.inputs, pl_width=0), args.n, args.seed, args.out, args.repeat)
