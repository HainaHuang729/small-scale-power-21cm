"""Summarize fresh ordered runs, keeping sampler precision distinct from recovery."""
import argparse
import json
from pathlib import Path

import numpy as np

from chain_diagnostics import BATCHES, ess, rank_normal, split_rhat, prior_errors
from compute_10d_dual_prior import PARAM_NAMES, log10_pk_ratio, weighted_quantiles
from pl_limit import NS
from products import INPUTS, sha, write_json
from resample import MATCHED, HORIZON

K = np.array([20.0, 30.0])
PRIORS = ("log", "linear")
QUANTILES = (0.025, 0.5, 0.975)


def iat(x, walkers=False):
    """Original 5-tau window. Average walker autocorrelations within each ensemble."""
    n = len(x)
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x - x.mean(axis=0), n=size, axis=0)
    ac = np.fft.irfft(abs(f) ** 2, n=size, axis=0)[:n]
    if (ac[0] <= 0).any():
        raise ValueError("Constant trajectory")
    ac /= ac[0]
    if walkers:
        ac = ac.mean(2)
    tau = 2 * ac.cumsum(0) - 1
    hit = np.arange(n)[:, None] >= 5 * tau
    ix = np.where(hit.any(0), hit.argmax(0), n - 1)
    return np.maximum(1.0, tau[ix, np.arange(tau.shape[1])])


def mixing(x):
    if x.ndim != 4 or x.shape[1] != 2 or x.shape[-1] != 10 or len(x) % BATCHES or not np.isfinite(x).all():
        raise ValueError("Invalid ordered ensemble")
    summary = {}
    for i, key in enumerate(PARAM_NAMES):
        v = x[..., i]
        m = v.mean(2)
        r, f = split_rhat(m)
        a = iat(m)
        w = iat(v, True)
        bulk = ess(rank_normal(v))[0]
        tails = [ess((v <= q).astype(float))[0] for q in np.quantile(v, [0.05, 0.95])]
        summary[key] = dict(
            rhat=r,
            folded=f,
            ensemble_iat=a.tolist(),
            walker_iat=w.tolist(),
            bulk_ess=bulk,
            tail_ess=min(tails) if all(tails) else None,
        )
    highest = max(max(d["rhat"], d["folded"]) for d in summary.values())
    le = len(x) / max(max(d["ensemble_iat"]) for d in summary.values())
    lw = len(x) / max(max(d["walker_iat"]) for d in summary.values())
    return dict(
        max_rhat=highest,
        min_length_over_ensemble_iat=le,
        min_length_over_walker_iat=lw,
        passed=bool(highest <= 1.01 and le > 50 and lw > 50),
        parameters=summary,
    )


def truth(key):
    if key == "D0":
        return None
    if key in MATCHED:
        _, tag, index = key.split("_")
        with np.load(INPUTS / "pilot.npz") as a:
            x = a[tag][a[tag + "_selected"][int(index)]]
    else:
        with np.load(INPUTS / ("p0_controls.npz" if key in HORIZON else "ref_bundle_v3.npz")) as f:
            x = f["truth_" + key]
    return log10_pk_ratio(K, x[8:9], x[9:10])[0]


def projected(x, prior, value):
    kp, ms = x.reshape(-1, 10)[:, 8:].T
    w = kp if prior == "linear" else np.ones_like(kp)
    spectra = log10_pk_ratio(K, kp, ms)
    q = np.array([weighted_quantiles(v, w, QUANTILES) for v in spectra.T])
    return dict(
        pblue=float(np.average(ms > NS, weights=w)),
        quantiles=q.tolist(),
        contains=None if value is None else ((q[:, 0] <= value) & (q[:, 2] >= value)).tolist(),
        nonblue=int((ms <= NS).sum()),
        weight_ess=float(w.sum() ** 2 / (w @ w)),
    )


def agreement(results):
    dp = float(np.ptp([d["pblue"] for d in results]))
    dq = float(np.ptp([d["quantiles"] for d in results], axis=0).max())
    return dict(probability_gap=dp, maximum_quantile_gap_dex=dq, passed=dp <= 0.03 and dq <= 0.1)


def evaluate(path):
    key = path.stem
    value = truth(key)
    with np.load(path) as f, np.load(INPUTS / "ref_bundle_v3.npz") as r:
        x = f["chain"]
        if (
            str(f["key"]) != key
            or len(x) * int(f["thin"]) != int(f["step"])
            or np.any((x < r["lo"]) | (x > r["hi"]))
            or f["logp"].shape != x.shape[:-1]
            or not np.isfinite(f["logp"]).all()
            or len(set(f["initial_seeds"])) != 2
        ):
            raise ValueError("Corrupt run")
        report = {
            k: f[k].tolist()
            for k in (
                "warmup",
                "step",
                "thin",
                "seed",
                "initial_seeds",
                "initial_sha256",
                "width",
                "fast_error",
                "acceptance",
                "betas",
                "swaps",
                "rho",
                "proposal_sha256",
            )
            if k in f
        }
    report.update(
        sha256=sha(path),
        shape=list(x.shape),
        mixing=mixing(x),
        truth=value.tolist() if value is not None else None,
    )
    for prior in PRIORS:
        by_group = [projected(g, prior, value) for g in x.transpose(1, 0, 2, 3)]
        w = x[..., 8] if prior == "linear" else np.ones(x.shape[:-1])
        precision = prior_errors(x, w)
        precision.pop("quantile_mcse")
        precision.pop("quantile_probabilities")
        report[prior] = dict(
            ensembles=by_group,
            combined=projected(x, prior, value),
            agreement=agreement(by_group),
            precision=precision,
        )
    report["sampling_pass"] = report["mixing"]["passed"] and all(
        report[p]["agreement"]["passed"] for p in PRIORS
    )
    report["odds_precision_pass"] = report["sampling_pass"] and all(
        report[p]["precision"]["tail_precision_pass"] for p in PRIORS
    )
    return report


def summarize_smc(path):
    with np.load(path) as f:
        x = f["x"]
        value = truth(path.stem)
        out = dict(
            sha256=sha(path),
            n=len(x),
            seed=int(f["seed"]),
            sweeps=int(f["sweeps"]),
            width=float(f["width"]),
            parent=str(f["parent"]),
            trace=json.loads(str(f["trace"])),
        )
    for prior in PRIORS:
        out[prior] = projected(x, prior, value)
    return out


def line(key, r):
    d = r["mixing"]
    print(
        key,
        r["sampling_pass"],
        "R",
        round(d["max_rhat"], 5),
        "IAT ratios",
        round(d["min_length_over_ensemble_iat"], 1),
        round(d["min_length_over_walker_iat"], 1),
        "P",
        round(r["log"]["combined"]["pblue"], 4),
        "gaps",
        *[
            np.round(
                [r[p]["agreement"][k] for k in ("probability_gap", "maximum_quantile_gap_dex")], 4
            ).tolist()
            for p in PRIORS
        ],
        "odds",
        r["odds_precision_pass"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = {}
    for file in args.files:
        row = evaluate(file)
        name = file.parent.name + "/" + file.stem
        line(name, row)
        summary[name] = row
    if args.out:
        write_json(args.out, summary)
