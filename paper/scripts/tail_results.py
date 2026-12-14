"""Bennett normalizing-constant ratios, preserving simultaneous temperature blocks."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from pl_limit import NS
from products import sha, write_json
from p0_results import mixing


def bar(beta, power):
    """Descending ladder. One influence value per retained step, all walkers."""
    if (
        not np.isfinite(power).all()
        or power.ndim != 3
        or power.shape[1] != len(beta)
        or beta[0] != 1
        or beta[-1] != 0
        or not np.all(np.diff(beta) < 0)
    ):
        raise ValueError("Incomplete thermodynamic path")
    logz = 0.0
    influence = np.zeros(len(power))
    overlap = []
    for j, db in enumerate(-np.diff(beta)):
        high, low = db * power[:, j], db * power[:, j + 1]

        def balance(r):
            return expit(low - r).mean() - expit(r - high).mean()

        r = brentq(balance, min(high.min(), low.min()) - 5, max(high.max(), low.max()) + 5)
        a, b = expit(low - r), expit(r - high)
        deriv = np.mean(a * (1 - a) + b * (1 - b))
        if deriv < 1e-6:
            raise ValueError("Temperature gap without overlap")
        logz += r
        overlap.append(float(a.mean()))
        influence += (a - b).mean(1) / deriv
    return float(logz), influence, overlap


def logmean(x):
    mean = x.mean()
    if mean <= 0:
        raise ValueError("Event absent at auxiliary endpoint")
    return float(np.log(mean)), x.mean(1) / mean - 1


def error(y):
    if len(y) % 24:
        raise ValueError("Require complete time batches")
    return max(float(y.reshape(k, -1).mean(1).std(ddof=1) / np.sqrt(k)) for k in (12, 24))


def read(path, limit):
    with np.load(path) as f:
        if float(f["upper"]) != limit or str(f["key"]) != "bt3":
            raise ValueError("Wrong restricted prior")
        x = f["chain"]
        ms = f["aux_ms"]
        b = f["betas"]
        power = f["power"]
        if np.any(x[..., 9] > limit) or np.any(ms > limit) or not np.isfinite(x).all():
            raise ValueError("Inconsistent slope cut")
        meta = {
            k: f[k].tolist()
            for k in (
                "seed",
                "initial_seeds",
                "width",
                "upper",
                "step",
                "thin",
                "warmup",
                "betas",
                "fast_error",
                "swaps",
            )
        }
    meta.update(sha256=sha(path), mixing=mixing(x), shape=list(x.shape), ladders=[])
    data = []
    for i in range(2):
        z, res, overlap = bar(b[i], power[:, i])
        kp = x[:, i, :, 8]
        slope = x[:, i, :, 9]
        meta["ladders"].append(
            dict(
                log_z=z,
                mcse=error(res),
                overlap=overlap,
                mean_kp=float(kp.mean()),
                mean_ms=float(slope.mean()),
                n_nonblue=int(np.sum(slope <= NS)),
            )
        )
        data.append((z, res, ms[:, i], kp, slope))
    return meta, data


def compare(base, conditional, limit, linear):
    results = []
    for (z0, y0, aux, kp, slope), (zc, yc, _, kc, _) in zip(base, conditional):
        a, da = logmean(aux <= limit)
        b, db = logmean(kc) if linear else (0.0, 0.0)
        c, dc = logmean(kp) if linear else (0.0, 0.0)
        estimate = a + zc - z0 + b - c
        # Independent runs for the two constraints. Within each run the
        # endpoint means and all BAR equations share the same time blocks.
        se = float(np.hypot(error(da - y0 - dc), error(yc + db)))
        row = dict(log_p=estimate, mcse=se, aux_probability=float(np.exp(a)))
        if limit == 2.0:
            w = kp if linear else np.ones_like(kp)
            direct, dd = logmean(w * (slope <= limit))
            direct -= c
            sd = float(np.hypot(error(da - y0 - dd), error(yc + db)))
            row.update(
                direct=float(np.exp(direct)),
                bridge=float(np.exp(estimate)),
                difference_mcse=sd,
                overlap_pass=bool(abs(direct - estimate) <= 3 * sd),
            )
        results.append(row)
    z = np.array([r["log_p"] for r in results])
    se = np.array([r["mcse"] for r in results])
    agree = bool(np.ptp(z) <= 3 * np.linalg.norm(se))
    # Do not gain artificial precision from only two ladders.
    pooled_se = max(float(np.linalg.norm(se) / 2), float(np.ptp(z) / 2))
    return dict(
        ladders=results,
        log_p=float(z.mean()),
        combined_mcse=pooled_se,
        schedules_agree=agree,
        pass_precision=bool(agree and se.max() <= 0.2 and pooled_se <= 0.2),
        overlap_pass=all(r["overlap_pass"] for r in results) if limit == 2.0 else None,
    )


def report(root, prefix, tail=None):
    arms = {}
    data = {}
    for name, cut in [("full", 4.0), ("mid", 2.0), ("tail", NS)]:
        arms[name], data[name] = read(
            root / (tail if tail and name == "tail" else prefix + name) / "bt3.npz", cut
        )
    if len({a["width"] for a in arms.values()}) != 1 or len({a["seed"] for a in arms.values()}) != 3:
        raise ValueError("Require matched models and independent seeds")
    out = dict(arms=arms)
    for prior in ("log", "linear"):
        out[prior] = {
            k: compare(data["full"], data[k], c, prior == "linear") for k, c in [("mid", 2.0), ("tail", NS)]
        }
    out["bridge_pass"] = all(
        out[k]["mid"]["overlap_pass"] and out[k]["tail"]["pass_precision"] for k in ("log", "linear")
    )
    out["chain_pass"] = all(v["mixing"]["passed"] for v in arms.values())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prefix", default="br")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tail", help="Separate directory for the dense restricted ladder")
    args = p.parse_args()
    result = report(args.root, args.prefix, args.tail)
    for name, a in result["arms"].items():
        m = a["mixing"]
        print(name, m["max_rhat"], m["min_length_over_ensemble_iat"], m["passed"])
    print(result["log"], result["linear"])
    write_json(args.out, result)
