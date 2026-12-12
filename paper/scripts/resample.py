"""Fresh, matched SMC for frozen D0 and D1 inputs, without selecting on HERA."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from forecast import Likelihood, gaussian_terms
from p0_controls import HORIZON, SOURCE, attach_horizon
from pl_limit import NS, WIDTH
from products import INPUTS, sha

MATCHED = ("D0", "D1_pl_1", "D1_bt10_0", "D1_pl_0", "D1_bt10_1", "D1_bt3_0", "D1_bt3_1")
TARGETS = MATCHED + HORIZON + ("bt3",)


class Target:
    """Unit cube in log(t_STAR), log(k_p) and the eight native coordinates."""

    def __init__(self, like, key):
        self.like = like
        self.key = key
        r = like.ref
        self.lo, self.hi = r["lo"].copy(), r["hi"].copy()
        for a in (self.lo, self.hi):
            a[[5, 8]] = np.log10(a[[5, 8]])
        self.scale = self.hi - self.lo
        self.historical = key not in MATCHED
        if self.historical:
            if key in HORIZON:
                with np.load(INPUTS / SOURCE) as f:
                    attach_horizon(like, f)
            self.mock = r["ref_" + key]
        elif key != "D0":
            with np.load(INPUTS / "pilot.npz") as a, np.load(INPUTS / "pilot_repeat.npz") as b:
                self.mock = a[key + "_mock"]
                np.testing.assert_array_equal(self.mock, b[key + "_mock"])
        else:
            self.mock = None

    def physical(self, u):
        x = self.lo + u * self.scale
        x[..., [5, 8]] = 10 ** x[..., [5, 8]]
        return x

    def unit(self, x):
        y = x.copy()
        y[..., [5, 8]] = np.log10(y[..., [5, 8]])
        return (y - self.lo) / self.scale

    def prior(self, rng, n):
        u = rng.random((n, 10))
        u[:, 5] = (np.log10(rng.uniform(0.01, 1, n)) - self.lo[5]) / self.scale[5]
        return u

    def scores(self, u, *, power=True):
        """Jacobian, auxiliary log likelihood and normalized power log likelihood."""
        x = self.physical(u)
        like = self.like
        if self.historical and power:
            c = like.components(x, benchmark=self.key)
        elif self.historical:
            r = like.ref
            tau, xhi = like.model.predict_tau_and_xhi59(x, r["z32"])
            c = dict(
                lf=like.park.loglike_batch(x),
                tau_term=-0.5 * ((tau - r["tau_" + self.key]) / 0.007) ** 2,
                xhi_term=-0.5 * (np.maximum(xhi - 0.06, 0) / 0.05) ** 2,
            )
        else:
            c = like.components(x, mock=self.mock if power else None)
        ll = c["lf"] + c["tau_term"] + c["xhi_term"]
        return np.column_stack(
            (np.log(x[:, 5]), ll, c.get("quadratic", 0) + c.get("log_normalization", np.zeros_like(ll)))
        )

    def power_score(self, u):
        ps = self.like.model.predict_ps_and_sig(self.physical(u))[0]
        return sum(gaussian_terms(ps, self.mock, self.like.ref["sigma_obs"], self.like.model.oof_bin_floor))


def systematic(rng, w):
    cdf = w.cumsum()
    cdf[-1] = 1.0
    return rng.permutation(np.searchsorted(cdf, (np.arange(len(w)) + rng.random()) / len(w)))


def bridge(rng, target, u, scores, stage, sweeps):
    """Temper one term. Resample, then mix using symmetric covariances and paired differences."""
    n, d = u.shape
    ancestor = np.arange(n)
    beta = 0.0
    trace = []
    for _ in range(100):
        ll = scores[:, stage]
        if not np.isfinite(ll).any():
            raise ValueError("All particles outside the likelihood support")
        low, high = beta, 1.0
        for i in range(35):
            mid = high if i == 0 else (high + low) / 2
            w = softmax((mid - beta) * ll)
            if 1 / (w @ w) >= 0.65 * n:
                low = mid
                if low == 1.0:
                    break
            else:
                high = mid
        if low <= beta:
            raise ValueError("No overlap")
        w = softmax((low - beta) * ll)
        beta = low
        idx = systematic(rng, w)
        ancestor = ancestor[idx]
        u, scores = u[idx], scores[idx]
        chol = np.linalg.cholesky(np.cov(u.T) + 1e-8 * np.eye(d))
        # Freeze the donor population within each level. Each ordered pair
        # is as probable as the reverse, including blocked updates.
        donors = u.copy()
        accepted = 0
        for step in range(sweeps):
            delta = rng.normal(size=u.shape) @ chol.T
            if step % 2:
                a, b = rng.integers(0, n, (2, n))
                delta = (donors[a] - donors[b]) / np.sqrt(2) + 0.05 * delta
            sizes = rng.choice([0.36, 0.85, 1.5, 2.38], size=(n, 1))
            if step % 4 == 3:
                block = rng.choice([0, 1, 2], size=n)
                mask = np.array(
                    [
                        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
                    ],
                    bool,
                )[block]
                delta *= mask * np.sqrt(d / mask.sum(axis=1))[:, None]
            prop = u + delta * sizes / np.sqrt(d)
            valid = np.flatnonzero(((prop >= 0) & (prop <= 1)).all(1))
            if not len(valid):
                continue
            new = target.scores(prop[valid], power=stage == 2)
            diff = new - scores[valid]
            keep = np.log(rng.random(len(valid))) < diff[:, :stage].sum(1) + beta * diff[:, stage]
            u[valid[keep]], scores[valid[keep]] = prop[valid[keep]], new[keep]
            accepted += int(keep.sum())
        trace.append(
            dict(
                beta=beta,
                ess=float(1 / (w @ w)),
                ancestors=len(np.unique(ancestor)),
                acceptance=accepted / (sweeps * n),
                distinct=len(np.unique(u, axis=0)),
                pblue=float(np.mean(target.physical(u)[:, 9] > NS)),
            )
        )
        if beta == 1:
            return u, scores, trace
    raise RuntimeError("SMC did not finish")


def smc(like, key, n, sweeps, seed, directory):
    tic = time.monotonic()
    rng = np.random.default_rng(np.random.SeedSequence([seed, TARGETS.index(key)]))
    target = Target(like, key)
    if key in MATCHED[1:]:
        path = directory / "D0.npz"
        with np.load(path) as f:
            if (int(f["seed"]), int(f["sweeps"]), len(f["x"]), float(f["width"])) != (
                seed,
                sweeps,
                n,
                like.model.pl_width,
            ):
                raise ValueError("Mismatched D0 population")
            u = target.unit(f["x"])
            scores = f["scores"]
        parent = sha(path)
        trace = {}
    else:
        parent = None
        u = target.prior(rng, n)
        scores = target.scores(u, power=False)
        u, scores, aux = bridge(rng, target, u, scores, 1, sweeps)
        trace = {"aux": aux}
    if target.mock is not None:
        scores[:, 2] = target.power_score(u)
        u, scores, trace["power"] = bridge(rng, target, u, scores, 2, sweeps)
    x = target.physical(u)
    np.savez_compressed(
        directory / (key + ".npz"),
        x=x,
        scores=scores,
        seed=seed,
        sweeps=sweeps,
        width=like.model.pl_width,
        parent=parent or "",
        trace=json.dumps(trace, allow_nan=False),
    )
    print(key, round(time.monotonic() - tic, 2), [(k, len(v), v[-1]) for k, v in trace.items()], flush=True)


def setup(device, width=WIDTH):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        print(torch.cuda.get_device_name(), torch.__version__, np.__version__, flush=True)
    return Likelihood(device=device, pl_width=width)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--keys", nargs="+", choices=TARGETS, default=MATCHED)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--sweeps", type=int, default=24)
    p.add_argument("--width", type=float, default=WIDTH)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    like = setup(args.device, args.width)
    for key in args.keys:
        smc(like, key, args.n, args.sweeps, args.seed, args.out)
