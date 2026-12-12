"""Metropolis updates reversible with respect to a frozen Student mixture.

Fit each proposal to its own discarded replica-exchange run. Training points
are never retained. Both an independent refresh and a latent-precision
autoregression leave q invariant. The Metropolis correction uses log pi/q.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from pl_limit import WIDTH, NS
from products import sha
from resample import Target, TARGETS, setup
from stationary import Captured


def quadratic(x):
    return (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)


class Mixture:
    df = 12.0

    def __init__(self, x, iterations=32):
        n, d = x.shape
        if n < 4096 or d != 10:
            raise ValueError("Expected a frozen training bank of at least 4096 points")
        k = 64
        # Work about the centre to limit roundoff in the quadratic expansion.
        self.center = x.mean(0)
        y = x - self.center
        cells = y[: n // k * k].reshape(1, -1, d)
        for index in (8, 5, 9, 4, 7, 3):
            cells = np.take_along_axis(cells, cells[..., index].argsort(1)[..., None], axis=1)
            cells = cells.reshape(-1, cells.shape[1] // 2, d)
        self.mu = cells.mean(1)
        dev = cells - self.mu[:, None]
        cov = dev.transpose(0, 2, 1) @ dev / cells.shape[1]
        self.w = np.ones(k) / k
        moment = quadratic(y)
        for step in range(iterations + 1):
            # Small diagonal regularization is solely for the proposal.
            self.chol = np.linalg.cholesky(cov + np.eye(d) * 2e-7)
            inv = np.linalg.inv(self.chol)
            precision = inv.transpose(0, 2, 1) @ inv
            self.mat = precision.reshape(k, -1).T.copy()
            self.linear = np.einsum("kij,kj->ki", precision, self.mu).T.copy()
            self.constant = (self.linear.T * self.mu).sum(1)
            self.norm = np.log(self.w) - np.log(np.diagonal(self.chol, axis1=1, axis2=2)).sum(1)
            if step == iterations:
                break
            score = self.norm - 0.5 * self.distance(y, moment)
            resp = np.exp(score - logsumexp(score, axis=1)[:, None])
            count = resp.sum(0)
            if count.min() < 1:
                raise ValueError("Degenerate proposal fit")
            self.w = count / n
            resp /= count
            self.mu = resp.T @ y
            cov = (resp.T @ moment).reshape(k, d, d) - self.mu[:, :, None] * self.mu[:, None, :]

    def distance(self, y, moment):
        return np.maximum(moment @ self.mat - 2 * (y @ self.linear) + self.constant, 0.0)

    def density(self, x):
        y = x - self.center
        dist = self.distance(y, quadratic(y))
        score = self.norm - 0.5 * (self.df + x.shape[1]) * np.log1p(dist / self.df)
        return logsumexp(score, axis=1), score, dist

    def move(self, rng, x, rho):
        n, d = x.shape
        logq, score, dist = self.density(x)
        if rho == 0:
            c = rng.choice(len(self.w), size=n, p=self.w)
            precision = rng.chisquare(self.df, size=n) / self.df
        else:
            # Condition the mixture label and inverse scale on the current state.
            cdf = np.exp(score - logq[:, None]).cumsum(1)
            cdf[:, -1] = 1.0
            c = (rng.random((n, 1)) > cdf).sum(1)
            precision = rng.chisquare(self.df + d, size=n) / (self.df + dist[np.arange(n), c])
        normal = np.einsum("nij,nj->ni", self.chol[c], rng.normal(size=x.shape))
        proposed = (
            rho * x
            + (1 - rho) * (self.center + self.mu[c])
            + normal * np.sqrt((1 - rho**2) / precision)[:, None]
        )
        return proposed, logq - self.density(proposed)[0]


def sample(target, bank, out, seed, walkers=24, warm=960, steps=12000, thin=2, graph=False):
    tic = time.monotonic()
    if steps % thin or (steps // thin) % 24:
        raise ValueError("Use complete time blocks")
    with np.load(bank) as f:
        if str(f["key"]) != target.key or len(set(f["initial_seeds"])) != 2:
            raise ValueError("Expected two independent training populations")
        data = f["chain"].transpose(1, 0, 2, 3).reshape(2, -1, 10)
        ids = f["initial_seeds"]
    rng = np.random.default_rng(seed)
    start = target.unit(data)
    models = [Mixture(x) for x in start]
    u = np.stack([x[rng.choice(len(x), walkers, replace=False)] for x in start])
    flat = u.reshape(-1, 10)
    score = Captured(target, 4 * walkers) if graph else target.scores
    current = score(flat)
    err = float(abs(current - target.scores(flat)).max())
    if not np.isfinite(err) or err > 0.01:
        raise ValueError("Fast score mismatch")
    print(target.key, "fit", round(time.monotonic() - tic, 2), "score error", err, flush=True)
    saved, logp = [], []
    attempted = np.zeros(4)
    accepted = np.zeros(4)
    rho = [0.0, 0.82, 0.96, 0.995]
    for step in range(-warm, steps):
        move = rng.choice(4, p=[0.55, 0.18, 0.17, 0.10])
        pairs = [m.move(rng, x, rho[move]) for m, x in zip(models, u)]
        y = np.concatenate([p[0] for p in pairs])
        correction = np.concatenate([p[1] for p in pairs])
        valid = np.flatnonzero(((y >= 0) & (y <= 1)).all(1))
        if step >= 0:
            attempted[move] += len(current)
        if len(valid):
            new = score(y[valid])
            ratio = (new - current[valid]).sum(1) + correction[valid]
            good = np.log(rng.random(len(valid))) < ratio
            keep = valid[good]
            flat[keep] = y[keep]
            current[keep] = new[good]
            if step >= 0:
                accepted[move] += len(keep)
        if step >= 0 and (step + 1) % thin == 0:
            saved.append(target.physical(u))
            logp.append(current[:, 1:].sum(1).reshape(2, -1))
        if (step + 1) % 2400 == 0:
            print(
                target.key,
                step + 1,
                round(time.monotonic() - tic, 2),
                "acc",
                np.round(accepted / np.maximum(attempted, 1), 3),
                "pblue",
                np.round((np.asarray(saved)[..., 9] > NS).mean((0, 2)), 5) if saved else "warm",
                flush=True,
            )
    np.savez_compressed(
        out,
        chain=saved,
        logp=logp,
        warmup=warm,
        thin=thin,
        step=steps,
        seed=seed,
        initial_sha256=[sha(bank)],
        initial_seeds=ids,
        fast_error=err,
        acceptance=accepted / np.maximum(attempted, 1),
        rho=rho,
        width=target.like.model.pl_width,
        key=target.key,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--keys", nargs="+", choices=TARGETS, required=True)
    parser.add_argument("--width", type=float, default=WIDTH)
    parser.add_argument("--steps", type=int, default=12000)
    args = parser.parse_args()
    like = setup(args.device, args.width)
    args.out.mkdir(exist_ok=True, parents=True)
    for key in args.keys:
        sample(
            Target(like, key),
            args.bank / (key + ".npz"),
            args.out / (key + ".npz"),
            args.seed + TARGETS.index(key),
            steps=args.steps,
            graph=args.device == "cuda",
        )
