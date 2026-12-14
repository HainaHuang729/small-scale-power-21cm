"""Independent sequential splitting check of the BT3 nonblue tail.

A level targets the full ten-dimensional posterior restricted to m_s <= c.
Use all coordinates in the mutation. Keep the t_STAR Jacobian and the
determinant. The uniform-pivot probability uses endpoint expectations.
"""
import argparse
from pathlib import Path
import time

import numpy as np

from pl_limit import NS, WIDTH
from products import sha, write_json
from resample import Target, setup, systematic


def split(rng, target, u, prob, sweeps, *, cuts=()):
    if not 0 < prob < 1 or sweeps < 1:
        raise ValueError("Invalid splitting configuration")
    n, d = u.shape
    scores = target.scores(u)
    original = target.physical(u)[:, 8].mean()
    logmass = 0.0
    trace = []
    ancestors = np.arange(n)
    bound = 4.0
    for j in range(120):
        x = target.physical(u)
        # A fixed overlap cut is reached before the rarer event.
        cut = cuts[j] if j < len(cuts) else max(NS, float(np.quantile(x[:, 9], prob)))
        if cut < 2.0 < bound:
            cut = 2.0
        if not NS <= cut < bound:
            raise ValueError("Splitting stalled")
        live = x[:, 9] <= cut
        if live.sum() < d + 2:
            raise ValueError("Insufficient overlap at slope cut")
        logmass += np.log(live.mean())
        selected = systematic(rng, live / live.sum())
        u, scores, ancestors = u[selected], scores[selected], ancestors[selected]
        chol = np.linalg.cholesky(np.cov(u.T) + np.eye(d) * 1e-9)
        donors = u.copy()
        accepted = 0
        for step in range(sweeps):
            delta = rng.normal(size=u.shape) @ chol.T
            if step % 2:
                a, b = rng.integers(n, size=(2, n))
                delta = (donors[a] - donors[b]) / np.sqrt(2) + 0.05 * delta
            scale = rng.choice([0.45, 1.0, 1.65, 2.38], size=(n, 1))
            y = u + scale * delta / np.sqrt(d)
            ok = np.flatnonzero(
                ((y >= 0) & (y <= 1)).all(1) & (target.lo[9] + target.scale[9] * y[:, 9] <= cut)
            )
            if len(ok):
                new = target.scores(y[ok])
                keep = np.log(rng.random(len(ok))) < (new - scores[ok]).sum(1)
                u[ok[keep]], scores[ok[keep]] = y[ok[keep]], new[keep]
                accepted += int(keep.sum())
        kp = target.physical(u)[:, 8]
        trace.append(
            dict(
                cut=cut,
                kept=int(live.sum()),
                acceptance=accepted / (sweeps * n),
                ancestors=len(np.unique(ancestors)),
                unique=len(np.unique(u, axis=0)),
                mean_kp=float(kp.mean()),
                best_lnL=float(scores[:, 1:].sum(1).max()),
                log_p=float(logmass),
                linear_log_p=float(logmass + np.log(kp.mean() / original)),
            )
        )
        bound = cut
        if bound == NS:
            return trace, target.physical(u), scores
    raise RuntimeError("Unfinished split")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--start", required=True, type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--sweeps", type=int, default=40)
    p.add_argument("--width", type=float, default=WIDTH)
    a = p.parse_args()
    t = Target(setup(a.device, a.width), "bt3")
    with np.load(a.start) as f:
        if float(f["width"]) != a.width or a.start.stem != "bt3":
            raise ValueError("Mismatched base distribution")
        x = f["x"]
    tic = time.monotonic()
    trace, tail, scores = split(np.random.default_rng(a.seed), t, t.unit(x), a.fraction, a.sweeps)
    write_json(
        a.out.with_suffix(".json"),
        dict(
            seed=a.seed,
            base=sha(a.start),
            width=a.width,
            n=len(x),
            fraction=a.fraction,
            sweeps=a.sweeps,
            trace=trace,
        ),
    )
    np.savez_compressed(a.out.with_suffix(".npz"), x=tail, scores=scores)
    print("BT3", time.monotonic() - tic, len(trace), trace[-1], flush=True)
