"""Independent replica-exchange ensembles with frozen, full-support proposals.

Only warmup determines proposal covariances. The retained kernel is a mixture
of symmetric differences, small random walks, and Metropolis-corrected
independent Student mixtures. No posterior pooling across temperatures.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import logsumexp

from forecast import gaussian_terms, optical_depth
from pl_limit import NS, PLBatch, WIDTH
from products import sha
from resample import Target, TARGETS, setup


class Captured:
    """Overlap a fixed-shape CUDA forward pass with the released CPU LF.

    Padding does not enter the likelihood. Use the same member projection and
    clipping as the portable evaluator. Check scores before sampling.
    """

    @torch.inference_mode()
    def __init__(self, target, size):
        self.t = target
        m = target.like.model
        self.buf = torch.zeros((size, 10), device=m.device)

        def forward():
            hist = m.history_tensor(self.buf)
            fields = [hist]
            if target.mock is not None:
                fields.append(m.ps_members(self.buf).flatten(1))
            return torch.cat(fields, dim=1)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.fields = forward()

    @torch.inference_mode()
    def __call__(self, u):
        target = self.t
        like = target.like
        model = like.model
        r = like.ref
        x = target.physical(u)
        batch = PLBatch(x, model.pl_width)
        if len(batch.x) > len(self.buf):
            return target.scores(u)
        self.buf[: len(batch.x)].copy_(torch.from_numpy(batch.x.astype("f4")), non_blocking=True)
        self.graph.replay()
        lf = (like.park if target.historical else like.jwst).loglike_batch(x)
        values = self.fields[: len(batch.x)].cpu().numpy()
        hist = batch.project(values[:, :32], 0.0, 1.0)
        tau = optical_depth(hist, r["z32"])
        xhi = hist[:, np.argmin(abs(r["z32"] - 5.9))]
        center = r["tau_" + target.key] if target.historical else 0.0544
        width = 0.007 if target.historical else np.where(tau < center, 0.0081, 0.007)
        ll = lf - 0.5 * ((tau - center) / width) ** 2 - 0.5 * (np.maximum(xhi - 0.06, 0) / 0.05) ** 2
        power = np.zeros(len(u))
        if target.mock is not None:
            arr = values[:, 32:].reshape(-1, 8, 272).astype(float)
            ps = model.power_mean(batch.project(arr, 0.0))
            power = sum(gaussian_terms(ps, target.mock, r["sigma_obs"], model.oof_bin_floor))
        return np.column_stack((np.log(x[:, 5]), ll, power))


class Proposal:
    """One donor bank and equal-weight Student mixture per independent replica."""

    def __init__(self, bank):
        g, n, d = bank.shape
        self.bank = bank
        self.cov = np.linalg.cholesky(np.stack([np.cov(v.T) for v in bank]) + np.eye(d) * 1e-7)
        b = bank[:, : n // 16 * 16].reshape(g, 1, -1, d)
        for j in (8, 5, 9, 7):
            order = b[..., j].argsort(axis=-1)
            b = np.take_along_axis(b, order[..., None], axis=2).reshape(g, -1, b.shape[2] // 2, d)
        self.mu = b.mean(axis=2)
        resid = b - self.mu[:, :, None]
        cov = resid.swapaxes(-1, -2) @ resid / (b.shape[2] - 1)
        self.chol = np.linalg.cholesky(0.9 * cov + np.eye(d) * 1e-7)
        self.inv = np.linalg.inv(self.chol)
        self.norm = -np.log(np.diagonal(self.chol, axis1=-2, axis2=-1)).sum(-1)
        self.df = 12.0

    def logq(self, x):
        diff = x[:, :, None] - self.mu[:, None]
        t = np.einsum("gkij,gmkj->gmki", self.inv, diff)
        return logsumexp(
            self.norm[:, None] - 0.5 * (self.df + x.shape[-1]) * np.log1p((t * t).sum(-1) / self.df), axis=-1
        )

    def sample(self, rng, x, kind):
        g, m, d = x.shape
        a = np.arange(g)[:, None]
        z = rng.normal(size=x.shape)
        if kind == 0:
            idx = rng.integers(self.mu.shape[1], size=(g, m))
            z *= np.sqrt(self.df / rng.chisquare(self.df, size=(g, m, 1)))
            y = self.mu[a, idx] + np.einsum("gmij,gmj->gmi", self.chol[a, idx], z)
            return y, self.logq(x) - self.logq(y)
        if kind == 1:
            i, j = rng.integers(len(self.bank[0]), size=(2, g, m))
            diff = (self.bank[a, i] - self.bank[a, j]) / np.sqrt(2) + 0.0005 * z
        else:
            diff = z @ self.cov.swapaxes(1, 2)
        if kind == 3:
            # Include motions along the f_star/t_star ridge, spectral and heating blocks.
            blocks = np.array([[0, 5], [8, 9], [6, 7], [2, 3], [1, 4], [0, 1]])
            select = blocks[rng.integers(len(blocks), size=(g, m))]
            diff *= np.any(select[..., None] == np.arange(d), axis=2)
            d = 2
        scale = rng.choice([0.35, 0.8, 1.45, 2.38], size=(g, m, 1))
        return x + diff * scale / np.sqrt(d), 0.0


def exchange(rng, states, scores, betas, parity, component):
    """Swap disjoint neighbouring temperatures, permuting partners uniformly."""
    groups, t, m, _ = states.shape
    left = np.arange(parity, t - 1, 2)
    rows = np.arange(groups)[:, None, None]
    lo = left[None, :, None]
    walkers = np.arange(m)[None, None, :]
    partners = rng.random((groups, len(left), m)).argsort(axis=-1)
    a = (rows, lo, walkers)
    b = (rows, lo + 1, partners)
    ladders = np.broadcast_to(betas, (groups, t))
    ratio = (ladders[:, left] - ladders[:, left + 1])[..., None] * (
        scores[b][..., component] - scores[a][..., component]
    )
    accept = np.log(rng.random(ratio.shape)) < ratio
    for arr in (states, scores):
        one, two = arr[a], arr[b]
        arr[a] = np.where(accept[..., None], two, one)
        arr[b] = np.where(accept[..., None], one, two)
    return left, accept.mean(axis=(0, 2))


def run(
    target,
    files,
    out,
    seed,
    *,
    walkers=8,
    steps=12000,
    warm=1600,
    thin=5,
    graph=True,
    ladders=None,
    refresh=None,
    retain=0,
):
    if steps % thin or (steps // thin) % 24 or warm < 400:
        raise ValueError("Use complete batches and sufficient warmup")
    tic = time.monotonic()
    rng = np.random.default_rng(seed)
    component = 1 if target.mock is None else 2
    betas = np.geomspace(1, 0.006, 8)
    if refresh is not None:
        # Resolve narrow cold modes with a fitted independence move while
        # retaining ordinary proposals and swaps to escape low-q regions.
        betas = np.array([1.0, 0.72, 0.48, 0.29, 0.16, 0.08, 0.035, 0.012])
    if ladders is not None:
        betas = np.asarray(ladders)
        if (
            betas.shape[0] != len(files)
            or not (betas[:, 0] == 1).all()
            or not (betas[:, -1] == 0).all()
            or not (np.diff(betas, axis=1) < 0).all()
            or target.mock is None
        ):
            raise ValueError("Invalid evidence ladders")
    t = betas.shape[-1]
    if retain and (ladders is not None or target.mock is None or not 1 <= retain <= t):
        raise ValueError("Temperature replay requires a power target and a single ladder")
    states = []
    starts = []
    ids = []
    for path in files:
        with np.load(path) as f:
            if (
                refresh is None and float(f["width"]) != target.like.model.pl_width
            ) or path.stem != target.key:
                raise ValueError("Initial population is from a different likelihood")
            starts.append(target.unit(f["x"]))
            ids.append(int(f["seed"]))
    if len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("Use distinct independent populations")
    g = len(starts)
    fitted = []
    if refresh is not None:
        from frozen_mixture import Mixture

        with np.load(refresh) as pilot:
            if (
                str(pilot["key"]) != target.key
                or list(pilot["initial_seeds"]) != ids
                or pilot["initial_sha256"].tolist() != [sha(f) for f in files]
            ):
                raise ValueError("Unexpected proposal training bank")
            train = pilot["chain"].transpose(1, 0, 2, 3).reshape(g, -1, 10)
        fitted = [Mixture(target.unit(group)) for group in train]
    u = np.stack([a[rng.integers(len(a), size=(t, walkers))] for a in starts])
    if ((u < 0) | (u > 1)).any():
        raise ValueError("Initial population outside support")
    flat = u.reshape(-1, 10)
    score = Captured(target, 2 * len(flat)) if graph else target.scores
    base = target.scores(flat)
    current = score(flat)
    err = float(abs(current - base).max())
    if not np.isfinite(err) or err > 0.01:
        raise ValueError(f"Fast scorer drift {err}")
    current = current.reshape(g, t, walkers, 3)
    n = min(map(len, starts))
    bank = np.repeat(np.stack([a[:n] for a in starts]), t, axis=0)
    kernel = Proposal(bank)
    exponent = np.ones((g, t, walkers, 3))
    exponent[..., component] = np.broadcast_to(betas, (g, t))[..., None]
    exponent = exponent.reshape(-1, 3)
    history = []
    saved = []
    logp = []
    power, initial_ms = [], []
    attempts = np.zeros(4)
    accepted = np.zeros(4)
    swaps = np.zeros(t - 1)
    print(target.key, "initial logL check", err, "starting", flush=True)
    for step in range(-warm, steps):
        if step in (-warm // 2, 0):
            bank = np.concatenate(history, axis=1)
            kernel = Proposal(bank)
            history = []
        kind = rng.choice(4, p=[0.32, 0.26, 0.24, 0.18])
        prop, correction = kernel.sample(rng, u.reshape(g * t, walkers, 10), kind)
        if fitted and rng.random() < 0.68:
            rho = rng.choice([0.0, 0.85, 0.967], p=[0.65, 0.2, 0.15])
            correction = np.broadcast_to(correction, (g * t, walkers)).copy()
            for index, model in enumerate(fitted):
                rows = slice(index * t, index * t + 2)
                y, c = model.move(rng, u[index, :2].reshape(-1, 10), rho)
                prop[rows], correction[rows] = y.reshape(2, walkers, 10), c.reshape(2, walkers)
        proposal = prop.reshape(-1, 10)
        valid = np.flatnonzero(((proposal >= 0) & (proposal <= 1)).all(1))
        keep = np.empty(0, dtype=int)
        if len(valid):
            new = score(proposal[valid])
            delta = new - current.reshape(-1, 3)[valid]
            ratio = (delta * exponent[valid]).sum(1)
            if np.ndim(correction):
                ratio += correction.ravel()[valid]
            good = np.log(rng.random(len(valid))) < ratio
            keep = valid[good]
            u.reshape(-1, 10)[keep] = proposal[keep]
            current.reshape(-1, 3)[keep] = new[good]
        left, rate = exchange(rng, u, current, betas, step % 2, component)
        if step < 0:
            if step % 2 == 0:
                history.append(u.reshape(g * t, walkers, 10).copy())
        else:
            swaps[left] += rate
            attempts[kind] += g * t * walkers
            accepted[kind] += len(keep)
            if (step + 1) % thin == 0:
                saved.append(target.physical(u[:, 0]))
                logp.append(current[:, 0, :, 1:].sum(-1))
                if retain:
                    states.append(target.physical(u[:, :retain]))
                    power.append(current[:, :retain, :, 2].copy())
                if ladders is not None:
                    power.append(current[..., 2].copy())
                    initial_ms.append(target.physical(u[:, -1])[..., 9])
        if (step + 1) % 2400 == 0:
            print(
                target.key,
                step + 1,
                round(time.monotonic() - tic, 2),
                "seconds",
                "acc",
                np.round(accepted / np.maximum(attempts, 1), 3),
                "pblue",
                np.round((np.asarray(saved)[..., 9] > NS).mean((0, 2)), 4) if saved else "warm",
                flush=True,
            )
    np.savez_compressed(
        out,
        chain=saved,
        **(dict(states=states, power=power, mock=target.mock) if retain else {}),
        **(dict(proposal_sha256=sha(refresh)) if fitted else {}),
        **(dict(power=power, aux_ms=initial_ms, upper=target.hi[9]) if ladders is not None else {}),
        logp=logp,
        warmup=warm,
        thin=thin,
        step=steps,
        seed=seed,
        initial_sha256=[sha(f) for f in files],
        initial_seeds=ids,
        betas=betas,
        fast_error=err,
        acceptance=accepted / np.maximum(attempts, 1),
        swaps=swaps * 2 / steps,
        width=target.like.model.pl_width,
        key=target.key,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--starts", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keys", nargs="+", choices=TARGETS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--warm", type=int, default=1600)
    p.add_argument("--thin", type=int, default=5)
    p.add_argument("--walkers", type=int, default=8)
    p.add_argument("--width", type=float, default=WIDTH)
    p.add_argument("--refresh", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    like = setup(args.device, args.width)
    for key in args.keys:
        run(
            Target(like, key),
            [root / (key + ".npz") for root in args.starts],
            args.out / (key + ".npz"),
            args.seed + TARGETS.index(key),
            walkers=args.walkers,
            steps=args.steps,
            warm=args.warm,
            thin=args.thin,
            graph=args.device == "cuda",
            refresh=args.refresh / (key + ".npz") if args.refresh else None,
        )
