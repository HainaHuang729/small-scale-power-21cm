#!/usr/bin/env python3
"""Run unified 10D 21-cm-only stationary replica-exchange chains.

Matches the exact prior, PL-projected v4 emulator (WIDTH=0.0875), and
HERA-272 mock vectors of D1_{pl_0, bt10_0, bt10_1, bt3_0}, with UV LF,
Planck tau_e, and McGreer x_HI likelihood terms identically set to zero.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from forecast import gaussian_terms
from p0_results import mixing
from pl_limit import NS, PLBatch, WIDTH
from resample import Target, bridge, setup
from stationary import Proposal, exchange

ALLOWED_KEYS = ("D1_pl_0", "D1_bt10_0", "D1_bt10_1", "D1_bt3_0")


class Only21Target(Target):
    """Same 10D unit cube and mock spectrum, keeping only log(t_*) Jacobian + ln L_21."""

    def scores(self, u, *, power=True):
        x = self.physical(u)
        zeros = np.zeros(len(u), dtype=float)
        if power:
            ps = self.like.model.predict_ps_and_sig(x)[0]
            ll21 = sum(
                gaussian_terms(ps, self.mock, self.like.ref["sigma_obs"], self.like.model.oof_bin_floor)
            )
        else:
            ll21 = zeros
        return np.column_stack((np.log(x[:, 5]), zeros, ll21))


class Captured21Only:
    """CUDA Graph wrapper evaluating only the 8-member power decoder."""

    @torch.inference_mode()
    def __init__(self, target, size):
        self.t = target
        m = target.like.model
        self.buf = torch.zeros((size, 10), device=m.device)

        def forward():
            return m.ps_members(self.buf).flatten(1)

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
        model = target.like.model
        r = target.like.ref
        x = target.physical(u)
        batch = PLBatch(x, model.pl_width)
        if len(batch.x) > len(self.buf):
            return target.scores(u, power=True)
        self.buf[: len(batch.x)].copy_(torch.from_numpy(batch.x.astype("f4")), non_blocking=True)
        self.graph.replay()
        values = self.fields[: len(batch.x)].cpu().numpy()
        arr = values.reshape(-1, 8, 272).astype(float)
        ps = batch.project(arr, 0.0).mean(1)
        power = sum(gaussian_terms(ps, target.mock, r["sigma_obs"], model.oof_bin_floor))
        return np.column_stack((np.log(x[:, 5]), np.zeros(len(u)), power))


def run_21only(
    key: str,
    out_dir: Path,
    *,
    device: str = "cuda",
    seed: int = 6212100,
    walkers: int = 5,
    warm: int = 4800,
    steps: int = 48000,
    thin: int = 10,
    tag: str = "only21",
    use_dense_beta: bool = False,
) -> None:
    if steps % thin or (steps // thin) % 24 or warm < 400:
        raise ValueError("Use complete batches and sufficient warmup")
    out_dir.mkdir(parents=True, exist_ok=True)
    like = setup(device, WIDTH)
    target = Only21Target(like, key)
    idx = ALLOWED_KEYS.index(key)

    # Phase 1: two independent SMC populations from the 10D prior
    starts = []
    init_seeds = []
    for g, (n, sweeps) in enumerate(((1024, 24), (2048, 40))):
        t0 = time.monotonic()
        g_seed = seed + 100 * idx + g
        init_seeds.append(g_seed)
        rng_g = np.random.default_rng(g_seed)
        u0 = target.prior(rng_g, n)
        sc0 = target.scores(u0, power=True)
        u1, _, trace = bridge(rng_g, target, u0, sc0, 2, sweeps)
        starts.append(u1)
        print(
            f"{key} SMC g={g} n={n} done in {time.monotonic()-t0:.1f}s "
            f"levels={len(trace)} pblue={trace[-1]['pblue']:.4f} anc={trace[-1]['ancestors']}",
            flush=True,
        )

    # Phase 2: stationary replica-exchange ensemble
    tic = time.monotonic()
    rng = np.random.default_rng(seed + 100 * idx + 50)
    betas = (
        np.array([1.0, 0.72, 0.48, 0.29, 0.16, 0.08, 0.035, 0.012])
        if use_dense_beta
        else np.geomspace(1.0, 0.006, 8)
    )
    t = len(betas)
    g = len(starts)
    u = np.stack([a[rng.integers(len(a), size=(t, walkers))] for a in starts])
    flat = u.reshape(-1, 10)
    score = Captured21Only(target, 2 * len(flat)) if device == "cuda" else (lambda z: target.scores(z, power=True))
    base = target.scores(flat, power=True)
    current = score(flat)
    err = float(abs(current - base).max())
    if not np.isfinite(err) or err > 0.01:
        raise ValueError(f"Fast scorer drift {err}")
    current = current.reshape(g, t, walkers, 3)

    n_min = min(map(len, starts))
    bank = np.repeat(np.stack([a[:n_min] for a in starts]), t, axis=0)
    kernel = Proposal(bank)
    exponent = np.ones((g, t, walkers, 3))
    exponent[..., 2] = np.broadcast_to(betas, (g, t))[..., None]
    exponent = exponent.reshape(-1, 3)

    history = []
    saved = []
    logp = []
    attempts = np.zeros(4)
    accepted = np.zeros(4)
    swaps = np.zeros(t - 1)
    print(f"{key} stationary start (drift={err:.2e}, walkers={walkers}, warm={warm}, steps={steps})", flush=True)

    for step in range(-warm, steps):
        if step in (-warm // 2, 0):
            bank = np.concatenate(history, axis=1)
            kernel = Proposal(bank)
            history = []
        kind = rng.choice(4, p=[0.32, 0.26, 0.24, 0.18])
        prop, correction = kernel.sample(rng, u.reshape(g * t, walkers, 10), kind)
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
        left, rate = exchange(rng, u, current, betas, step % 2, 2)
        if step < 0:
            if step % 2 == 0:
                history.append(u.reshape(g * t, walkers, 10).copy())
        else:
            swaps[left] += rate
            attempts[kind] += g * t * walkers
            accepted[kind] += len(keep)
            if (step + 1) % thin == 0:
                saved.append(target.physical(u[:, 0]))
                logp.append(current[:, 0, :, 2].copy())
        if (step + 1) % 6000 == 0:
            pb = np.round((np.asarray(saved)[..., 9] > NS).mean((0, 2)), 4) if saved else "warm"
            print(
                f"{key} step {step+1} ({time.monotonic()-tic:.1f}s) "
                f"acc={np.round(accepted/np.maximum(attempts, 1), 3)} pblue={pb}",
                flush=True,
            )

    chain = np.asarray(saved)
    mix = mixing(chain)
    short = key.replace("D1_", "")
    out_path = out_dir / f"{tag}_{short}.npz"
    np.savez_compressed(
        out_path,
        chain=chain,
        logp=np.asarray(logp),
        mock=target.mock,
        warmup=warm,
        thin=thin,
        step=steps,
        seed=seed + 100 * idx,
        initial_seeds=init_seeds,
        betas=betas,
        fast_error=err,
        acceptance=accepted / np.maximum(attempts, 1),
        swaps=swaps * 2 / steps,
        width=WIDTH,
        key=key,
        max_rhat=mix["max_rhat"],
        min_le=mix["min_length_over_ensemble_iat"],
        min_lw=mix["min_length_over_walker_iat"],
        passed=mix["passed"],
    )
    print(
        f"DONE {out_path.name} in {time.monotonic()-tic:.1f}s | "
        f"max_rhat={mix['max_rhat']:.4f} min_le={mix['min_length_over_ensemble_iat']:.1f} "
        f"min_lw={mix['min_length_over_walker_iat']:.1f} passed={mix['passed']} "
        f"swaps={np.round(swaps*2/steps, 3)} "
        f"pblue={np.round((chain[...,9]>NS).mean((0,1,2)), 4)}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=ALLOWED_KEYS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=6212100)
    p.add_argument("--walkers", type=int, default=5)
    p.add_argument("--warm", type=int, default=4800)
    p.add_argument("--steps", type=int, default=48000)
    p.add_argument("--thin", type=int, default=10)
    p.add_argument("--tag", default="only21")
    p.add_argument("--dense-beta", action="store_true")
    a = p.parse_args()
    run_21only(
        a.key,
        a.out,
        device=a.device,
        seed=a.seed,
        walkers=a.walkers,
        warm=a.warm,
        steps=a.steps,
        thin=a.thin,
        tag=a.tag,
        use_dense_beta=a.dense_beta,
    )
