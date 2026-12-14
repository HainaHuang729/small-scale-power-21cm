"""Direct thermodynamic bridges for BT3 on full and slope-restricted priors.

The auxiliary (LF27, synthetic optical depth, dark pixel) posterior is the
beta=0 endpoint. No particle from a previous tail calculation is needed.
"""
import argparse
from pathlib import Path

import numpy as np

from pl_limit import NS, WIDTH
from resample import Target, setup, bridge
from stationary import run


def schedules(dense=False):
    if dense:
        # A phase change in the restricted arm gave only 14% swaps
        # at the cold end of the pilot geometric ladder.
        return np.array(
            [
                [
                    1,
                    0.96,
                    0.92,
                    0.88,
                    0.84,
                    0.80,
                    0.76,
                    0.71,
                    0.64,
                    0.55,
                    0.44,
                    0.32,
                    0.21,
                    0.125,
                    0.067,
                    0.03,
                    0.012,
                    0.004,
                    0.0,
                ],
                [
                    1,
                    0.95,
                    0.91,
                    0.87,
                    0.83,
                    0.79,
                    0.75,
                    0.70,
                    0.63,
                    0.53,
                    0.42,
                    0.31,
                    0.20,
                    0.115,
                    0.06,
                    0.026,
                    0.01,
                    0.003,
                    0.0,
                ],
            ]
        )
    # Two independent quadratures. Include the true auxiliary endpoint.
    return np.stack([np.r_[np.geomspace(1, lo, 13), 0.0] for lo in (0.001, 0.0025)])


def generate(out, seed, limit, device, width, steps, dense):
    target = Target(setup(device, width), "bt3")
    target.hi[9] = limit
    target.scale = target.hi - target.lo
    starts = []
    for j in range(2):
        rnd = np.random.default_rng(seed + j)
        u = target.prior(rnd, 768)
        scores = target.scores(u, power=False)
        u, scores, _ = bridge(rnd, target, u, scores, 1, 16)
        scores[:, 2] = target.power_score(u)
        u, scores, trace = bridge(rnd, target, u, scores, 2, 16)
        root = out / str(j)
        root.mkdir(exist_ok=True, parents=True)
        x = target.physical(u)
        print(
            "fresh SMC",
            j,
            len(trace),
            "best",
            scores[:, 1:].sum(1).max(),
            "mean slope",
            x[:, 9].mean(),
            flush=True,
        )
        path = root / "bt3.npz"
        np.savez_compressed(path, x=x, width=width, seed=seed + j)
        starts.append(path)
    run(
        target,
        starts,
        out / "bt3.npz",
        seed + 2,
        walkers=4,
        warm=3600,
        steps=steps,
        thin=5,
        graph=device == "cuda",
        ladders=schedules(dense),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--upper", type=float, required=True, choices=[NS, 2.0, 4.0])
    parser.add_argument("--width", type=float, default=WIDTH)
    parser.add_argument("--steps", type=int, default=24000)
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()
    generate(args.out, args.seed, args.upper, args.device, args.width, args.steps, args.dense)
