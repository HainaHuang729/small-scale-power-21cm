"""Paired evaluations on the same posterior draws. Importance weights are diagnostic."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from p0_results import K, PRIORS, QUANTILES, log10_pk_ratio, weighted_quantiles
from pl_limit import WIDTH, NS
from products import sha, write_json
from resample import MATCHED, Target, setup


def evaluate(root, device):
    models = {w: setup(device, w) for w in (WIDTH, 0.0, WIDTH / 2, 2 * WIDTH)}
    out = {}
    for key in MATCHED:
        path = root / ("pt" if key == "D0" else "ptlong") / (key + ".npz")
        with np.load(path) as f:
            x = f["chain"].reshape(-1, 10)
            if float(f["width"]) != WIDTH:
                raise ValueError("Wrong baseline projection")
        kp, ms = x[:, 8:].T
        inside = np.flatnonzero(abs(ms - NS) < 2 * WIDTH)
        values = log10_pk_ratio(K, kp, ms)
        receipt = dict(sha256=sha(path), n=len(x), n_inside=len(inside), widths={})
        for w, model in models.items():
            t = Target(model, key)
            ll = np.zeros(len(x))
            for i in range(0, len(inside), 512):
                v = inside[i : i + 512]
                ll[v] = t.scores(t.unit(x[v]))[:, 1:].sum(1)
            if w == WIDTH:
                base = ll
            delta = np.where(abs(ms - NS) < max(w, WIDTH), ll - base, 0.0)
            if not np.isfinite(delta).all():
                raise ValueError("Non-finite importance weights")
            row = dict(max_abs_logL_delta=float(np.abs(delta).max()))
            for prior in PRIORS:
                weights = softmax(delta if prior == "log" else delta + np.log(kp))
                row[prior] = dict(
                    weight_ess=float(1 / (weights @ weights)),
                    max_weight=float(weights.max()),
                    pblue=float(weights[ms > NS].sum()),
                    quantiles=[weighted_quantiles(y, weights, QUANTILES) for y in values.T],
                )
            receipt["widths"][str(w)] = row
        out[key] = receipt
        print(key, len(inside), [round(r["log"]["pblue"], 4) for r in receipt["widths"].values()], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write_json(args.out, evaluate(args.root, args.device))
