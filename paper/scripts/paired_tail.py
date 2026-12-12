"""Close the BT3 evidence loop by scoring both models on each other's conditional draws."""
import argparse
from pathlib import Path
import numpy as np

from pl_limit import NS, WIDTH
from products import sha, write_json
from resample import setup, Target
from tail_results import bar, error, logmean


def score_cross(root, device):
    models = [Target(setup(device, w), "bt3") for w in (0.0, WIDTH)]
    out = {}
    for name in ("oldfull", "brfull", "oldtail", "dense_tail"):
        path = root / name / "bt3.npz"
        with np.load(path) as f:
            x = f["chain"]
            if float(f["width"]) != (0 if name.startswith("old") else WIDTH):
                raise ValueError("Model mismatch")
        flat = x.reshape(-1, 10)
        delta = np.zeros(len(flat))
        ids = np.flatnonzero(abs(flat[:, 9] - NS) < WIDTH)
        for i in range(0, len(ids), 512):
            idx = ids[i : i + 512]
            old, new = [m.scores(m.unit(flat[idx]))[:, 1:].sum(1) for m in models]
            delta[idx] = new - old
        out[name] = (delta.reshape(x.shape[:-1]), x[..., 8], sha(path))
        print(name, len(ids), flush=True)
    return out


def ratio(data, base, other, linear):
    d1, k1, _ = data[other]
    d0, k0, _ = data[base]
    # Every unrestricted cold draw is outside the correction window in
    # these runs. Test this explicitly instead of assuming it for new runs.
    power = np.stack(
        [d1.transpose(0, 2, 1).reshape(len(d1), -1), d0.transpose(0, 2, 1).reshape(len(d0), -1)], axis=1
    )
    z, y, overlap = bar(np.array([1.0, 0.0]), power)
    if linear:
        b, db = logmean(k1.reshape(len(k1), -1))
        a, da = logmean(k0.reshape(len(k0), -1))
        z += b - a
        y += db - da
    return z, y, overlap[0]


def compare(data):
    r = dict(sources={name: entry[2] for name, entry in data.items()})
    for p in ("linear", "log"):
        z0, y0, o0 = ratio(data, "oldfull", "brfull", p == "linear")
        z1, y1, o1 = ratio(data, "oldtail", "dense_tail", p == "linear")
        r[p] = dict(
            tail_log_ratio=z1,
            full_log_ratio=z0,
            log_probability_shift=z1 - z0,
            mcse=float(np.hypot(error(y1), error(y0))),
            overlap=[o0, o1],
        )
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    a = p.parse_args()
    receipt = compare(score_cross(a.root, a.device))
    print(receipt, flush=True)
    write_json(a.out, receipt)
