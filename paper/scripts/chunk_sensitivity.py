"""Reweight the cold chains at the six native centroids after projection."""
import argparse
import json
from pathlib import Path

import numpy as np

from chunk_pair import ChunkPair
from forecast import gaussian_terms
from noise_release import FITS, PAIRS, classify, estimate, gates, keys
from noise_reweight import reduction
from p0_results import PRIORS, truth
from products import INPUTS, sha, write_json
from resample import setup


def increments(like, pair, chain, mock, original):
    """Replay both the residual term and the prediction-dependent determinant."""
    flat = chain.reshape(-1, 10)
    logp = np.empty((len(flat), 2))
    sigma = like.ref["sigma_obs"]
    floor = like.model.oof_bin_floor
    for start in range(0, len(flat), 512):
        ii = slice(start, start + 512)
        p = like.model.predict_ps_and_sig(flat[ii])[0]
        for j, pred in enumerate((p, pair.apply(p, "nearest"))):
            logp[ii, j] = sum(gaussian_terms(pred, mock, sigma, floor))
    drift = float(np.abs(logp[:, 0] - original.ravel()).max())
    if drift > 0.01 or not np.isfinite(logp).all():
        raise ValueError(f"Power replay drift {drift}")
    return (logp[:, 1] - logp[:, 0]).reshape(original.shape), drift


def sensitivity(root, device):
    like = setup(device)
    pair = ChunkPair(like.ref)
    manifest = json.loads(FITS.read_text())
    if manifest["pairs"] != sha(PAIRS):
        raise ValueError("Native pairs changed")
    with np.load(PAIRS) as f:
        mocks = f["ps"].mean(1)
    result = dict(fits=sha(FITS), geometry=sha(INPUTS / "native_sources.json"), targets={})
    for i, key in enumerate(keys()):
        versions = manifest["targets"][key]
        group = "restart" if "restart" in versions else "centroids"
        receipt = versions[group]
        path = root / group / (key + ".npz")
        if sha(path) != receipt["sha256"] or not receipt["sampling_pass"]:
            raise ValueError("Unverified centroid")
        with np.load(path) as f:
            np.testing.assert_allclose(f["mock"], mocks[i], rtol=0, atol=1e-10)
            chain = f["chain"]
            delta, drift = increments(like, pair, chain, f["mock"], f["power"][:, :, 0])
        x = chain.transpose(1, 0, 2, 3).reshape(2, -1, 10)
        delta = delta.transpose(1, 0, 2).reshape(2, -1)
        logw = np.stack((np.zeros_like(delta), delta), axis=1)
        report = result["targets"][key] = dict(
            folder=group,
            sha256=sha(path),
            replay_drift=drift,
            delta_extrema=[float(delta.min()), float(delta.max())],
        )
        for prior in PRIORS:
            vals, mcse = reduction(x, logw + (np.log(x[:, None, :, 8]) if prior == "linear" else 0))
            r = report[prior] = {}
            for j, arm in enumerate(("original", "nearest")):
                rows = vals[:, j]
                groups = [estimate(row) for row in rows]
                check = gates(rows)
                r[arm] = dict(
                    **check,
                    groups=groups,
                    mcse_blue=float(mcse[j]),
                    flags=classify(groups, truth(key), check["passed"]),
                )
            r["change_blue"] = float(vals[2, 1, 0] - vals[2, 0, 0])
            r["max_change_dex"] = float(abs(vals[2, 1, 1:7] - vals[2, 0, 1:7]).max())
            print(key, prior, r["change_blue"], r["max_change_dex"], r["nearest"]["flags"], flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    write_json(a.out, sensitivity(a.root, a.device))
