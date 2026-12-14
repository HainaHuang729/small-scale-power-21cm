"""Reduce the original native pairs and ordered-chain checkpoints for portable replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from compute_10d_dual_prior import SPECS
from products import INPUTS, checked, sha, write_json


def native_pair_member(path, theta, seeds, ref):
    with np.load(path) as f:
        z, p = f["lc_z"].astype(float), f["lc_ps"].astype(float)
        cz, cx = f["coeval_z"].astype(float), f["coeval_xH"].astype(float)
        seed = int(f["seed"])
        if (
            not np.allclose(f["theta"], theta)
            or seed not in seeds
            or not np.allclose(f["ps_k"], ref["k32"])
            or not np.all(np.diff(z) > 0)
        ):
            raise ValueError(f"Native manifest mismatch at {path}")
    grid = np.zeros((32, 32))
    for i in range(32):
        grid[:12, i] = np.interp(ref["z32"][:12], z, p[:, i])
    order = np.argsort(cz)
    cz, cx = cz[order], cx[order]
    if not all(np.isfinite(a).all() for a in (z, p, cz, cx)):
        raise ValueError(f"Non-finite simulation at {path}")
    # Store histories as well as power to allow independent integration.
    hist = np.interp(ref["z32"], cz, cx, left=0.0, right=1.0).clip(0, 1)
    return (
        np.maximum(grid.ravel()[ref["mask_1024"]], 0.0),
        hist,
        np.clip(np.interp(5.9, cz, cx), 0.0, 1.0),
        seed,
    )


def freeze(native, chains, out):
    hashes = json.loads((INPUTS / "chains.json").read_text())["sha256"]
    checked(chains, {name: hashes[name] for _, name, *_ in SPECS})
    with np.load(INPUTS / "ref_bundle_v3.npz") as bundle:
        ref = dict(bundle)
    arrays, sources = {}, {}
    for key, name, *_ in SPECS:
        tag = key.split("_")[0]
        with np.load(chains / name) as d:
            if int(d["burnin"]) != 400 * int(d["thin"]):
                raise ValueError("Unexpected burn-in")
            arrays[tag + "_points"] = d["chain"][400::200, :, ::16].reshape(-1, 10)
            arrays[tag + "_logp"] = d["logp"][400::200, :, ::16].ravel()
        base = native if tag == "pl" else native / "chpc_supp_20261209"
        manifest = base / (("pl" if tag == "pl" else "bt") + "_v3_closedloop_manifest.npz")
        sources[str(manifest.relative_to(native))] = sha(manifest)
        with np.load(manifest) as data:
            m = dict(data)
        sel = np.arange(24) if tag == "pl" else np.flatnonzero(m["branch"] == tag + "_v3_12")
        sel = sel[np.lexsort((m["ic_idx"][sel], m["family_id"][sel]))]
        theta = m["theta"][sel].reshape(12, 2, 10)
        if (
            not np.array_equal(theta[:, 0], theta[:, 1])
            or len(np.unique(theta[:, 0], axis=0)) != 12
            or not np.array_equal(m["ic_idx"][sel], np.tile([0, 1], 12))
        ):
            raise ValueError("Incomplete phase pairs")
        members = []
        for j in sel:
            path = base / ("closedloop_tasks" if tag == "pl" else "outputs/A") / f"task_{j:02d}/spectra.npz"
            seeds = [m["seed"][j], *m["fallback_seeds"][j]]
            members.append(native_pair_member(path, m["theta"][j], seeds, ref))
            sources[str(path.relative_to(native))] = sha(path)
        arrays[tag + "_theta"] = theta[:, 0]
        for field, values in zip(("ps", "xhi", "xhi59", "seed"), zip(*members), strict=True):
            v = np.array(values)
            arrays[tag + "_" + field] = v.reshape(12, 2, *v.shape[1:])
        if np.any(np.diff(arrays[tag + "_seed"], axis=1) == 0):
            raise ValueError("Duplicate IC seed")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "replays.npz", **arrays)
    write_json(
        out / "replay_sources.json",
        dict(
            native_sha256=sources,
            chain_sha256={name: hashes[name] for _, name, *_ in SPECS},
            slice="[400::200, :, ::16] in saved step, ensemble, walker order",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("native", "chains", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    freeze(**vars(parser.parse_args()))
