"""Rebuild portable PL controls and two independent horizon targets, then validate."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from forecast import Likelihood, optical_depth
from freeze_replays import native_pair_member
from pl_limit import NS, WIDTH
from products import INPUTS, OUTPUT, checked, sha, write_json

HORIZON = ("rt_5_0p5", "bt_20_3p0")
SOURCE = "p0_controls.npz"


def freeze(chains, spectra):
    hashes = json.loads((INPUTS / "chains.json").read_text())["sha256"]
    names = ["chain_mf10d_pl_v3_norm.npz"] + [f"chain_horizon_{k}_v3_norm.npz" for k in HORIZON]
    checked(chains, {k: hashes[k] for k in names})
    with np.load(INPUTS / "ref_bundle_v3.npz") as f:
        ref = dict(f)
    with np.load(chains / names[0]) as f:
        x = f["chain"][int(f["burnin"]) // int(f["thin"]) :].reshape(-1, 10)
    eligible = np.unique(x[abs(x[:, 9] - NS) < 0.002], axis=0)
    draws = np.random.default_rng(20261212).choice(len(eligible), 128, replace=False)
    data = dict(controls=eligible[draws], indices=draws, eligible=len(eligible))
    for tag, name in zip(HORIZON, names[1:]):
        with np.load(chains / name) as f:
            truth = f["truth_th10"]
            data["truth_" + tag] = truth
            data["points_" + tag] = f["chain"][400::200, :, ::16].reshape(-1, 10)
            data["logp_" + tag] = f["logp"][400::200, :, ::16].ravel()
            data["metadata_" + tag] = [int(f[k]) for k in ("step", "burnin", "thin")]
        for i in (0, 1):
            path = spectra / (tag + "_ic" + str(i)) / "spectra.npz"
            ps, hist, _, seed = native_pair_member(path, truth, [2026120941 + i], ref)
            data[f"{tag}_{i}_sha256"] = sha(path)
            data[f"{tag}_{i}_seed"] = seed
            data[f"{tag}_{i}_ps"] = ps
            data[f"{tag}_{i}_hist"] = hist
    np.savez_compressed(INPUTS / SOURCE, **data)


def attach_horizon(like, f):
    for tag in HORIZON:
        r = like.ref
        r["truth_" + tag] = f["truth_" + tag]
        r["ref_" + tag] = np.mean([f[f"{tag}_{i}_ps"] for i in (0, 1)], axis=0)
        hist = np.stack([f[f"{tag}_{i}_hist"] for i in (0, 1)])
        r["tau_" + tag] = optical_depth(hist, r["z32"]).mean()


def check(like, f, pilot):
    attach_horizon(like, f)
    pivots = np.array([1.0, 3.0, 10.0, 30.0])
    rows = np.repeat(f["controls"], 4, axis=0)
    rows[:, 8] = np.tile(pivots, len(rows) // 4)
    rows[:, 9] = NS
    result = {}
    values = like.components(rows, benchmark="pl")
    for name, v in values.items():
        spread = np.ptp(v.reshape(-1, 4), axis=1)
        result[name] = np.quantile(spread, [0.5, 0.9, 1]).tolist()
    out = {"control_spans_median_p90_max": result, "pl_injections": {}, "archive": {}}
    for i, ix in enumerate(pilot["pl_selected"]):
        x = np.tile(pilot["pl"][ix], (4, 1))
        x[:, 8] = pivots
        mock = pilot[f"D1_pl_{i}_mock"]
        ps, sig = like.model.predict_ps_and_sig(x)
        v = like.components(x, mock=mock)
        out["pl_injections"][str(i)] = dict(
            total=v["total"].tolist(),
            spans={k: float(np.ptp(val)) for k, val in v.items()},
            max_ps_span=float(np.ptp(ps, axis=0).max()),
            max_sigma_span=float(np.ptp(sig, axis=0).max()),
            max_history_span=float(np.ptp(like.model.predict_history(x), axis=0).max()),
            max_mock_delta_at_10=float(abs(ps[2] - mock).max()),
        )
    for tag in HORIZON:
        v = like.components(f["points_" + tag], benchmark=tag)
        d = abs(v["total"] - f["logp_" + tag])
        out["archive"][tag] = dict(
            tau=float(like.ref["tau_" + tag]),
            step_burn_thin=f["metadata_" + tag].tolist(),
            n=len(d),
            max_abs_logL_delta=float(d.max()),
            median_abs_logL_delta=float(np.median(d)),
        )
    from replay import native_replay

    with np.load(INPUTS / "replays.npz") as a:
        out["nearby_native_pl"] = {}
        for tag in ("pl", "bt10", "bt3"):
            mask = abs(a[tag + "_theta"][:, 9] - NS) < WIDTH
            paired = native_replay(like, a, tag)
            out["nearby_native_pl"][tag] = dict(
                affected_families=np.flatnonzero(mask).tolist(),
                joint_delta_at_affected=np.asarray(paired["deltas"]["joint"])[mask].tolist(),
                median_absolute_deviation=paired["joint_median_abs_deviation"],
            )
    return out


def audit():
    torch.set_num_threads(1)
    out = dict(sha256=sha(INPUTS / SOURCE), pivots=[1, 3, 10, 30], slope_half_width=WIDTH)
    with np.load(INPUTS / SOURCE) as f, np.load(INPUTS / "pilot.npz") as pilot:
        out["legacy"] = check(Likelihood(pl_width=0), f, pilot)
        out["projected"] = check(Likelihood(), f, pilot)
    if max(x[-1] for x in out["projected"]["control_spans_median_p90_max"].values()) > 1e-7:
        raise ValueError("PL dependence detected")
    if max(t["max_abs_logL_delta"] for t in out["legacy"]["archive"].values()) > 0.05:
        raise ValueError("Horizon target mismatch")
    write_json(OUTPUT / "qa/p0_controls.json", out)
    print(out["projected"]["control_spans_median_p90_max"]["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path, nargs=2, metavar=("CHAINS", "HORIZON_SPECS"))
    args = p.parse_args()
    if args.freeze:
        freeze(*args.freeze)
    audit()
