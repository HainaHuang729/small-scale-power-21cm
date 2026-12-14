"""Reduce the targeted phase pairs and replay the normalized likelihood on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from forecast import gaussian_terms, optical_depth
from native_inference import PLAN, pair
from native_worker import PINS
from products import INPUTS, OUTPUT, sha, write_json
from replay import differences
from resample import setup

PAIRS = INPUTS / "native_pairs.npz"
SOURCES = INPUTS / "native_sources.json"


PHASE_PLAN = INPUTS / "phase_plan.json"
EXTRA = INPUTS / "phase_pairs.npz"
PHASE_SOURCES = INPUTS / "phase_sources.json"


def freeze(root, plan=PLAN, pairs=PAIRS, receipts=SOURCES):
    cases = json.loads(plan.read_text())["cases"]
    sources = dict(plan=sha(plan), families={}, files={})
    members = []
    with np.load(INPUTS / "ref_bundle_v3.npz") as r:
        ref = dict(r)
    for i, c in enumerate(cases):
        members.append(pair(root, i, ref, plan))
        source = json.loads((root / f"source_{i:02d}.json").read_text())
        if source["pins"] != PINS:
            raise ValueError("Native source pins changed")
        for k in ("runner", "sources", "pins"):
            if sources.setdefault(k, source[k]) != source[k]:
                raise ValueError("Mixed native backends")
        sources["families"][c["label"]] = {k: source[k] for k in ("job", "device", "shared_objects")}
        for t in (2 * i, 2 * i + 1):
            for name in ("spectra.npz", "report.json"):
                path = root / "tasks" / f"task_{t:03d}" / name
                sources["files"][str(path.relative_to(root))] = sha(path)
            with np.load(root / "tasks" / f"task_{t:03d}" / "spectra.npz") as f:
                z = f["lc_z"].tolist()
                if len(z) != 12 or sources.setdefault("chunk_redshifts", z) != z:
                    raise ValueError("Inconsistent light-cone interpolation grid")
    np.savez_compressed(
        pairs, plan_sha=sha(plan), **{k: np.stack([d[k] for d in members]) for k in members[0]}
    )
    write_json(receipts, sources)


def reion(tau, xhi, center):
    width = 0.007 if center is not None else np.where(tau < 0.0544, 0.0081, 0.007)
    mu = 0.0544 if center is None else center
    return -0.5 * ((tau - mu) / width) ** 2 - 0.5 * (np.maximum(xhi - 0.06, 0) / 0.05) ** 2


def contrast(a, b, r):
    """Difference between two native runs at the same PL point and seeds."""

    def joint(m):
        ps = m["ps"].mean(0)
        tau = optical_depth(m["xhi"], r["z32"]).mean()
        return sum(gaussian_terms(ps, r["ref_pl"], r["sigma_obs"], 0.0)) + reion(
            tau, m["xhi59"].mean(), r["tau_pl"]
        )

    np.testing.assert_array_equal(a["seed"], b["seed"])
    return dict(
        max_abs_difference={k: float(abs(a[k] - b[k]).max()) for k in ("ps", "xhi", "xhi59")},
        conditional_joint_delta=float(joint(a) - joint(b)),
    )


def phase_check(like, x, primary, original_seeds):
    info = json.loads(PHASE_PLAN.read_text())
    receipt = json.loads(PHASE_SOURCES.read_text())
    if info["parent"] != sha(PLAN) or receipt["plan"] != sha(PHASE_PLAN) or receipt["pins"] != PINS:
        raise ValueError("Wrong phase follow-up")
    if receipt["chunk_redshifts"] != json.loads(SOURCES.read_text())["chunk_redshifts"]:
        raise ValueError("Phase check changes the light-cone grid")
    with np.load(EXTRA) as f:
        if str(f["plan_sha"]) != sha(PHASE_PLAN):
            raise ValueError("Wrong phase archive")
        np.testing.assert_array_equal(f["seed"], [c["seeds"] for c in info["cases"]])
        if np.unique(np.r_[original_seeds, f["seed"].ravel()]).size != 6:
            raise ValueError("Repeated phase in follow-up")
        for c in info["cases"]:
            np.testing.assert_array_equal(c["theta"], x)
        ps = np.vstack((primary, f["ps"].reshape(4, 272)))
    r = like.ref
    bins = np.flatnonzero(r["mask_1024"]) // 32
    pred = like.model.predict_ps_and_sig(x)[0][0]
    sigma = np.sqrt(r["sigma_obs"] ** 2 + (0.2 * pred) ** 2 + like.model.oof_bin_floor**2)
    records = {}
    for k, vals in (("original", ps[:2]), ("additional", ps[2:]), ("all", ps)):
        residual = (vals.mean(0) - pred) / sigma
        by_z = np.bincount(bins, weights=0.5 * residual**2)
        records[k] = dict(
            n_phases=len(vals),
            mean_penalty=float(by_z.sum()),
            by_redshift=by_z.tolist(),
            fraction_z59_z6=float(by_z[1:3].sum() / by_z.sum()),
            max_abs_standardized=float(abs(residual).max()),
        )
    z = np.array(receipt["chunk_redshifts"])
    targets = r["z32"][1:3]
    upper = np.searchsorted(z, targets)
    if upper[0] != upper[1] or not 0 < upper[0] < len(z):
        raise ValueError("Unexpected adjacent rows")
    lo, hi = z[upper[0] - 1 : upper[0] + 1]
    frac = (targets - lo) / (hi - lo)
    mask = r["mask_1024"].reshape(32, 32)
    return dict(
        interpolation=dict(
            chunk_redshifts=[float(lo), float(hi)],
            target_redshifts=targets.tolist(),
            weights=np.stack((1 - frac, frac), axis=1).tolist(),
            common_k_bins=int((mask[1] & mask[2]).sum()),
        ),
        redshifts=r["z32"][:12].tolist(),
        groups=records,
        phase_penalties=(0.5 * np.sum(((ps - pred) / sigma) ** 2, axis=1)).tolist(),
    )


def audit():
    cases = json.loads(PLAN.read_text())["cases"]
    receipt = json.loads(SOURCES.read_text())
    if receipt["plan"] != sha(PLAN) or receipt["pins"] != PINS or len(receipt["files"]) != 4 * len(cases):
        raise ValueError("Incomplete native archive")
    with np.load(PAIRS) as f:
        if str(f["plan_sha"]) != sha(PLAN):
            raise ValueError("Native plan changed")
        d = {k: f[k] for k in ("ps", "xhi", "xhi59", "seed")}
    np.testing.assert_array_equal(d["seed"], [c["seeds"] for c in cases])
    if d["ps"].shape != (16, 2, 272) or d["xhi"].shape != (16, 2, 32) or d["xhi59"].shape != (16, 2):
        raise ValueError("Expected 16 complete phase pairs")
    x = np.array([c["theta"] for c in cases])
    new = setup("cpu")
    r = new.ref
    y = d["ps"].mean(1)
    tau = optical_depth(d["xhi"].reshape(-1, 32), r["z32"]).reshape(-1, 2)
    xhi = d["xhi59"]
    pair_data = {c["label"]: {k: v[i] for k, v in d.items()} for i, c in enumerate(cases)}
    with np.load(INPUTS / "replays.npz") as old:
        anchor = {k: old["pl_" + k][8] for k in d}
        np.testing.assert_array_equal(x[7], old["pl_theta"][8])
    np.testing.assert_array_equal(x[0, :8], x[6, :8])
    np.testing.assert_array_equal(x[0, 9], x[6, 9])
    out = dict(
        inputs={
            p.name: sha(p)
            for p in (
                PLAN,
                PAIRS,
                SOURCES,
                PHASE_PLAN,
                PHASE_SOURCES,
                EXTRA,
                INPUTS / "uvlf_10d_hst_jwst34_table.npz",
                INPUTS / "uvlf_10d_table.npz",
                INPUTS / "replays.npz",
                INPUTS / "ref_bundle_v3.npz",
                INPUTS / "v4_inference.npz",
            )
        },
        bt3_2_followup=phase_check(new, x[5], d["ps"][5], d["seed"][5]),
        pivot_1_minus_10=contrast(pair_data["pl_pivot_1"], pair_data["D1_pl_0"], r),
        gpu_minus_cpu=contrast(pair_data["cpu_anchor"], anchor, r),
        convention="Native minus emulator. Same LF. Native power mean uses fractional model variance without OOF. Matched cases use their native centroid. BT strata use historical conditional data.",
        cases={},
        concentration={},
    )
    for i, c in enumerate(cases):
        pull = float((tau[i].mean() - 0.0544) / (0.0081 if tau[i].mean() < 0.0544 else 0.007))
        chi = float(-2 * new.jwst.loglike_batch(x[i : i + 1])[0])
        out["cases"][c["label"]] = dict(
            tau=tau[i].tolist(),
            xhi59=xhi[i].tolist(),
            mean_tau_pull=pull,
            lf34_chi2=chi,
            screen_pass=bool(abs(pull) <= 2 and chi <= 51 and xhi[i].mean() <= 0.16),
        )
    for model, like in (("projected", new), ("v4", setup("cpu", 0.0))):
        pred = like.model.predict_ps_and_sig(x)[0]
        for i, c in enumerate(cases):
            tag = None if i < 7 else ("pl" if i == 7 else "bt3" if i < 14 else "bt10")
            data = y[i] if tag is None else r["ref_" + tag]
            center = None if tag is None else float(r["tau_" + tag])
            s = like.components(x[i], benchmark=tag)
            parts = differences(pred[i], y[i], data, r["sigma_obs"], like.model.oof_bin_floor)
            parts["ps_total"] = sum(parts.values())
            parts["reion"] = reion(tau[i].mean(), xhi[i].mean(), center) - s["tau_term"][0] - s["xhi_term"][0]
            parts["joint"] = parts["ps_total"] + parts["reion"]
            shifts = sum(gaussian_terms(d["ps"][i], data, r["sigma_obs"], 0.0)) - sum(
                gaussian_terms(y[i], data, r["sigma_obs"], 0.0)
            )
            shifts += reion(tau[i], xhi[i], center) - reion(tau[i].mean(), xhi[i].mean(), center)
            out["cases"][c["label"]][model] = dict(
                **{k: float(v) for k, v in parts.items()}, phase_minus_pair=shifts.tolist()
            )
    for key, model in (("brfull", "projected"), ("dense_tail", "projected"), ("oldtail", "v4")):
        delta = [out["cases"][key + "_" + str(i)][model]["joint"] for i in range(2)]
        w = softmax(delta)
        out["concentration"][key] = dict(
            joint_delta=delta, diagnostic_ess=float(1 / (w @ w)), max_weight=float(w.max()), calibrated=False
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path, nargs=2, metavar=("NATIVE", "PHASE"))
    args = p.parse_args()
    if args.freeze:
        freeze(args.freeze[0])
        freeze(args.freeze[1], PHASE_PLAN, EXTRA, PHASE_SOURCES)
    result = audit()
    write_json(OUTPUT / "qa/native_closure.json", result)
    print(result["pivot_1_minus_10"], result["gpu_minus_cpu"], result["concentration"])
