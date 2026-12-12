"""Replay the actual normalized sampler, the separate refit grid and native phase pairs."""
import json

import numpy as np
import torch
from scipy.special import softmax

from compute_10d_dual_prior import PARAM_NAMES
from forecast import Likelihood, gaussian_terms, optical_depth
from products import INPUTS, PAPER, OUTPUT, sha, write_json
from profiles import SOURCE, TIERS


def profile_replay(like):
    source = json.loads(SOURCE.read_text())
    results = {}
    for i, key in enumerate(TIERS):
        rows = source["tiers"][key]["grid"]
        x = np.array([[r[n] for n in PARAM_NAMES[:8]] + [r["kp"], r["ms"]] for r in rows])
        terms = like.components(x)
        score = terms["lf"].copy()
        if i:
            score += terms["xhi_term"] - 0.5 * ((terms["tau"] - like.ref["tau_pl"]) / 0.007) ** 2
        if i == 2:
            pl = like.ref["ref_pl"]
            pred = like.model.predict_ps_and_sig(x)[0]
            score += gaussian_terms(
                pred, pl, like.ref["sigma_obs"], like.model.oof_bin_floor, variance_reference=pl
            )[0]
        diff = abs(score - [r["lnL_refit"] for r in rows])
        ref = score[x[:, 9] == 0.968].max()
        results[key] = dict(
            median_abs_error=float(np.median(diff)),
            max_abs_error=float(diff.max()),
            n_pl=int((score - ref > -2).sum()),
            n_grid=int((score - score.max() > -2).sum()),
        )
    return results


def differences(pred, native, data, noise, floor):
    """Telescope native minus emulator. Keep the same normalization for the mean swap."""
    qe, ne = gaussian_terms(pred, data, noise, floor)
    qs, _ = gaussian_terms(native, data, noise, floor, variance_reference=pred)
    qn, nn = gaussian_terms(native, data, noise, 0.0)
    return dict(mean_at_shared_variance=qs - qe, variance_in_quadratic=qn - qs, determinant=nn - ne)


def native_replay(like, a, tag):
    x = a[tag + "_theta"]
    if x.shape != (12, 10) or a[tag + "_ps"].shape != (12, 2, 272):
        raise ValueError("Incomplete phase-pair archive")
    y = a[tag + "_ps"].mean(axis=1)
    pred, dynamic = like.model.predict_ps_and_sig(x)
    t = like.components(x, benchmark=tag)
    tau = optical_depth(a[tag + "_xhi"].reshape(-1, 32), like.ref["z32"]).reshape(-1, 2).mean(axis=1)
    xhi = a[tag + "_xhi59"].mean(axis=1)
    ref = like.ref["ref_" + tag]
    noise = like.ref["sigma_obs"]
    parts = differences(pred, y, ref, noise, like.model.oof_bin_floor)
    parts["ps_total"] = sum(parts.values())
    reion = (
        -0.5 * ((tau - like.ref["tau_" + tag]) / 0.007) ** 2 - 0.5 * (np.maximum(xhi - 0.06, 0.0) / 0.05) ** 2
    )
    parts["reion"] = reion - t["tau_term"] - t["xhi_term"]
    parts["joint"] = parts["ps_total"] + parts["reion"]
    old = differences(pred, y, ref, noise, dynamic)
    parts["legacy_samevar_ps"] = old["mean_at_shared_variance"]
    parts["legacy_quadratic_only_ps"] = parts["legacy_samevar_ps"] + old["variance_in_quadratic"]
    center = np.median(parts["joint"])
    w = softmax(parts["joint"])
    return dict(
        n_families=len(x),
        phases_per_family=2,
        nonblue=int((x[:, 9] <= 0.968).sum()),
        median_absolute={k: float(np.median(abs(v))) for k, v in parts.items()},
        deltas={k: v.tolist() for k, v in parts.items()},
        median_joint_shift=float(center),
        joint_median_abs_deviation=float(np.median(abs(parts["joint"] - center))),
        diagnostic_weight_ess=float(1 / (w @ w)),
        max_weight=float(w.max()),
    )


def replay():
    torch.set_num_threads(1)
    like = Likelihood(pl_width=0)
    archived = json.loads((INPUTS / "replay_sources.json").read_text())
    report = dict(
        sha256={
            f: sha(INPUTS / f)
            for f in (
                "ref_bundle_v3.npz",
                "replays.npz",
                "v4_inference.npz",
                "uvlf_10d_table.npz",
                "uvlf_10d_hst_jwst34_table.npz",
                "replay_sources.json",
            )
        },
        source_sha256={
            name: sha(PAPER / "scripts" / name)
            for name in ("replay.py", "forecast.py", "fast_uvlf_10d.py", "pl_limit.py", "chunk_pair.py")
        },
        chains=archived["chain_sha256"],
        slice=archived["slice"],
        sampler="LF27 + truth-centered tau + dark pixel + Gaussian quadratic and log(2*pi*V)",
        variance="sigma_obs^2 + (0.20*pred)^2 + OOF^2, no ensemble scatter",
        native="Two-phase mean, same noise and fractional model term, zero emulator floor",
        convention="native minus emulator in natural log units, LF unchanged",
        limitation="Earlier v3 selections, no v4 tail stratification. Weights describe concentration only.",
        grid_at_rounded_parameters=profile_replay(like),
        checkpoints={},
        native_pairs={},
    )
    with np.load(INPUTS / "replays.npz") as a:
        for tag in ("pl", "bt10", "bt3"):
            t = like.components(a[tag + "_points"], benchmark=tag)
            delta = abs(t["total"] - a[tag + "_logp"])
            if delta.shape != (144,) or not np.isfinite(delta).all() or delta.max() > 0.05:
                raise ValueError(f"Sampler replay failed for {tag}")
            truth = like.components(like.ref["truth_" + tag], benchmark=tag)
            obs = like.components(like.ref["truth_" + tag])
            obs_tau_pull = (float(like.ref["tau_" + tag]) - 0.0544) / 0.007
            report["checkpoints"][tag] = dict(
                lf34_chi2=float(-2 * obs["lf"][0]),
                injected_tau_upper_side_pull=obs_tau_pull,
                n=len(delta),
                max_abs_error=float(delta.max()),
                median_abs_error=float(np.median(delta)),
                truth_terms={k: float(v[0]) for k, v in truth.items()},
            )
            report["native_pairs"][tag] = native_replay(like, a, tag)
    return report


if __name__ == "__main__":
    write_json(OUTPUT / "qa/likelihood_replay.json", replay())
