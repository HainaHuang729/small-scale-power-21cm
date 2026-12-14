"""Small emulator-only control using the frozen observed-data pilot injections.

Fit xHI before evaluating power. Equal weights on z=6,...,15. Require RMS <=0.02,
LF chi^2 <=51, |tau pull| <=2, xHI(5.9)<=0.16 and D0 log likelihood within two
units of the injected point or better. No full history pass without Tk and Ts.
"""
import numpy as np
import torch

from forecast import Likelihood, gaussian_terms
from products import INPUTS, OUTPUT, sha, write_json

RMS_LIMIT = 0.02
SEED = 20261214
STARTS = 8


def admissible(c, threshold):
    return (c["lf"] >= -25.5) & (c["tau_term"] >= -2) & (c["xhi59"] <= 0.16) & (c["total"] >= threshold)


def run():
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    like = Likelihood(pl_width=0)
    r = like.ref
    z = r["z32"]
    mask = (z >= 6) & (z <= 15)
    with np.load(INPUTS / "pilot.npz") as f:
        archive = dict(f)
    ids, truths = [], []
    for tag in ("bt10", "bt3"):
        for i, idx in enumerate(archive[tag + "_selected"]):
            ids.append(f"D1_{tag}_{i}")
            truths.append(archive[tag][idx])
    truths = np.array(truths)
    baseline = truths.copy()
    baseline[:, 8:] = [10.0, 0.968]  # common convention for the unidentified PL pivot
    threshold = like.components(truths)["total"] - 2
    target = like.model.predict_history(truths)
    if not np.all(admissible(like.components(truths), threshold)):
        raise ValueError("Inadmissible pilot truth")

    def assess(x):
        c = like.components(x)
        delta = like.model.predict_history(x)[:, mask] - np.repeat(
            target[:, mask], len(x) // len(ids), axis=0
        )
        rms = np.sqrt(np.mean(delta**2, axis=1))
        allowed = admissible(c, np.repeat(threshold, len(x) // len(ids)))
        return np.where(allowed, rms, np.inf)

    # Stratify over distinct archived PL choices, then refine eight starts per injection.
    candidates = np.unique(archive["pl"], axis=0)
    x = np.tile(candidates, (len(ids), 1))
    starts = []
    for scores in assess(x).reshape(len(ids), -1):
        pool = np.flatnonzero(np.isfinite(scores))
        if len(pool) < STARTS:
            raise ValueError("Insufficient admissible PL starts")
        starts.append(candidates[rng.choice(pool, STARTS, replace=False)])
    x = np.concatenate(starts)
    best = assess(x)
    for scale in np.geomspace(0.04, 0.0003, 96):
        trial = x.copy()
        trial[:, :8] += rng.normal(size=(len(x), 8)) * scale * (r["hi"] - r["lo"])[:8]
        trial = trial.clip(r["lo"], r["hi"])
        score = assess(trial)
        take = score < best
        x[take], best[take] = trial[take], score[take]

    # Freeze history fits. Only now inspect synthetic spatial residuals.
    # Local constrained power search from each accepted start. Preserve pre-search results.
    refined = x.copy()
    valid = np.flatnonzero(best <= RMS_LIMIT)
    data_grid = np.stack([archive[key + "_mock"] for key in ids])
    variance = r["sigma_obs"] ** 2 + (0.2 * data_grid) ** 2 + like.model.oof_bin_floor**2

    def distance(points, indices):
        t = indices // STARTS
        ps = like.model.predict_ps_and_sig(points[indices])[0]
        return np.sqrt(np.sum((ps - data_grid[t]) ** 2 / variance[t], axis=1))

    current = np.full(len(x), np.inf)
    if len(valid):
        current[valid] = distance(refined, valid)
        for scale in np.geomspace(0.025, 0.0005, 40):
            trial = refined.copy()
            trial[valid, :8] += rng.normal(size=(len(valid), 8)) * scale * (r["hi"] - r["lo"])[:8]
            trial = trial.clip(r["lo"], r["hi"])
            keep = valid[assess(trial)[valid] <= RMS_LIMIT]
            if not len(keep):
                continue
            score = distance(trial, keep)
            better = score < current[keep]
            refined[keep[better]] = trial[keep[better]]
            current[keep[better]] = score[better]
    report = dict(
        seed=SEED,
        starts=STARTS,
        redshift=z[mask].tolist(),
        rule="Equal RMS<=0.02, pilot cuts, D0 log likelihood loss<=2, no thermal history available",
        pilot_sha256=sha(INPUTS / "pilot.npz"),
        model_sha256=sha(INPUTS / "v4_inference.npz"),
        common_variance="BT mock reference, 20% model error, frozen OOF, archived noise",
        status="Emulator only. No paired phases or thermal match. Finite candidates, no calibrated significance.",
        matches={},
    )
    for j, key in enumerate(ids):
        sl = slice(j * STARTS, (j + 1) * STARTS)
        models = np.vstack([truths[j], baseline[j], x[sl], refined[sl][best[sl] <= RMS_LIMIT]])
        c = like.components(models)
        ok = admissible(c, threshold[j])
        diff = (like.model.predict_history(models) - target[j])[:, mask]
        rms = np.sqrt((diff**2).mean(axis=1))
        data = archive[key + "_mock"]
        preds = like.model.predict_ps_and_sig(models)[0]
        args = preds, data, r["sigma_obs"], like.model.oof_bin_floor
        common = np.sqrt(-2 * gaussian_terms(*args, variance_reference=data)[0])
        normalized = sum(gaussian_terms(*args))
        allowed = (rms <= RMS_LIMIT) & ok & (np.arange(len(models)) >= 2)
        rows = [
            dict(
                theta=models[i].tolist(),
                d0=float(c["total"][i]),
                observed_pass=bool(ok[i]),
                delta_xhi=diff[i].tolist(),
                rms=float(rms[i]),
                xhi_pass=bool(allowed[i]),
                delta_power=(preds[i] - data).tolist(),
                common_distance=float(common[i]),
                delta_lnL21=float(normalized[i] - normalized[0]),
            )
            for i in range(len(models))
        ]
        report["matches"][key] = dict(
            injection=rows[0],
            fixed_PL=rows[1],
            fitted_PL=rows[2 : 2 + STARTS],
            refined_PL=rows[2 + STARTS :],
            accepted_counts={
                str(t): int(((rms[2 : 2 + STARTS] <= t) & ok[2 : 2 + STARTS]).sum())
                for t in (0.01, 0.02, 0.03)
            },
            best_distance=min((v["common_distance"] for v in rows[2:] if v["xhi_pass"]), default=None),
            full_history_pass=False,
        )
    return report


if __name__ == "__main__":
    write_json(OUTPUT / "qa/history_matches.json", run())
