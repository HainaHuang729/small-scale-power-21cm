"""A local native response fit around each of the two spatial PL controls."""
import argparse
import json
from copy import deepcopy

import numpy as np
from products import INPUTS, QA, sha, write_json
from thermal_plan import CROSS, BASIS, JOINT

FIT = QA / "thermal_fit.json"
STEP = np.array([0.025, 0.03, 0.03, 0.04, 0.08, 0.04, 0.045, 45.0])


def perturbations():
    plan = json.loads(CROSS.read_text())
    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        lo, hi = ref["lo"], ref["hi"]
    cases = []
    for c in plan["cases"]:
        if not c["label"].endswith("_spatial"):
            continue
        for j, step in enumerate(STEP):
            copy = deepcopy(c)
            copy.pop("start")
            copy["label"] = f"{c['parent']}_basis_{j}"
            x = c["theta"][j]
            copy["theta"][j] = float(x + step if x + step <= hi[j] else x - step)
            if not lo[j] <= copy["theta"][j] <= hi[j]:
                raise ValueError("Invalid displacement")
            cases.append(copy)
    return dict(plan, cases=cases, cross_sha256=sha(CROSS))


def solve(like, d, key):
    from scipy.optimize import minimize
    from thermal_audit import at, data, rms
    from history_search import observed

    center = d[key + "_spatial"]
    bt = d[key + "_truth"]
    threshold = np.array([0.02, 0.05, 0.05])
    x0 = np.asarray(center["theta"])
    pert = [d[key + f"_basis_{i}"] for i in range(8)]
    for c in [bt, *pert]:
        np.testing.assert_array_equal(center["seed"], c["seed"])
    offsets = np.array([c["theta"] for c in pert]) - x0
    step = np.diag(offsets[:, :8])
    np.testing.assert_allclose(abs(step), STEP)
    np.testing.assert_allclose(offsets, np.eye(8, 10) * step[:, None], atol=1e-12)
    base = data(bt, like)["d0"]
    target = at(bt).mean(0)[:, :3]
    y = bt["ps"].mean(0)
    sig = np.sqrt(like.ref["sigma_obs"] ** 2 + (0.2 * y) ** 2 + like.model.oof_bin_floor**2)

    def outputs(c):
        scores = data(c, like)
        err = at(c).mean(0)[:, :3]
        err[:, 0] -= target[:, 0]
        err[:, 1:] = np.log(err[:, 1:] / target[:, 1:])
        return np.r_[
            err.ravel(), np.mean(scores["tau"]), np.mean(scores["xhi59"]), (c["ps"].mean(0) - y) / sig
        ]

    ref = outputs(center)
    jac = np.stack([outputs(c) - ref for c in pert])

    def predict(q):
        v = ref + q @ jac
        diff = v[:30].reshape(-1, 3).copy()
        diff[:, 1:] = np.expm1(diff[:, 1:])
        return rms(diff), v[30], v[31], np.linalg.norm(v[32:])

    def data_cuts(q):
        x = x0 + q @ offsets
        _, tau, neutral, _ = predict(q)
        lf = float(like.jwst.loglike_batch(x)[0])
        if not np.isfinite(lf):
            lf = -1e6
        d0, _ = observed(lf, tau, max(neutral, 0))
        return np.array(
            [
                lf + 25.5,
                2 - (tau - 0.0544) / 0.007,
                2 + (tau - 0.0544) / 0.0081,
                (0.16 - neutral) / 0.05,
                1.85 + d0 - base,
            ]
        )

    def describe(q):
        e, tau, x, dist = predict(q)
        return dict(
            theta=(x0 + q @ offsets).tolist(),
            displacement=q.tolist(),
            rms=e.tolist(),
            tau=float(tau),
            xhi59=float(x),
            distance=float(dist),
            d0_loss=float(1.85 - data_cuts(q)[-1]),
        )

    # Restrict the search to the neighborhood actually probed by native runs.
    bounds = (np.stack([like.ref[k][:8] for k in ("lo", "hi")]) - x0[:8]) / step
    bounds.sort(axis=0)
    starts = np.vstack((np.zeros(8), np.random.default_rng(6123601).uniform(-0.4, 0.4, (3, 8))))
    results = {}
    for radius, name in ((0.8, "near"), (2.0, "wide")):
        lo = np.maximum(bounds[0], -radius)
        hi = np.minimum(bounds[1], radius)
        box = list(zip(lo, hi))
        chosen = None
        for use_power in (False, True):

            def objective(v):
                q = v[:8]
                cost = predict(q)[3] ** 2 if use_power else v[8]
                return cost + 0.003 * (q @ q)

            def cuts(v):
                q = v[:8]
                limit = 0.90 if use_power else v[8]
                return np.r_[data_cuts(q), limit - predict(q)[0] / threshold]

            attempts = []
            for i, s in enumerate(starts):
                q = chosen if i == 0 and use_power else np.clip(s, lo, hi)
                init = q if use_power else np.r_[q, max(predict(q)[0] / threshold)]
                res = minimize(
                    objective,
                    init,
                    method="SLSQP",
                    bounds=box if use_power else box + [(0, None)],
                    constraints=dict(type="ineq", fun=cuts),
                    options=dict(ftol=1e-8, maxiter=120),
                )
                ok = bool(res.success and min(cuts(res.x)) >= -1e-6)
                attempts.append(
                    dict(success=ok, message=str(res.message), score=float(res.fun), **describe(res.x[:8]))
                )
            good = [i for i, a in enumerate(attempts) if a["success"]]
            tag = name + ("_power" if use_power else "_history")
            best = min(good, key=lambda i: attempts[i]["score"]) if good else None
            results[tag] = dict(selected=best, attempts=attempts)
            if best is not None:
                chosen = np.asarray(attempts[best]["displacement"])
            else:
                break
    return results


def plan_joint():
    plan = json.loads(BASIS.read_text())
    fit = json.loads(FIT.read_text())
    if any(sha(INPUTS / name) != digest for name, digest in fit["inputs"].items()):
        raise ValueError("Wrong native fit input")
    cases = []
    for key, arms in fit["targets"].items():
        template = next(c for c in plan["cases"] if c["parent"] == key)
        for arm, r in arms.items():
            if r["selected"] is None:
                continue
            point = r["attempts"][r["selected"]]
            cases.append(dict(template, label=key + "_" + arm, theta=point["theta"]))
    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        for c in cases:
            x = np.asarray(c["theta"])
            if not np.all((x >= ref["lo"]) & (x <= ref["hi"])):
                raise ValueError("Candidate outside the allowed parameter ranges")
    return dict(plan, cases=cases, fit_sha256=sha(FIT))


def fit():
    from thermal_audit import read, records
    from resample import setup

    like = setup("cpu")
    records_all = {**records(), **read("basis", BASIS)}
    targets = {key: solve(like, records_all, key) for key in ("D1_bt10_0", "D1_bt10_1")}
    return dict(
        inputs={n: sha(INPUTS / n) for n in ("thermal_pairs.npz", "cross_pairs.npz", "basis_pairs.npz")},
        targets=targets,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["basis", "fit", "joint"])
    a = p.parse_args()
    if a.stage == "basis":
        write_json(BASIS, perturbations())
    elif a.stage == "fit":
        write_json(FIT, fit())
    else:
        write_json(JOINT, plan_joint())
