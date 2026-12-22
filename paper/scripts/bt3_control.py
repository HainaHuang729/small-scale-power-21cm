"""Symmetric native matched-history PL control for BT3 1 (D1_bt3_0) and BT3 2 (D1_bt3_1).

Follows the exact protocol of history_search.py, thermal_plan.py, thermal_fit.py,
and thermal_audit.py, extended with an unconstrained power_free arm (D0 cuts only,
no xHI RMS cap) and double the emulator starts (24) so any failure of PL models to
reproduce BT3 is robustly verified rather than search-limited.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from forecast import Likelihood, gaussian_terms, optical_depth
from history_search import observed
from products import INPUTS, OUTPUT, QA, sha, write_json
from thermal_audit import _reduce, at, compare, data, read as read_thermal_block, rms

PARENT = INPUTS / "native_plan.json"
SEARCH_OUT = QA / "bt3_history_search.json"
INIT_PLAN = INPUTS / "bt3_init_plan.json"
BASIS_PLAN = INPUTS / "bt3_basis_plan.json"
FIT_OUT = QA / "bt3_thermal_fit.json"
JOINT_PLAN = INPUTS / "bt3_joint_plan.json"
VALIDATE_PLAN = INPUTS / "bt3_validate_plan.json"
AUDIT_OUT = QA / "bt3_thermal_audit.json"

TARGETS = ("D1_bt3_0", "D1_bt3_1")
TARGET_INDICES = (4, 5)
SEED = 20261222
STARTS = 24
STEP = np.array([0.025, 0.03, 0.03, 0.04, 0.08, 0.04, 0.045, 45.0])

BLOCKS = {
    "bt3_init": INIT_PLAN,
    "bt3_basis": BASIS_PLAN,
    "bt3_joint": JOINT_PLAN,
    "bt3_validate": VALIDATE_PLAN,
}


def search(device="cuda"):
    """Emulator-guided 24-start PL search for D1_bt3_0 and D1_bt3_1."""
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    like = Likelihood(device=device)
    r = like.ref
    rng = np.random.default_rng(SEED)
    z = r["z32"]
    rows = (z >= 6) & (z <= 15)
    pairs = INPUTS / "native_pairs.npz"
    source = json.loads(PARENT.read_text())["cases"][4:6]
    assert [c["label"] for c in source] == list(TARGETS)
    x = np.array([c["theta"] for c in source])
    with np.load(pairs) as a:
        if str(a["plan_sha"]) != sha(PARENT):
            raise ValueError("Unexpected native pairs")
        target = a["xhi"][4:6].mean(1)
        x59 = a["xhi59"][4:6].mean(1)
        ps = a["ps"][4:6].mean(1)
    base, valid = observed(like.jwst.loglike_batch(x), optical_depth(target, z), x59)
    if not valid.all():
        raise ValueError(f"Inadmissible BT3 input: base={base}, valid={valid}")
    low, hi = r["lo"][:8], r["hi"][:8]
    variance = r["sigma_obs"] ** 2 + (0.2 * ps) ** 2 + like.model.oof_bin_floor**2

    def physical(u):
        return np.column_stack([low + (hi - low) * u, np.tile([10.0, 0.968], (len(u), 1))])

    def evaluate(u, g):
        points = physical(u)
        h = like.model.predict_history(points)
        hist_rms = np.sqrt(np.mean((h[:, rows] - target[g][:, rows]) ** 2, axis=1))
        d0, ok = observed(like.jwst.loglike_batch(points), optical_depth(h, z), h[:, 1])
        return hist_rms, d0, ok & (d0 >= base[g] - 2.0)

    def dist_eval(u, idx, require_rms=True):
        score = np.full(len(u), np.inf)
        hist_rms, _, ok = evaluate(u, idx)
        mask = ok & (hist_rms <= 0.02) if require_rms else ok
        if np.any(mask):
            pred = like.model.predict_ps_and_sig(physical(u[mask]))[0]
            score[mask] = np.sqrt(np.sum((pred - ps[idx[mask]]) ** 2 / variance[idx[mask]], axis=1))
        return score

    def history_score(u, g):
        hist_rms, _, ok = evaluate(u, g)
        return np.where(ok, hist_rms, np.inf)

    with np.load(INPUTS / "pilot.npz") as pilot:
        u_pilot = np.unique((pilot["pl"][:, :8] - low) / (hi - low), axis=0)
    # Augment with random draws across the full 8D box for broader global coverage.
    u_rand = rng.uniform(0.0, 1.0, (4096, 8))
    u_pool = np.vstack([u_pilot, u_rand])

    starts = []
    for j in range(2):
        g_pool = np.full(len(u_pool), j, dtype=int)
        h_scores = history_score(u_pool, g_pool)
        d_scores = dist_eval(u_pool, g_pool, require_rms=False)
        allowed = np.flatnonzero(np.isfinite(h_scores))
        if len(allowed) < STARTS:
            raise ValueError(f"Too few admissible starts for target {j}: {len(allowed)}")
        best_h = int(np.argmin(h_scores))
        best_d = int(np.argmin(d_scores))
        top_d = np.argsort(d_scores)[:4]
        top_h = np.argsort(h_scores)[:4]
        picked = list(dict.fromkeys([best_h, best_d, *top_h.tolist(), *top_d.tolist()]))
        rem = [idx for idx in allowed if idx not in picked]
        extra = rng.choice(rem, STARTS - 1 - len(picked), replace=False).tolist()
        starts.append(np.vstack([(x[j, :8] - low) / (hi - low), u_pool[picked + extra]]))
    g = np.repeat(np.arange(2), STARTS)
    initial = np.vstack(starts)

    def improve(u, score_fn, scales):
        u = u.copy()
        best = score_fn(u, g)
        for scale in scales:
            step = rng.normal(size=(len(u), 8, 8)) * scale
            step[:, 4:, :] *= rng.random((len(u), 4, 8)) < 0.38
            trial = (u[:, None] + step).clip(0.0, 1.0)
            values = score_fn(trial.reshape(-1, 8), np.repeat(g, 8)).reshape(len(u), 8)
            k = values.argmin(1)
            val = values.min(1)
            use = val < best
            u[use] = trial[use, k[use]]
            best[use] = val[use]
        return u

    locked = improve(initial, history_score, np.geomspace(0.06, 0.0002, 160))
    print("Frozen neutral fits:", np.round(history_score(locked, g), 5), flush=True)

    spatial = improve(locked, lambda u, idx: dist_eval(u, idx, True), np.geomspace(0.055, 0.00015, 200))
    print("Spatial (RMS<=0.02) D:", np.round(dist_eval(spatial, g, True), 3), flush=True)

    # Unconstrained 21-cm fit (D0 cuts only, no xHI RMS cap): start from better of initial/spatial
    pfree_init = initial.copy()
    d_init = dist_eval(initial, g, False)
    d_spat = dist_eval(spatial, g, False)
    take_sp = d_spat < d_init
    pfree_init[take_sp] = spatial[take_sp]
    power_free = improve(
        pfree_init, lambda u, idx: dist_eval(u, idx, False), np.geomspace(0.08, 0.00015, 220)
    )
    print("Power-free (D0 only) D:", np.round(dist_eval(power_free, g, False), 3), flush=True)

    results = {}
    for name, u in (
        ("initial", initial),
        ("neutral", locked),
        ("spatial", spatial),
        ("power_free", power_free),
    ):
        hist_rms, d0, ok = evaluate(u, g)
        d_req = dist_eval(u, g, True)
        d_all = dist_eval(u, g, False)
        results[name] = [
            dict(
                theta=v.tolist(),
                rms=float(a),
                d0=float(b),
                admissible=bool(c),
                distance=float(d1) if np.isfinite(d1) else None,
                distance_unconstrained=float(d2) if np.isfinite(d2) else None,
            )
            for v, a, b, c, d1, d2 in zip(physical(u), hist_rms, d0, ok, d_req, d_all, strict=True)
        ]
    return dict(
        seed=SEED,
        targets=list(TARGETS),
        starts_per_truth=STARTS,
        base=base.tolist(),
        rows=results,
        sources={
            n: sha(INPUTS / n)
            for n in (
                "native_plan.json",
                "native_pairs.npz",
                "v4_inference.npz",
                "pilot.npz",
                "ref_bundle_v3.npz",
                "uvlf_10d_hst_jwst34_table.npz",
            )
        },
    )


def plan_init():
    """Plan native 21cmFAST runs: truth, fixed PL, neutral, spatial, power_free for BT3 1 & BT3 2."""
    parent = json.loads(PARENT.read_text())
    rows = {c["label"]: c for c in parent["cases"]}
    data_s = json.loads(SEARCH_OUT.read_text())
    n = data_s["starts_per_truth"]
    cases = []
    for j, key in enumerate(TARGETS):
        base = deepcopy(rows[key])
        cases.append(dict(parent=key, label=f"{key}_truth", theta=list(base["theta"]), seeds=base["seeds"]))
        fixed = list(base["theta"])
        fixed[8:] = [10.0, 0.968]
        cases.append(dict(parent=key, label=f"{key}_fixed", theta=fixed, seeds=base["seeds"]))

        # Neutral arm: min rms among admissible
        opts_n = data_s["rows"]["neutral"][n * j : n * (j + 1)]
        ok_n = [i for i, r in enumerate(opts_n) if r["admissible"]]
        best_n = min(ok_n, key=lambda i: opts_n[i]["rms"])
        cases.append(
            dict(
                parent=key,
                label=f"{key}_neutral",
                theta=opts_n[best_n]["theta"],
                seeds=base["seeds"],
                start=best_n,
            )
        )

        # Spatial arm: min distance among admissible & rms <= 0.02
        opts_s = data_s["rows"]["spatial"][n * j : n * (j + 1)]
        ok_s = [i for i, r in enumerate(opts_s) if r["admissible"] and r["rms"] <= 0.02 and r["distance"] is not None]
        if not ok_s:
            ok_s = [i for i, r in enumerate(opts_s) if r["admissible"] and r["distance_unconstrained"] is not None]
            best_s = min(ok_s, key=lambda i: opts_s[i]["distance_unconstrained"])
        else:
            best_s = min(ok_s, key=lambda i: opts_s[i]["distance"])
        cases.append(
            dict(
                parent=key,
                label=f"{key}_spatial",
                theta=opts_s[best_s]["theta"],
                seeds=base["seeds"],
                start=best_s,
            )
        )

        # Power-free arm: min distance among admissible (no rms cap)
        opts_p = data_s["rows"]["power_free"][n * j : n * (j + 1)]
        ok_p = [i for i, r in enumerate(opts_p) if r["admissible"] and r["distance_unconstrained"] is not None]
        best_p = min(ok_p, key=lambda i: opts_p[i]["distance_unconstrained"])
        cases.append(
            dict(
                parent=key,
                label=f"{key}_power_free",
                theta=opts_p[best_p]["theta"],
                seeds=base["seeds"],
                start=best_p,
            )
        )

    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        arr = np.asarray([c["theta"] for c in cases])
        if not np.all((arr >= ref["lo"]) & (arr <= ref["hi"])):
            raise ValueError("Outside model support")
    return dict(
        parent=sha(PARENT),
        search_sha256=sha(SEARCH_OUT),
        ps_k=parent["ps_k"],
        record_thermal=True,
        cases=cases,
    )


def plan_basis(center_arm="spatial"):
    """8 local native basis perturbations around center_arm for BT3 1 & BT3 2."""
    plan = json.loads(INIT_PLAN.read_text())
    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        lo, hi = ref["lo"], ref["hi"]
    cases = []
    for c in plan["cases"]:
        if not c["label"].endswith(f"_{center_arm}"):
            continue
        for j, step in enumerate(STEP):
            copy = deepcopy(c)
            copy.pop("start", None)
            copy["label"] = f"{c['parent']}_basis_{j}"
            x = c["theta"][j]
            copy["theta"][j] = float(x + step if x + step <= hi[j] else x - step)
            if not lo[j] <= copy["theta"][j] <= hi[j]:
                raise ValueError(f"Invalid displacement for {copy['label']}")
            cases.append(copy)
    return dict(plan, center_arm=center_arm, init_sha256=sha(INIT_PLAN), cases=cases)


def solve_local(like, d, key, center_arm="spatial"):
    """Exact thermal_fit.solve SLSQP solver + unconstrained wide_power_free arm."""
    from scipy.optimize import minimize

    center = d[f"{key}_{center_arm}"]
    bt = d[f"{key}_truth"]
    threshold = np.array([0.02, 0.05, 0.05])
    x0 = np.asarray(center["theta"])
    pert = [d[f"{key}_basis_{i}"] for i in range(8)]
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
        lf = float(like.jwst.loglike_batch(x[None])[0])
        if not np.isfinite(lf):
            lf = -1e6
        d0, _ = observed(lf, tau, max(neutral, 0.0))
        return np.array(
            [
                lf + 25.5,
                2.0 - (tau - 0.0544) / 0.007,
                2.0 + (tau - 0.0544) / 0.0081,
                (0.16 - neutral) / 0.05,
                1.85 + d0 - base,
            ]
        )

    def describe(q):
        e, tau, xh, dist = predict(q)
        return dict(
            theta=(x0 + q @ offsets).tolist(),
            displacement=q.tolist(),
            rms=e.tolist(),
            tau=float(tau),
            xhi59=float(xh),
            distance=float(dist),
            d0_loss=float(1.85 - data_cuts(q)[-1]),
        )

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

    # Extra unconstrained 21-cm-only arm within wide box (D0 cuts only, no thermal/xHI cap)
    lo = np.maximum(bounds[0], -2.0)
    hi = np.minimum(bounds[1], 2.0)
    box = list(zip(lo, hi))
    attempts = []
    for s in starts:
        q0 = np.clip(s, lo, hi)
        res = minimize(
            lambda q: predict(q)[3] ** 2 + 0.003 * (q @ q),
            q0,
            method="SLSQP",
            bounds=box,
            constraints=dict(type="ineq", fun=data_cuts),
            options=dict(ftol=1e-8, maxiter=120),
        )
        ok = bool(res.success and min(data_cuts(res.x)) >= -1e-6)
        attempts.append(dict(success=ok, message=str(res.message), score=float(res.fun), **describe(res.x)))
    good = [i for i, a in enumerate(attempts) if a["success"]]
    best = min(good, key=lambda i: attempts[i]["score"]) if good else None
    results["wide_power_free"] = dict(selected=best, attempts=attempts)
    return results


def freeze_block(root, name):
    plan = BLOCKS[name]
    if not json.loads(plan.read_text()).get("record_thermal"):
        raise ValueError("Plan did not request thermal outputs")
    with tempfile.TemporaryDirectory(dir=INPUTS) as tmp:
        sources = Path(tmp) / (name + "_sources.json")
        archive = Path(tmp) / (name + "_pairs.npz")
        _reduce(root, plan, archive, sources)
        read_thermal_block(name, plan, Path(tmp))
        archive.replace(INPUTS / archive.name)
        sources.replace(INPUTS / sources.name)


def run_fit():
    like = Likelihood(device="cpu")
    basis_meta = json.loads(BASIS_PLAN.read_text())
    center_arm = basis_meta.get("center_arm", "spatial")
    records_all = {
        **read_thermal_block("bt3_init", INIT_PLAN),
        **read_thermal_block("bt3_basis", BASIS_PLAN),
    }
    targets = {key: solve_local(like, records_all, key, center_arm=center_arm) for key in TARGETS}
    return dict(
        center_arm=center_arm,
        inputs={n: sha(INPUTS / n) for n in ("bt3_init_pairs.npz", "bt3_basis_pairs.npz")},
        targets=targets,
    )


def plan_joint():
    plan = json.loads(BASIS_PLAN.read_text())
    fit_data = json.loads(FIT_OUT.read_text())
    cases = []
    for key, arms in fit_data["targets"].items():
        template = next(c for c in plan["cases"] if c["parent"] == key)
        for arm, r in arms.items():
            if r["selected"] is None:
                continue
            point = r["attempts"][r["selected"]]
            cases.append(dict(template, label=f"{key}_{arm}", theta=point["theta"]))
    with np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        for c in cases:
            arr = np.asarray(c["theta"])
            if not np.all((arr >= ref["lo"]) & (arr <= ref["hi"])):
                raise ValueError(f"Candidate {c['label']} outside support")
    return dict(plan, cases=cases, fit_sha256=sha(FIT_OUT))


def run_audit():
    torch.set_num_threads(1)
    like = Likelihood(device="cpu")
    cases = {**read_thermal_block("bt3_init", INIT_PLAN)}
    for name, plan in (("bt3_basis", BASIS_PLAN), ("bt3_joint", JOINT_PLAN)):
        if (INPUTS / f"{name}_pairs.npz").exists():
            cases.update(read_thermal_block(name, plan))

    # Anchor cross-check against native_pairs.npz
    anchors = {}
    with np.load(INPUTS / "native_pairs.npz") as prev:
        for idx, key in zip(TARGET_INDICES, TARGETS, strict=True):
            row = cases[f"{key}_truth"]
            np.testing.assert_array_equal(prev["seed"][idx], row["seed"])
            delta = {}
            for field in ("xhi", "xhi59", "ps"):
                delta[field] = float(np.abs(prev[field][idx] - row[field]).max())
                np.testing.assert_allclose(prev[field][idx], row[field], rtol=1e-6, atol=1e-8)
            anchors[key] = delta

    targets = {}
    for key in TARGETS:
        truth = cases[f"{key}_truth"]
        rows = {}
        for name, c in cases.items():
            if c["parent"] != key or name.endswith("_truth"):
                continue
            rows[name[len(key) + 1 :]] = compare(c, truth, like)
        ok_hist = [k for k, v in rows.items() if v["history_pass"]]
        ok_obs = [k for k, v in rows.items() if v["observed_ok"]]
        targets[key] = dict(
            truth=data(truth, like),
            rows=rows,
            count_history_pass=len(ok_hist),
            best_history_pass=min(ok_hist, key=lambda k: rows[k]["common_distance"]) if ok_hist else None,
            best_observed_ok=min(ok_obs, key=lambda k: rows[k]["common_distance"]) if ok_obs else None,
        )
    out = dict(anchor_max_abs=anchors, targets=targets)
    write_json(AUDIT_OUT, out)
    for key, t in targets.items():
        print(f"=== {key} history_pass={t['count_history_pass']} best_hp={t['best_history_pass']} best_obs={t['best_observed_ok']}")
        for tag, r in t["rows"].items():
            print(
                f"  {tag:18s} rms={[round(x,4) for x in r['rms'][:3]]} "
                f"d0_loss={r['d0_loss']:+.3f} ok={r['observed_ok']} hp={r['history_pass']} "
                f"D={r['common_distance']:.3f} D_nf={r['common_distance_no_floor']:.3f}"
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("search")
    ps.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    sub.add_parser("plan-init")
    pb = sub.add_parser("plan-basis")
    pb.add_argument("--center", default="spatial", choices=("spatial", "power_free", "neutral"))
    sub.add_parser("fit")
    sub.add_parser("plan-joint")
    pf = sub.add_parser("freeze")
    pf.add_argument("root", type=Path)
    pf.add_argument("block", choices=list(BLOCKS))
    sub.add_parser("audit")
    a = p.parse_args()
    if a.cmd == "search":
        write_json(SEARCH_OUT, search(a.device))
    elif a.cmd == "plan-init":
        write_json(INIT_PLAN, plan_init())
    elif a.cmd == "plan-basis":
        write_json(BASIS_PLAN, plan_basis(a.center))
    elif a.cmd == "fit":
        write_json(FIT_OUT, run_fit())
    elif a.cmd == "plan-joint":
        write_json(JOINT_PLAN, plan_joint())
    elif a.cmd == "freeze":
        freeze_block(a.root, a.block)
    elif a.cmd == "audit":
        run_audit()
