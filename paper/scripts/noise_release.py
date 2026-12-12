"""Freeze and verify native posterior runs and count every noise trial."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit

from native_audit import PAIRS
from native_inference import PLAN, ARMS, N_DRAWS, noise
from p0_release import checked_run, sources
from p0_results import K, PRIORS, agreement, truth
from pl_limit import NS, WIDTH
from products import INPUTS, OUTPUT, QA, sha, write_json
from resample import setup

TRIALS = INPUTS / "noise_trials.npz"
FITS = QA / "native_fits.json"
CHECKS = {1: 0, 2: 0}
REPAIRS = {1: 4, 2: 16, 3: 15, 4: 29}
RESTART = 5
RESTART_REPAIRS = (4, 6, 9, 11, 21)
N = len(ARMS) * N_DRAWS


def keys():
    cases = json.loads(PLAN.read_text())["cases"]
    return [c["label"] for c in cases if c["kind"] == "injection"]


def observed():
    return json.loads((QA / "p0_matched.json").read_text())["targets"]


def run_plan(i):
    """Folder, noise index, proposal parent, seed, steps. Preserve discarded runs."""
    yield "centroids", None, None, 6122800 + i, 60000
    if i in CHECKS:
        yield "check0", CHECKS[i], None, 6122900 + i, 60000
    if i in REPAIRS:
        yield "repair", REPAIRS[i], "centroids", 6123100 + i, 48000
    if i == RESTART:
        yield "restart", None, "centroids", 6123000 + i, 72000
        for draw in RESTART_REPAIRS:
            yield f"fix{draw}", draw, "restart", 6123200 + draw + i, 48000
            yield f"retrain{draw}", draw, f"fix{draw}", 6123300 + draw + i, 72000


def freeze(root):
    old = observed()
    data = {}
    fits = dict(inputs=sources(), plan=sha(PLAN), pairs=sha(PAIRS), targets={})
    with np.load(PAIRS) as pairs, np.load(INPUTS / "ref_bundle_v3.npz") as ref:
        for i, key in enumerate(keys()):
            target = fits["targets"][key] = {}
            name = key + ".npz"
            errors = noise(ref, i).reshape(N, 272)
            for folder, draw, parent, seed, steps in run_plan(i):
                path = root / folder / name
                bank = target[parent] if parent else old[key]["production"]
                fit = checked_run(root, folder, key, old[key]["smc"], WIDTH, bank)
                if (fit["seed"], fit["step"], fit["warmup"], fit["thin"]) != (seed, steps, 4800, 10):
                    raise ValueError(f"Unexpected trajectory for {folder}/{key}")
                fit["draw"] = draw
                target[folder] = fit
                with np.load(path) as f:
                    mock = pairs["ps"][i].mean(0)
                    if draw is not None:
                        mock += errors[draw]
                    np.testing.assert_allclose(mock, f["mock"], rtol=0, atol=1e-10)
                    x = f["chain"]
                    t = np.linspace(0, len(x) - 1, 8, dtype=int)
                    j = np.arange(8) % x.shape[2]
                    data[key + "_" + folder + "_x"] = x[t, :, j].reshape(-1, 10)
                    data[key + "_" + folder + "_logp"] = f["logp"][t, :, j].ravel()
            for group, folder in (("centroids", "weights"), ("restart", "reweighted")):
                if group not in target:
                    continue
                path = root / folder / name
                target[group]["weights_sha256"] = sha(path)
                prefix = key + ("_initial_" if i == RESTART and group == "centroids" else "_")
                with np.load(path) as f:
                    if (
                        str(f["chain_sha"]) != target[group]["sha256"]
                        or str(f["plan_sha"]) != sha(PLAN)
                        or not np.isfinite(f["drift"]).all()
                        or f["drift"].max() > 0.01
                    ):
                        raise ValueError("Unverified weight archive")
                    np.testing.assert_allclose(errors, f["errors"], rtol=0, atol=1e-10)
                    for k in ("errors", "log", "linear", "log_mcse", "linear_mcse", "drift", "logZ"):
                        if k != "errors" or prefix == key + "_":
                            data[prefix + k] = f[k]
    np.savez_compressed(TRIALS, **data)
    fits["trials_sha256"] = sha(TRIALS)
    write_json(FITS, fits)


def estimate(row):
    if row.shape != (9,) or not np.isfinite(row).all():
        raise ValueError("Expected finite weighted estimates")
    q = row[1:7].reshape(2, 3)
    if (np.diff(q, axis=1) < 0).any() or not -1e-10 <= row[0] <= 1 + 1e-10:
        raise ValueError("Invalid probability or interval")
    return dict(pblue=float(row[0].clip(0, 1)), quantiles=q.tolist())


def gates(rows):
    if rows.shape != (3, 9) or not np.isfinite(rows).all() or (rows[:, 7:] <= 0).any():
        raise ValueError("Expected two ensembles and their mixture")
    gap = agreement([estimate(r) for r in rows[:2]])
    ess = float(rows[:2, 7].min())
    w = float(rows[:2, 8].max())
    return dict(
        agreement=gap, min_ess=ess, max_weight=w, passed=bool(gap["passed"] and ess >= 400 and w <= 0.02)
    )


def classify(groups, value, passed):
    """An unresolved trial contributes to both possible outcome bounds."""
    q = np.asarray([a["quantiles"] for a in groups])
    contains = (q[:, :, 0] <= value) & (q[:, :, 2] >= value)
    flags = np.column_stack((contains, [a["pblue"] > 0.95 for a in groups]))
    return [bool(v[0]) if passed and np.all(v == v[0]) else None for v in flags.T]


def count_events(values):
    if len(values) != N_DRAWS or any(x is not None and not isinstance(x, bool) for x in values):
        raise ValueError("Missing noise trial")
    low = values.count(True)
    high = low + values.count(None)
    n = len(values)

    def wilson(k, sign):
        z = 1.959963984540054
        return (k + 0.5 * z * z + sign * z * np.sqrt(k * (1 - k / n) + 0.25 * z * z)) / (n + z * z)

    return dict(
        yes=low,
        no=n - high,
        unresolved=high - low,
        fraction_bounds=[low / n, high / n],
        wilson_envelope=[max(0, wilson(low, -1)), min(1, wilson(high, 1))],
    )


def interval_result(fit, p):
    rec = fit[p]
    s = rec["combined"]
    pplus = s["pblue"]
    ok = fit["sampling_pass"] and rec["precision"]["tail_precision_pass"]
    log_bf = float(logit(pplus) - np.log((4 - NS) / (NS - 0.5))) if ok else None
    return dict(
        **s,
        width95_dex=np.diff(np.array(s["quantiles"])[:, [0, 2]], axis=1).ravel().tolist(),
        blue_mcse=rec["precision"]["blue_mcse"],
        log_interval_bf=log_bf,
        log_interval_bf_mcse=rec["precision"]["log_interval_bf_mcse"],
        sampling_pass=fit["sampling_pass"],
    )


def summarize(rows, fit, val, prior, checks):
    if rows.shape != (3, 1 + N, 9) or not np.isfinite(rows).all():
        raise ValueError("Missing or misaligned noise trials")
    base = gates(rows[:, 0])
    base["cold_agreement"] = agreement([estimate(rows[2, 0]), fit[prior]["combined"]])
    valid = fit["sampling_pass"] and base["passed"] and base["cold_agreement"]["passed"]
    output = dict(centroid=base, reweighting_eligible=valid, direct_checks={}, arms={})
    for j, arm in enumerate(ARMS):
        events = []
        failed = []
        for t in range(N_DRAWS):
            ix = j * N_DRAWS + t
            r = rows[:, ix + 1]
            gate = gates(r)
            good = valid and gate["passed"]
            if not good:
                failed.append(t)
            groups = [estimate(a) for a in r[:2]]
            if ix in checks:
                direct = checks[ix]
                direct_ok = direct["sampling_pass"]
                comp = agreement([estimate(r[2]), direct[prior]["combined"]])
                output["direct_checks"][str(ix)] = dict(
                    reweighting_pass=good, direct_pass=direct_ok, comparison=comp
                )
                if direct_ok:
                    groups = direct[prior]["ensembles"]
                    good = True
                else:
                    good = False
            events.append(classify(groups, val, good))
        subset = rows[:2, 1 + j * N_DRAWS : 1 + (j + 1) * N_DRAWS]
        output["arms"][arm] = dict(
            min_weight_ess=float(subset[:, :, 7].min()),
            max_weight=float(subset[:, :, 8].max()),
            attempts=N_DRAWS,
            failed_reweighting=failed,
            outcomes=events,
            **{
                label: count_events(list(v))
                for label, v in zip(("contains20", "contains30", "above95"), zip(*events), strict=True)
            },
        )
    return output


def audit_counts(targets):
    """Account for trials once per case, including disagreements across events."""
    counts = {}
    for arm in ARMS:
        unresolved = []
        failed = []
        for name, d in targets.items():
            a = [d[p]["arms"][arm] for p in PRIORS]
            for i in range(N_DRAWS):
                if any(i in v["failed_reweighting"] for v in a):
                    failed.append([name, i])
                if any(None in v["outcomes"][i] for v in a):
                    unresolved.append([name, i])
        counts[arm] = dict(
            total=len(targets) * N_DRAWS,
            failed_reweighting_either_prior=failed,
            unresolved_any_event_either_prior=unresolved,
        )
    return counts


def report():
    fits = json.loads(FITS.read_text())
    old = observed()
    if (
        fits["inputs"] != sources()
        or fits["trials_sha256"] != sha(TRIALS)
        or fits["plan"] != sha(PLAN)
        or fits["pairs"] != sha(PAIRS)
        or not old["D0"]["production"]["sampling_pass"]
    ):
        raise ValueError("Inputs changed or D0 failed")
    like = setup("cpu")
    d0 = {p: interval_result(old["D0"]["production"], p) for p in PRIORS}
    out = dict(
        fits_sha256=sha(FITS),
        baseline_sha256=sha(QA / "p0_matched.json"),
        k_h_Mpc=K.tolist(),
        D0=d0,
        targets={},
    )
    with np.load(TRIALS) as f, np.load(PAIRS) as pairs:
        for i, k in enumerate(keys()):
            d = fits["targets"][k]
            val = truth(k)
            errors = f[k + "_errors"]
            np.testing.assert_allclose(errors, noise(like.ref, i).reshape(N, 272), rtol=0, atol=1e-10)
            center = pairs["ps"][i].mean(0)
            rec = out["targets"][k] = dict(truth=val.tolist(), cpu_max_abs_logL_delta={})
            checks = {}
            if set(d) != {a[0] for a in run_plan(i)}:
                raise ValueError("Unexpected or missing fit")
            for folder, draw, parent, seed, steps in run_plan(i):
                fit = d[folder]
                bank = d[parent] if parent else old[k]["production"]
                if (
                    fit["draw"] != draw
                    or fit["seed"] != seed
                    or fit["step"] != steps
                    or fit["proposal_sha256"] != bank["sha256"]
                    or fit["width"] != WIDTH
                ):
                    raise ValueError("Inconsistent stationary run provenance")
                if draw is not None and not folder.startswith("fix"):
                    checks[draw] = fit
                mock = center if draw is None else center + errors[draw]
                x, logp = f[k + "_" + folder + "_x"], f[k + "_" + folder + "_logp"]
                if x.shape != (16, 10) or logp.shape != (16,):
                    raise ValueError("Invalid checkpoint")
                diff = abs(like.components(x, mock=mock)["total"] - logp).max()
                if not np.isfinite(diff) or diff > 0.01:
                    raise ValueError("CPU likelihood replay failed")
                rec["cpu_max_abs_logL_delta"][folder] = float(diff)
            expected = {a[i] for a in (CHECKS, REPAIRS) if i in a}
            if i == RESTART:
                expected.update(RESTART_REPAIRS)
            if set(checks) != expected:
                raise ValueError("Missing direct noise refit")
            for p in PRIORS:
                fit = d["restart" if i == RESTART else "centroids"]
                a = rec[p] = summarize(f[k + "_" + p], fit, val, p, checks)
                a["emulator_mock"] = interval_result(old[k]["production"], p)
                b = a["native_mock"] = interval_result(fit, p)
                a["delta_width95_dex"] = (np.array(b["width95_dex"]) - d0[p]["width95_dex"]).tolist()
    out["audit_counts"] = audit_counts(out["targets"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path)
    args = p.parse_args()
    if args.freeze:
        freeze(args.freeze)
    result = report()
    write_json(OUTPUT / "qa/noise_summary.json", result)
    for k, v in result["targets"].items():
        for p in PRIORS:
            r = v[p]
            print(
                k,
                p,
                r["reweighting_eligible"],
                round(r["native_mock"]["pblue"], 4),
                *[
                    (a, len(b["failed_reweighting"]), b["contains30"]["yes"], b["above95"]["yes"])
                    for a, b in r["arms"].items()
                ],
            )
