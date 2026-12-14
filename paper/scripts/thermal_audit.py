"""Collect temperature controls and compare native histories at fixed phases."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from chunk_pair import ChunkPair
from forecast import Likelihood, gaussian_terms, optical_depth
from history_search import observed
from native_audit import freeze as freeze_pairs
from products import INPUTS, OUTPUT, sha, write_json
from thermal_plan import PLAN, CROSS, BASIS, JOINT, VALIDATE

BLOCKS = {"thermal": PLAN, "cross": CROSS, "basis": BASIS, "joint": JOINT, "validate": VALIDATE}

FIELDS = ["Tk_K", "Ts_K", "Tb_mK", "xe"]
STAGES = (0.25, 0.5, 0.75)
Z = np.arange(6.0, 16.0)


def stage(z, x, ps, level):
    """First crossing in cosmic time. Return z and a coeval spectrum."""
    valid = np.flatnonzero((x[1:] >= level) & (x[:-1] < level))
    if not len(valid):
        raise ValueError("Requested neutral fraction not bracketed")
    i = valid[-1]
    a = (level - x[i]) / (x[i + 1] - x[i])
    return np.r_[z[i] + a * (z[i + 1] - z[i]), ps[i] + a * (ps[i + 1] - ps[i])]


def freeze(root, plan, name):
    """Reduce without replacing existing historical pairs."""
    if not json.loads(plan.read_text()).get("record_thermal"):
        raise ValueError("This plan did not request thermal outputs")
    with tempfile.TemporaryDirectory(dir=INPUTS) as tmp:
        sources = Path(tmp) / (name + "_sources.json")
        archive = Path(tmp) / (name + "_pairs.npz")
        _reduce(root, plan, archive, sources)
        read(name, plan, Path(tmp))
        archive.replace(INPUTS / archive.name)
        sources.replace(INPUTS / sources.name)


def _reduce(root, plan, archive, sources):
    meta = json.loads(plan.read_text())
    freeze_pairs(root, plan, archive, sources)
    with np.load(archive) as f:
        values = dict(f)
    fields = []
    spectra = []
    stages = []
    for i in range(len(meta["cases"]) * 2):
        path = root / "tasks" / f"task_{i:03d}" / "spectra.npz"
        with np.load(path) as f:
            np.testing.assert_array_equal(f["thermal_fields"], FIELDS)
            z = f["coeval_z"]
            if (
                not np.all(np.diff(z) > 0)
                or f["thermal"].shape != (361, 4)
                or not np.isfinite(f["thermal"]).all()
            ):
                raise ValueError("Thermal grid mismatch")
            np.testing.assert_array_equal(values.setdefault("z", z), z)
            x = f["coeval_xH"]
            fields.append(np.column_stack((x, f["thermal"])))
            spectra.append(f["lc_ps"])
            stages.append([stage(z, x, f["coeval_ps"], v) for v in STAGES])
    for k, v in (("hist", fields), ("lc", spectra), ("stages", stages)):
        values[k] = np.asarray(v).reshape(-1, 2, *np.shape(v[0]))
    np.savez_compressed(archive, **values)


def read(name, plan, directory=INPUTS):
    meta = json.loads(plan.read_text())
    sources = json.loads((directory / (name + "_sources.json")).read_text())
    with np.load(directory / (name + "_pairs.npz")) as f:
        v = dict(f)
    cases = meta["cases"]
    if name != "thermal":
        anchor = json.loads((INPUTS / "thermal_sources.json").read_text())
        for k in ("runner", "sources", "pins", "chunk_redshifts"):
            if sources[k] != anchor[k]:
                raise ValueError(f"Changed native backend or geometry in {name}")
    if (
        sha(plan) != sources["plan"]
        or str(v["plan_sha"]) != sha(plan)
        or len(sources["files"]) != 4 * len(cases)
    ):
        raise ValueError("Missing or mismatched phase pairs")
    np.testing.assert_array_equal(v["seed"], [c["seeds"] for c in cases])
    if (
        not meta.get("record_thermal")
        or (name not in ("validate", "cold") and not np.all(v["seed"] == v["seed"][0]))
        or (v["seed"][:, 0] == v["seed"][:, 1]).any()
    ):
        raise ValueError("Need two shared initial phases")
    if (
        set(sources["families"]) != {c["label"] for c in cases}
        or len(sources["families"]) != len(cases)
        or not np.all(np.diff(v["z"]) > 0)
        or v["z"][0] > 5
        or v["z"][-1] < 35
    ):
        raise ValueError("Invalid labels or redshift grid")
    sizes = dict(hist=(361, 5), lc=(12, 32), stages=(3, 33), ps=(272,), xhi=(32,), xhi59=())
    for k, shape in sizes.items():
        if v[k].shape != (len(cases), 2, *shape) or not np.isfinite(v[k]).all():
            raise ValueError(f"Invalid archived {k}")
    if (v["hist"][..., 1:3] <= 0).any():
        raise ValueError("Nonpositive gas or spin temperature")
    return {
        c["label"]: dict(
            c,
            **{k: v[k][i] for k in ("ps", "xhi", "xhi59", "hist", "lc", "stages", "seed")},
            z=v["z"],
            chunk_z=np.array(sources["chunk_redshifts"]),
        )
        for i, c in enumerate(cases)
    }


def at(case, z=Z):
    return np.stack([np.stack([np.interp(z, case["z"], v) for v in h.T], axis=-1) for h in case["hist"]])


def residual(a, b):
    """Neutral differences, fractional temperature errors and brightness differences."""
    delta = a - b
    if (b[..., 1:3] <= 0).any():
        raise ValueError("Undefined thermal denominator")
    delta[..., 1:3] /= b[..., 1:3]
    return delta


def rms(delta):
    return np.sqrt(np.mean(delta**2, axis=-2))


def data(case, like):
    tau = optical_depth(case["xhi"], like.ref["z32"])
    lf = like.jwst.loglike_batch(np.array(case["theta"])[None])[0]
    x = case["xhi59"]
    d0, ok = observed(lf, tau.mean(), x.mean())
    return dict(tau=tau.tolist(), xhi59=x.tolist(), lf34_chi2=float(-2 * lf), d0=float(d0), screen=bool(ok))


def compare(case, bt, like):
    np.testing.assert_array_equal(case["seed"], bt["seed"])
    aux = data(bt, like)
    if case["parent"] != bt["parent"]:
        raise ValueError("Incompatible or inadmissible target")
    hist = at(case)
    target = at(bt)
    diff = residual(hist.mean(0), target.mean(0))
    scores = rms(diff)
    metrics = data(case, like)
    allowed = aux["screen"] and metrics["screen"] and metrics["d0"] >= aux["d0"] - 2
    y = bt["ps"].mean(0)
    ps = case["ps"].mean(0)
    sigma = like.ref["sigma_obs"]
    var = sigma**2 + (0.2 * y) ** 2 + like.model.oof_bin_floor**2
    d2 = (ps - y) ** 2 / var
    redshift = np.flatnonzero(like.ref["mask_1024"]) // 32

    def delta(a, b):
        return sum(gaussian_terms(a, b, sigma, 0.0)) - sum(gaussian_terms(b, b, sigma, 0.0))

    by_stage = {}
    for j, v in enumerate(STAGES):
        s, t = case["stages"][:, j].mean(0), bt["stages"][:, j].mean(0)
        reference = bt["stages"][:, j, 1:]
        change = case["stages"][:, j, 1:] - reference
        scale = np.linalg.norm(reference, axis=-1)
        if (scale <= 0).any() or np.linalg.norm(t[1:]) <= 0:
            raise ValueError("Empty coeval reference spectrum")
        by_stage[str(v)] = dict(
            phase_norms=(np.linalg.norm(change, axis=-1) / scale).tolist(),
            mean_power=float(s[1:].mean()),
            bt_mean_power=float(t[1:].mean()),
            z=float(s[0]),
            bt_z=float(t[0]),
            relative_norm=float(np.linalg.norm(s[1:] - t[1:]) / np.linalg.norm(t[1:])),
        )
    return dict(
        **metrics,
        d0_loss=aux["d0"] - metrics["d0"],
        truth_screen=aux["screen"],
        observed_ok=allowed,
        rms=scores.tolist(),
        phase_rms=rms(residual(hist, target)).tolist(),
        by_z=diff.tolist(),
        max_abs=np.abs(diff).max(axis=0).tolist(),
        early_rms=rms(
            residual(at(case, np.arange(16.0, 21.0)).mean(0), at(bt, np.arange(16.0, 21.0)).mean(0))
        ).tolist(),
        neutral_pass=bool(allowed and scores[0] <= 0.02),
        history_pass=bool(allowed and scores[0] <= 0.02 and np.all(scores[1:3] <= 0.05)),
        common_distance=float(np.sqrt(d2.sum())),
        common_distance_no_floor=float(np.sqrt(np.sum((ps - y) ** 2 / (sigma**2 + (0.2 * y) ** 2)))),
        native_residual=(ps - y).tolist(),
        d2_by_z=np.bincount(redshift, weights=d2).tolist(),
        phase_distances=np.sqrt(np.sum((case["ps"] - bt["ps"]) ** 2 / var, axis=1)).tolist(),
        normalized_21cm_delta=float(delta(ps, y)),
        phase_delta=delta(case["ps"], bt["ps"]).tolist(),
        coeval_stages=by_stage,
    )


def intervention(c, like):
    r = like.ref
    y = c["ps"].mean(0)
    p = like.model.predict_ps_and_sig(c["theta"])[0][0]
    rows, ks = np.nonzero(r["mask_1024"].reshape(32, 32))
    var = r["sigma_obs"] ** 2 + (0.20 * p) ** 2 + like.model.oof_bin_floor**2
    chi = 0.5 * (y - p) ** 2 / var
    take = np.isin(rows, [1, 2])
    pair = ChunkPair(r)
    shared = np.r_[pair.u, pair.v]
    centers = c["chunk_z"]
    j = np.searchsorted(centers, r["z32"][2])
    # Independent reconstruction from the two saved chunks.
    u = (r["z32"][rows[take]] - centers[j - 1]) / (centers[j] - centers[j - 1])
    raw = c["lc"][:, :, ks[take]]
    np.testing.assert_allclose(
        (1 - u) * raw[:, j - 1] + u * raw[:, j], c["ps"][:, take], rtol=1e-10, atol=1e-10
    )
    z = [*r["z32"][1:3], centers[j - 1], centers[j]]
    return dict(
        **data(c, like),
        low_by_z=np.bincount(rows[take], weights=chi[take])[1:].tolist(),
        z=z,
        history=at(c, z).mean(0).tolist(),
        total=float(chi.sum()),
        low=float(chi[take].sum()),
        shared=float(chi[shared].sum()),
        unpaired=float(chi[take].sum() - chi[shared].sum()),
        weights=u[[0, -1]].tolist(),
        phase_low=(0.5 * (c["ps"][:, take] - p[take]) ** 2 / var[take]).sum(1).tolist(),
        low_mock_norm=float(np.linalg.norm(y[take])),
        low_prediction_norm=float(np.linalg.norm(p[take])),
        chunk_means=c["lc"][:, j - 1 : j + 1].mean((0, 2)).tolist(),
    )


def records():
    return {**read("thermal", PLAN), **read("cross", CROSS)}


def choose(rows, neutral=0.02, thermal=0.05):
    ok = [
        k
        for k, v in rows.items()
        if k != "pl_exchange"
        and v["observed_ok"]
        and v["rms"][0] <= neutral
        and max(v["rms"][1:3]) <= thermal
    ]
    return dict(count=len(ok), best=min(ok, key=lambda k: rows[k]["common_distance"]) if ok else None)


def selection(like, cases):
    targets = {}
    for key in ("D1_bt10_0", "D1_bt10_1"):
        truth = cases[key + "_truth"]
        rows = {}
        for name, c in cases.items():
            if c["parent"] != key or name.endswith(("_truth", "_bt_exchange")):
                continue
            if c["theta"][8:] != [10.0, 0.968]:
                raise ValueError("Unexpected PL control")
            bt = cases[key + "_bt_exchange"] if name.endswith("_exchange") else truth
            rows[name[len(key) + 1 :]] = compare(c, bt, like)
        cuts = {
            f"{a:.2f}/{b:.2f}": choose(rows, a, b) for a in (0.01, 0.02, 0.03) for b in (0.03, 0.05, 0.10)
        }
        if not data(truth, like)["screen"]:
            raise ValueError("Original BT input fails data cuts")
        targets[key] = dict(
            truth=data(truth, like),
            exchange_truth=data(cases[key + "_bt_exchange"], like),
            rows=rows,
            sensitivity=cuts,
            **choose(rows),
        )
    return targets


def holdout(targets, cases):
    plan = json.loads(JOINT.read_text())
    members = []
    for key, result in targets.items():
        if result["best"] is None:
            continue
        for j in range(2):
            seeds = [2026121247 + 2 * j, 2026121248 + 2 * j]
            for arm, source in (("bt", "truth"), ("pl", result["best"])):
                c = cases[key + "_" + source]
                members.append(
                    dict(
                        parent=key,
                        label=f"{key}_repeat{j}_{arm}",
                        source=source,
                        theta=c["theta"],
                        seeds=seeds,
                    )
                )
    return dict(plan, cases=members, joint_sha256=sha(JOINT))


def report(like, select=False):
    from thermal_fit import perturbations, plan_joint
    from thermal_plan import design, cross

    for path, build in ((PLAN, design), (CROSS, cross), (BASIS, perturbations), (JOINT, plan_joint)):
        if json.loads(path.read_text()) != build():
            raise ValueError(f"Plan no longer matches its inputs: {path}")
    cases = {**records(), **read("basis", BASIS), **read("joint", JOINT)}
    targets = selection(like, cases)
    plan = holdout(targets, cases)
    if select:
        if not plan["cases"]:
            raise ValueError("No accepted native match to repeat")
        write_json(VALIDATE, plan)
        return targets
    if json.loads(VALIDATE.read_text()) != plan:
        raise ValueError("Validation points were not frozen at the selected matches")
    validation = read("validate", VALIDATE)
    for key, r in targets.items():
        r["repeat"] = []
        if r["best"] is None:
            continue
        for j in range(2):
            tag = f"{key}_repeat{j}"
            pl = validation[tag + "_pl"]
            bt = validation[tag + "_bt"]
            r["repeat"].append(dict(seeds=pl["seeds"], truth=data(bt, like), **compare(pl, bt, like)))
    anchors = {}
    with np.load(INPUTS / "native_pairs.npz") as prev:
        for i, key in ((2, "D1_bt10_0"), (3, "D1_bt10_1"), (5, "D1_bt3_1")):
            row = cases[key + "_truth"]
            np.testing.assert_array_equal(prev["seed"][i], row["seed"])
            delta = {}
            for field in ("xhi", "xhi59", "ps"):
                delta[field] = float(np.abs(prev[field][i] - row[field]).max())
                np.testing.assert_allclose(prev[field][i], row[field], rtol=1e-6, atol=1e-8)
            anchors[key] = delta
    return dict(
        archives={n: sha(INPUTS / (n + "_pairs.npz")) for n in BLOCKS},
        z=Z.tolist(),
        early_z=list(range(16, 21)),
        ps_redshifts=like.ref["z32"][:12].tolist(),
        phase_seeds=cases["D1_bt10_0_truth"]["seeds"],
        fields=["xHI", "fractional_Tk", "fractional_Ts", "Tb_mK", "xe"],
        anchor_max_abs=anchors,
        targets=targets,
        bt3={k: intervention(c, like) for k, c in cases.items() if c["parent"] == "D1_bt3_1"},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--select", action="store_true")
    p.add_argument("--blocks", choices=BLOCKS, nargs="+", default=list(BLOCKS))
    a = p.parse_args()
    if a.freeze:
        for name in a.blocks:
            freeze(a.freeze / name, BLOCKS[name], name)
    else:
        torch.set_num_threads(1)
        results = report(Likelihood(), a.select)
        if not a.select:
            write_json(OUTPUT / "qa/thermal_audit.json", results)
        for key, t in (results if a.select else results["targets"]).items():
            print(key, t["count"], t["best"])
            for tag, r in list(t["rows"].items()) + [("repeat", x) for x in t.get("repeat", [])]:
                print(
                    tag,
                    np.round(r["rms"][:3], 5),
                    round(r["d0_loss"], 3),
                    r["history_pass"],
                    round(r["common_distance"], 4),
                )
