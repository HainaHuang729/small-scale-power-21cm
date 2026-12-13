"""Fit native chunk powers on the fixed BT3 slice and check independent phase pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch

from chunk_pair import ChunkPair
from cold_plan import LUMINOSITY, CUTOFF, PARENT, PLAN, REPEAT, design, repeats
from forecast import Likelihood, gaussian_terms
from products import INPUTS, OUTPUT, sha, write_json
from thermal_audit import data, freeze, read
from thermal_plan import PLAN as THERMAL


class ColdSurface:
    """Only the X-ray luminosity and cutoff energy vary on this calibration grid."""

    def __init__(self, ref, train):
        expected = [c for c in design()["cases"] if c["arm"] == "train"]
        if len(train) != len(expected):
            raise ValueError("Incomplete training grid")
        first = train[0]
        self.anchor = np.asarray(first["theta"], dtype=float)
        self.fixed = np.r_[0:6, 8:10]
        self.pair = ChunkPair(ref)
        rows, cols = np.nonzero(ref["mask_1024"].reshape(32, 32))
        target = ref["z32"][rows[self.pair.low]]
        z = first["chunk_z"]
        j = int(np.searchsorted(z, target[0]))
        if not (0 < j < len(z)) or not np.all(np.searchsorted(z, target) == j):
            raise ValueError("Low rows must share a light-cone interval")
        self.k = cols[self.pair.low]
        self.weights = (target - z[j - 1]) / (z[j] - z[j - 1])
        powers = []
        for c, expected_case in zip(train, expected, strict=True):
            if any(c[k] != v for k, v in expected_case.items()) or not np.array_equal(c["chunk_z"], z):
                raise ValueError("Mixed training grid or redshift geometry")
            v = c["lc"][:, j - 1 : j + 1]
            if v.shape != (2, 2, 32) or np.any(v < 0) or not np.isfinite(v).all():
                raise ValueError("Invalid chunk power")
            powers.append(v.mean(0))
        self.surface = RegularGridInterpolator(
            (LUMINOSITY, CUTOFF),
            np.sqrt(np.stack(powers).reshape(len(LUMINOSITY), len(CUTOFF), 2, 32)),
            bounds_error=True,
        )

    def _low(self, lx, cutoff):
        if not np.isfinite([lx, cutoff]).all():
            raise ValueError("Nonfinite X-ray settings")
        a, b = self.surface([[lx, cutoff]])[0] ** 2
        return a[self.k] * (1 - self.weights) + b[self.k] * self.weights

    def predict(self, theta, model):
        x = np.asarray(theta, dtype=float)
        if x.shape != (10,) or not np.array_equal(x[self.fixed], self.anchor[self.fixed]):
            raise ValueError("Only the fixed BT3 history 2 slice is calibrated")
        values = self._low(*x[6:8])
        out = model.predict_ps_and_sig(x)[0][0].copy()
        out[self.pair.low] = values
        return out


def scores(pred, y, like, pair):
    noise = pair.sigma
    floor = like.model.oof_bin_floor
    unpaired = pair.low.copy()
    unpaired[np.r_[pair.u, pair.v]] = False
    fixed = 0.5 * (pred - y) ** 2 / (noise**2 + (0.2 * y) ** 2 + floor**2)
    quadratic, norm = gaussian_terms(pred, y, noise, floor)
    own = 0.5 * (pred - y) ** 2 / (noise**2 + (0.2 * pred) ** 2 + floor**2)
    return dict(
        low=float(fixed[pair.low].sum()),
        unpaired=float(fixed[unpaired].sum()),
        total=float(-quadratic),
        own_low=float(own[pair.low].sum()),
        own_unpaired=float(own[unpaired].sum()),
        log_normalization=float(norm),
        normalized=float(quadratic + norm),
        invalid_pairs=int(pair.violations(pred).sum()),
    )


def evaluate(c, like, surface):
    pair = surface.pair
    x = c["theta"]
    y = c["ps"].mean(0)
    old = like.model.predict_ps_and_sig(x)[0][0]
    if c.get("arm") == "stress":
        # Deliberately violate the slice restriction here only, to measure transfer failure.
        new = old.copy()
        new[pair.low] = surface._low(*x[6:8])
    else:
        new = surface.predict(x, like.model)
    np.testing.assert_array_equal(new[~pair.low], old[~pair.low])
    if pair.violations(y).any() or pair.violations(new).any():
        raise ValueError("Inconsistent chunk labels")
    methods = dict(original=old, nearest=pair.apply(old, "nearest"), local=new)
    result = {k: scores(v, y, like, pair) for k, v in methods.items()}
    return dict(
        label=c["label"],
        theta=x,
        seeds=c["seeds"],
        data=data(c, like),
        change=result["local"]["normalized"] - result["original"]["normalized"],
        scores=result,
        phase_low={k: [scores(v, one, like, pair)["low"] for one in c["ps"]] for k, v in methods.items()},
    )


def summarize(rows):
    if len(rows) != 8:
        raise ValueError("Expected eight prespecified phase pairs per test")
    summary = {}
    for k in ("original", "nearest", "local"):
        loss = np.array([r["scores"][k]["low"] for r in rows])
        summary[k] = dict(
            median=float(np.median(loss)),
            p90=float(np.quantile(loss, 0.9)),
            maximum=float(loss.max()),
            unpaired=sum(r["scores"][k]["unpaired"] for r in rows),
        )
    improved = sum(r["scores"]["local"]["low"] < r["scores"]["original"]["low"] for r in rows)
    better = all(
        summary["local"][q] < summary[k][q] for q in ("median", "p90") for k in ("original", "nearest")
    )
    gate = better and improved >= 6 and summary["local"]["unpaired"] < summary["original"]["unpaired"]
    return dict(
        metrics=summary,
        improved=improved,
        screened=sum(r["data"]["screen"] for r in rows),
        error_gate=gate,
        rows=rows,
    )


def inputs():
    plan = design()
    if plan != json.loads(PLAN.read_text()):
        raise ValueError("Frozen cold plan has changed")
    records = list(read("cold", PLAN).values())
    return {a: [r for r in records if r["arm"] == a] for a in ("train", "test", "stress")}


def decompose(pred, matched, independent, noise, floor):
    """Split the original test loss, holding the variance at that test label."""
    var = noise**2 + (0.2 * independent) ** 2 + floor**2
    a = pred - matched
    b = matched - independent
    return dict(
        interpolation=float(0.5 * np.sum(a * a / var)),
        phases=float(0.5 * np.sum(b * b / var)),
        interaction=float(np.sum(a * b / var)),
    )


def diagnostics(like, groups, surface, results):
    if json.loads(REPEAT.read_text()) != repeats():
        raise ValueError("Unexpected matched-phase plan")
    paired = list(read("cold_repeat", REPEAT).values())
    rows = []
    low = surface.pair.low
    for test, repeat, old in zip(groups["test"], paired, results["test"]["rows"], strict=True):
        np.testing.assert_array_equal(test["theta"], repeat["theta"])
        np.testing.assert_array_equal(groups["train"][0]["seed"], repeat["seed"])
        parts = decompose(
            surface._low(*test["theta"][6:8]),
            repeat["ps"].mean(0)[low],
            test["ps"].mean(0)[low],
            surface.pair.sigma[low],
            like.model.oof_bin_floor[low],
        )
        np.testing.assert_allclose(sum(parts.values()), old["scores"]["local"]["low"], atol=1e-10)
        rows.append(dict(**evaluate(repeat, like, surface), independent_loss_terms=parts))
    return summarize(rows)


def report(like):
    groups = inputs()
    train = groups["train"]
    surface = ColdSurface(like.ref, train)
    for r in train:
        np.testing.assert_allclose(
            surface._low(*r["theta"][6:8]), r["ps"].mean(0)[surface.pair.low], atol=1e-10, rtol=1e-10
        )
    results = {k: summarize([evaluate(c, like, surface) for c in groups[k]]) for k in ("test", "stress")}
    matched = diagnostics(like, groups, surface, results)
    controls = read("thermal", THERMAL)
    original = controls["D1_bt3_1_truth"]
    check = [evaluate(original, like, surface), evaluate(controls["D1_bt3_1_hard"], like, surface)]
    phase_plan = INPUTS / "phase_plan.json"
    with np.load(INPUTS / "phase_pairs.npz") as f:
        if str(f["plan_sha"]) != sha(phase_plan):
            raise ValueError("Wrong phase check")
        for i, c in enumerate(json.loads(phase_plan.read_text())["cases"]):
            np.testing.assert_array_equal(c["theta"], original["theta"])
            np.testing.assert_array_equal(f["seed"][i], c["seeds"])
            follow = dict(c, **{k: f[k][i] for k in ("ps", "xhi", "xhi59")})
            check.append(evaluate(follow, like, surface))
        avg = dict(
            original,
            label="original_four_followup_phases",
            seeds=f["seed"].ravel().tolist(),
            **{k: f[k].reshape(-1, *f[k].shape[2:]) for k in ("ps", "xhi", "xhi59")},
        )
        check.append(evaluate(avg, like, surface))
    sources = [
        PLAN,
        PARENT,
        phase_plan,
        REPEAT,
        INPUTS / "cold_repeat_pairs.npz",
        *[INPUTS / (s + "_pairs.npz") for s in ("cold", "thermal", "phase")],
        INPUTS / "native_sources.json",
        INPUTS / "ref_bundle_v3.npz",
        INPUTS / "v4_inference.npz",
        INPUTS / "uvlf_10d_hst_jwst34_table.npz",
    ]
    return dict(
        sources={p.name: sha(p) for p in sources},
        training_labels=[c["label"] for c in train],
        grid=[LUMINOSITY, CUTOFF],
        **results,
        previous_points=check,
        matched_diagnostic=matched,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--predict", nargs=2, type=float, metavar=("LOG_LX", "E0"))
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.freeze:
        freeze(a.freeze / "cold", PLAN, "cold")
        freeze(a.freeze / "cold_repeat", REPEAT, "cold_repeat")
    model = Likelihood()
    if a.predict:
        fit = ColdSurface(model.ref, inputs()["train"])
        x = fit.anchor.copy()
        x[6:8] = a.predict
        print(json.dumps(dict(theta=x.tolist(), ps=fit.predict(x, model.model).tolist()), allow_nan=False))
    else:
        summary = report(model)
        write_json(OUTPUT / "qa/cold_calibration.json", summary)
        for arm in ("test", "stress", "matched_diagnostic"):
            s = summary[arm]
            print(arm, s["error_gate"], s["improved"], s["metrics"])
