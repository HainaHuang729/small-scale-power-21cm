"""Audit and optionally restore the two-row light-cone interpolation constraint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from chunk_pair import ChunkPair, MODES
from forecast import Likelihood, gaussian_terms
from products import INPUTS, OUTPUT, sha, write_json

LABELS = INPUTS / "chunk_controls.npz"


def freeze(root):
    with np.load(root / "lc_fit.npz") as f, np.load(root / "lc_test.npz") as t, np.load(
        INPUTS / "ref_bundle_v3.npz"
    ) as r:
        for k in ("mask_1024", "z32"):
            np.testing.assert_array_equal(f[k], r[k])
        np.testing.assert_array_equal(f["sigma_obs"], r["sigma_obs"].astype("f4"))
        x = np.vstack((f["X_tr_new"], f["X_tr_anc"]))
        y = np.vstack((f["Y_tr_new"], f["Y_tr_anc"]))
        pair = ChunkPair(r)
        np.savez_compressed(
            LABELS,
            train_theta=x,
            train_low=y[:, pair.low],
            test_theta=t["thetas"],
            test_ps=t["Y_2ic"],
            strata=t["strata"],
            sources=(root / "hashes.txt").read_text(),
        )


def stats(x):
    return dict(median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), maximum=float(x.max()))


def report():
    torch.set_num_threads(1)
    like = Likelihood()
    r = like.ref
    pair = ChunkPair(r)
    with np.load(LABELS) as d:
        tx, x, y, groups = d["train_theta"], d["test_theta"], d["test_ps"], d["strata"]
        labels = np.zeros((len(tx), len(pair.low)))
        labels[:, pair.low] = d["train_low"]
        sources = dict(line.split()[::-1] for line in str(d["sources"]).splitlines())
    if (
        tx.shape != (512, 10)
        or x.shape != (120, 10)
        or y.shape != (120, 272)
        or len(np.unique(x, axis=0)) != len(x)
    ):
        raise ValueError("Unexpected archive")
    if np.any(np.all(np.isclose(tx[None], x[:, None], rtol=1e-6), axis=2)):
        raise ValueError("Overlap in training and evaluation inputs")
    out = dict(
        archive_sha256=sha(LABELS),
        sources=sources,
        common_k=len(pair.u),
        ratio_limits=list(pair.bounds),
        labels=dict(train=int(pair.violations(labels).sum()), blind=int(pair.violations(y).sum())),
        training_lx_below_38p5=int((tx[:, 6] < 38.5).sum()),
        blind_lx_below_38p5=int((x[:, 6] < 38.5).sum()),
        checks={},
    )
    cases = json.loads((INPUTS / "native_plan.json").read_text())["cases"][:6]
    with np.load(INPUTS / "native_pairs.npz") as a:
        native = a["ps"][:6].mean(1)
    target = np.vstack((y, native))
    points = np.vstack((x, [c["theta"] for c in cases]))
    pred = like.model.predict_ps_and_sig(points)[0]
    floor = like.model.oof_bin_floor
    variance = r["sigma_obs"] ** 2 + (0.2 * target) ** 2 + floor**2
    ref = sum(gaussian_terms(pred, target, pair.sigma, floor))
    for method in MODES:
        p = pair.apply(pred, method)
        bad = pair.violations(p)
        loss = 0.5 * (p - target) ** 2 / variance
        err = loss[:, pair.low].sum(1)
        dev = sum(gaussian_terms(p, target, pair.sigma, floor)) - ref
        out["checks"][method] = dict(
            blind=dict(
                n=len(x),
                invalid_pairs=int(bad[: len(x)].sum()),
                invalid_cases=int(bad[: len(x)].any(1).sum()),
                low=stats(err[: len(x)]),
                strata={g: stats(err[: len(x)][groups == g]) for g in np.unique(groups)},
                abs_normalized_shift=stats(abs(dev[: len(x)])),
                normalized_shift=dev[: len(x)].tolist(),
                low_penalty=err[: len(x)].tolist(),
            ),
            injections={
                c["label"]: dict(
                    invalid_pairs=int(bad[i].sum()),
                    low=float(err[i]),
                    self_variance_penalty=float(-gaussian_terms(p[i], target[i], pair.sigma, floor)[0]),
                    normalized_shift=float(dev[i]),
                )
                for i, c in enumerate(cases, start=len(x))
            },
        )
    if any(out["labels"].values()):
        raise ValueError("Training or validation labels disagree with interpolation geometry")
    baseline = out["checks"]["original"]["blind"]
    for m in MODES[1:]:
        v = out["checks"][m]["blind"]
        v["error_gate"] = bool(
            not v["invalid_pairs"]
            and all(v["low"][q] < baseline["low"][q] for q in ("median", "p90"))
            and all(a["median"] <= baseline["strata"][g]["median"] for g, a in v["strata"].items())
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path)
    a = p.parse_args()
    if a.freeze:
        freeze(a.freeze)
    d = report()
    write_json(OUTPUT / "qa/chunk_consistency.json", d)
    print(d["labels"])
    for m, v in d["checks"].items():
        b = v["blind"]
        print(m, b["invalid_cases"], b["low"], b.get("error_gate"), v["injections"]["D1_bt3_1"])
