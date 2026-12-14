"""Regression tests independent of the large ordered-chain archive."""
import json

import numpy as np
import pytest
from scipy.stats import norm

from benchmark import production, report, separation
from forecast import Likelihood, gaussian_terms
from products import INPUTS, QA
from profiles import SOURCE, TIERS, audit, summarize
from replay import differences, replay


def test_normalized_diagonal_and_mean_swap():
    noise = np.array([0.7, 0.2])
    floor = np.array([0.05, 0.8])
    pred = np.array([[1.0, 4.0], [0.5, 1.0]])
    native = np.array([[2.0, 1.0], [0.3, 5.0]])
    ref = np.array([2.0, 2.0])

    def full(x, amp, f):
        sd = np.sqrt(noise**2 + (0.20 * amp) ** 2 + f**2)
        return norm.logpdf(ref, loc=x, scale=sd).sum(axis=1)

    parts = differences(pred, native, ref, noise, floor)
    np.testing.assert_allclose(sum(parts.values()), full(native, native, 0) - full(pred, pred, floor))
    np.testing.assert_allclose(
        parts["mean_at_shared_variance"], full(native, pred, floor) - full(pred, pred, floor)
    )
    assert not np.allclose(parts["determinant"], 0)
    q, n = gaussian_terms(pred, pred, noise, floor)
    assert np.all(q == 0) and n[0] != n[1]
    with pytest.raises(ValueError):
        gaussian_terms(np.zeros(2), ref, 0.0, 0.0)


def test_sampler_and_independent_native_receipts():
    fresh = replay()
    old = json.loads((QA / "likelihood_replay.json").read_text())
    for tag in ("pl", "bt10", "bt3"):
        c = fresh["checkpoints"][tag]
        assert c["n"] == 144 and c["max_abs_error"] < 0.05
        t = c["truth_terms"]
        assert t["total"] == pytest.approx(
            sum(t[k] for k in ("lf", "tau_term", "xhi_term", "quadratic", "log_normalization"))
        )
        v = fresh["native_pairs"][tag]
        assert v["n_families"] == 12 and v["phases_per_family"] == 2
        for k, value in v["median_absolute"].items():
            assert value == pytest.approx(old["native_pairs"][tag]["median_absolute"][k], abs=0.025)
    g = fresh["grid_at_rounded_parameters"]
    assert [g[k]["n_pl"] for k in TIERS] == [76, 76, 60]
    assert [g[k]["n_grid"] for k in TIERS] == [21, 21, 57]


def test_design_separation():
    like = Likelihood()
    assert like.ref["hi"][4] == 10
    x = like.ref["truth_bt10"]
    real = like.components(x)
    original = like.components(x, benchmark="bt10")
    assert "quadratic" not in real
    assert not np.allclose(original["lf"], real["lf"])
    mock = like.ref["ref_pl"]
    injected = like.components(x, mock=mock)
    for name in ("lf", "tau_term", "xhi_term"):
        np.testing.assert_allclose(injected[name], real[name])
    with pytest.raises(ValueError):
        like.components(x, benchmark="pl", mock=mock)
    with pytest.raises(ValueError):
        like.components(like.ref["hi"] + 0.1)


def test_distances():
    r = report()
    for name, expected in (
        ("legacy", [[0.655, 1.112], [6.595, 7.574]]),
        ("production", [[0.790565, 1.258624], [4.965897, 6.62291], [30.385, 30.94885]]),
    ):
        b = r[name]
        assert [b[k]["n"] for k in ("single", "slice", "all")] == [1, 24, 272]
        for k, values in zip(("single", "slice", "all"), expected):
            np.testing.assert_allclose([b[k]["bt10"], b[k]["bt3"]], values, atol=0.001)
    d = production()
    d["k_272"][:] = 1.0
    with pytest.raises(ValueError):
        separation(d)


def test_profile_both_references_and_missing_cells():
    a = audit()
    ref = a["tiers"]
    assert [ref[k]["n_pl"] for k in TIERS] == [76, 76, 60]
    assert [ref[k]["n_grid"] for k in TIERS] == [21, 21, 57]
    assert [ref[k]["n_at_boundary"] for k in TIERS] == [61, 39, 27]
    src = json.loads(SOURCE.read_text())
    bounds = np.asarray(a["bounds"])
    for t in src["tiers"].values():
        t["grid"].reverse()
    assert summarize(src, bounds) == ref
    rows = src["tiers"]["lf"]["grid"]
    rows.pop()
    rows[-1]["fit_success"] = False
    b = summarize(src, bounds)["lf"]
    assert b["n_valid"] == 98
    assert {c["status"] for c in b["cells"]} == {"missing", "failed", "finite_unverified"}
    rows.append(rows[0])
    with pytest.raises(ValueError):
        summarize(src, bounds)


def test_identical_pilot_injections_and_selection():
    with np.load(INPUTS / "pilot.npz") as a, np.load(INPUTS / "pilot_repeat.npz") as b:
        assert int(a["seed"]) != int(b["seed"])
        for tag in ("pl", "bt10", "bt3"):
            lf, _, xhi, tau_term, _ = a[tag + "_diagnostics"].T
            ok = (lf >= -25.5) & (xhi <= 0.16) & (tau_term >= -2)
            np.testing.assert_array_equal(a[tag + "_pass"], ok)
            idx = a[tag + "_selected"]
            assert len(set(idx)) == 2 and ok[idx].all()
            for i in range(2):
                name = f"D1_{tag}_{i}_mock"
                np.testing.assert_array_equal(a[name], b[name])
                assert a[name].shape == (272,)


def test_matched_history_constraints_are_not_thermal_passes():
    a = json.loads((QA / "history_matches.json").read_text())
    assert (
        a["pilot_sha256"]
        == json.loads((QA / "conditioned_pilot.json").read_text())["pilot_sha256"]["pilot.npz"]
    )
    assert a["redshift"] == list(range(6, 16))
    assert len(a["matches"]) == 4
    for m in a["matches"].values():
        assert not m["full_history_pass"] and len(m["fitted_PL"]) == 8
        for cutoff, count in m["accepted_counts"].items():
            assert sum(r["observed_pass"] and r["rms"] <= float(cutoff) for r in m["fitted_PL"]) == count
        for r in m["refined_PL"]:
            assert r["xhi_pass"] and r["rms"] <= 0.02 and r["d0"] >= m["injection"]["d0"] - 2
            assert r["rms"] == pytest.approx(np.mean(np.square(r["delta_xhi"])) ** 0.5, abs=1e-7)
            assert r["theta"][9] == 0.968 and len(r["delta_power"]) == 272
