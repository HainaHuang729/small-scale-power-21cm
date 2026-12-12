"""Numerical controls for the native mock experiment."""
import json

import numpy as np
import pytest
from scipy.special import softmax

from forecast import gaussian_terms
from native_inference import noise, N_DRAWS
from noise_release import count_events, classify, estimate, gates, summarize
from noise_reweight import balance, increments
from products import INPUTS


def test_balance_tempered_normal():
    rng = np.random.default_rng(256)
    beta = np.array([1.0, 0.72, 0.48, 0.29])
    x = rng.normal(size=(4800, 4, 5)) / np.sqrt(beta[None, :, None])
    logw, logz = balance(-0.5 * x**2, beta)
    np.testing.assert_allclose(logz, -0.5 * np.log(beta), atol=0.012)
    np.testing.assert_allclose(softmax(logw) @ x.ravel() ** 2, 1, atol=0.02)
    # The exponent changes the normalization of the constant, not the weights.
    shifted, other = balance(-0.5 * x**2 - 900, beta)
    np.testing.assert_allclose(shifted, logw, atol=1e-9)
    np.testing.assert_allclose(other, logz + 900 * (1 - beta))
    with pytest.raises(ValueError):
        balance(-(x**2), beta[::-1])


def test_mock_change_matches_full_gaussian_and_preserves_negative_data():
    with np.load(INPUTS / "ref_bundle_v3.npz") as r:
        a, b = noise(r, 1)
        np.testing.assert_array_equal(a, noise(r, 1)[0])
        assert a.shape == (N_DRAWS, 272) and not np.array_equal(a, noise(r, 2)[0])
        sigma = r["sigma_obs"]
        rows = np.flatnonzero(r["mask_1024"]) // 32
        for z in np.unique(rows):
            bins = np.flatnonzero(rows == z)
            np.testing.assert_array_equal(a[:, bins[::2]], b[:, bins[::2]])
            j = bins[1::2]
            np.testing.assert_allclose(
                b[:, j] / sigma[j], 0.3 * a[:, j - 1] / sigma[j - 1] + np.sqrt(0.91) * a[:, j] / sigma[j]
            )
        mock = r["ref_bt3"]
        assert np.any(mock + a < 0)
        pred = np.stack([r["ref_pl"], r["ref_bt10"]])
        floor = np.arange(272) / 100
        actual = increments(pred, mock, a, sigma, floor)
        expected = np.column_stack(
            [
                sum(gaussian_terms(pred, mock + e, sigma, floor))
                - sum(gaussian_terms(pred, mock, sigma, floor))
                for e in a
            ]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_incomplete_or_unresolved_trials():
    r = np.array([0.951, -0.2, 0.2, 0.5, -0.1, 0.3, 0.7, 600, 0.004])
    rows = np.tile(r, (3, 65, 1))
    assert gates(rows[:, 0])["passed"]
    rows[0, 1, 7] = 399
    rows[0, 2, 8] = 0.021
    rows[0, 3, 0] = 0.90
    rows[0, 4, 1] = -0.4
    rows[0, 5, 0] = 0.949
    rows[0, 6, 4] = -0.095
    fit = dict(sampling_pass=True, log=dict(combined=estimate(r)))
    q = summarize(rows, fit, np.array([0, -0.098]), "log", {})["arms"]["diagonal"]
    assert q["failed_reweighting"] == [0, 1, 2, 3]
    assert q["above95"]["unresolved"] == 5 and q["contains30"]["unresolved"] == 5
    assert q["contains20"]["unresolved"] == 4
    assert classify([estimate(r)] * 2, np.zeros(2), False) == [None] * 3
    fit["sampling_pass"] = False
    assert summarize(rows, fit, np.zeros(2), "log", {})["arms"]["paired"]["contains20"][
        "fraction_bounds"
    ] == [0, 1]
    with pytest.raises(ValueError):
        count_events([True] * 31)
    with pytest.raises(ValueError):
        summarize(rows[:, 1:], fit, np.zeros(2), "log", {})
    assert count_events([True] * 32)["wilson_envelope"][0] == pytest.approx(0.89282, abs=1e-4)


def test_pairs_use_intended_phases_and_original_injections():
    plan = json.loads((INPUTS / "native_plan.json").read_text())["cases"]
    with np.load(INPUTS / "native_pairs.npz") as f, np.load(INPUTS / "pilot.npz") as pilot:
        np.testing.assert_array_equal(f["seed"], [c["seeds"] for c in plan])
        for c in plan[:6]:
            _, tag, i = c["label"].split("_")
            np.testing.assert_array_equal(c["theta"], pilot[tag][pilot[tag + "_selected"][int(i)]])
        for field in ("ps", "xhi", "xhi59"):
            np.testing.assert_array_equal(f[field][0], f[field][6])
        assert plan[6]["theta"][8] == 1 and plan[0]["theta"][8] == 10
        assert all(c["theta"][9] <= 0.968 for c in plan[10:14])


def test_native_audit_and_new_phases():
    from native_audit import PAIRS, audit
    from native_inference import pair
    from products import QA

    r = audit()
    frozen = json.loads((QA / "native_closure.json").read_text())
    assert len(r["cases"]) == 16
    for key, d in r["cases"].items():
        if key.startswith("D1_"):
            assert d["screen_pass"]
        for model in ("projected", "v4"):
            a = d[model]
            assert a["joint"] == pytest.approx(
                sum(
                    a[k] for k in ("mean_at_shared_variance", "variance_in_quadratic", "determinant", "reion")
                )
            )
            assert a["joint"] == pytest.approx(frozen["cases"][key][model]["joint"], abs=0.01)
    assert r["pivot_1_minus_10"]["conditional_joint_delta"] == 0
    assert all(not a["calibrated"] for a in r["concentration"].values())
    interp = r["bt3_2_followup"]["interpolation"]
    assert interp["common_k_bins"] == 24
    np.testing.assert_allclose(
        np.array(interp["weights"]) @ interp["chunk_redshifts"], interp["target_redshifts"]
    )
    a = r["bt3_2_followup"]["groups"]
    assert a["additional"]["n_phases"] == 4 and a["all"]["n_phases"] == 6
    assert a["additional"]["fraction_z59_z6"] > 0.9
    with np.load(PAIRS) as d:
        np.testing.assert_array_equal(d["ps"][5], pair(PAIRS, 5, None)["ps"])


def test_direct_repair_does_not_erase_weight_failure():
    r = np.array([0.97, -0.2, 0.2, 0.5, -0.1, 0.3, 0.7, 600, 0.004])
    rows = np.tile(r, (3, 65, 1))
    rows[0, 1, 7] = 399
    fit = dict(sampling_pass=True, log=dict(combined=estimate(r), ensembles=[estimate(r)] * 2))
    d = summarize(rows, fit, np.zeros(2), "log", {0: fit})
    assert d["arms"]["diagonal"]["failed_reweighting"] == [0]
    assert d["arms"]["diagonal"]["above95"]["yes"] == 32
    failed = dict(fit, sampling_pass=False)
    d = summarize(rows, fit, np.zeros(2), "log", {0: failed})
    assert d["arms"]["diagonal"]["above95"]["unresolved"] == 1


def test_release_and_tex_rows_rebuild():
    from noise_release import report, FITS
    from noise_table import rows
    from products import QA, PAPER

    d = report()
    stored = json.loads((QA / "noise_summary.json").read_text())
    assert rows(d) == (PAPER / "native_intervals.tex").read_text()
    assert len(d["targets"]) == 6
    assert d["audit_counts"] == stored["audit_counts"]
    assert d["audit_counts"]["diagonal"]["total"] == 192
    assert len(d["audit_counts"]["diagonal"]["failed_reweighting_either_prior"]) == 9
    assert sum(len(t["cpu_max_abs_logL_delta"]) for t in d["targets"].values()) == 23
    assert not json.loads(FITS.read_text())["targets"]["D1_bt3_1"]["centroids"]["sampling_pass"]
    for k, case in d["targets"].items():
        for p in ("log", "linear"):
            result = case[p]
            assert result == stored["targets"][k][p]
            for a in result["arms"].values():
                assert len(a["outcomes"]) == 32
                for name in ("contains20", "contains30", "above95"):
                    event = a[name]
                    assert event["yes"] + event["no"] + event["unresolved"] == 32
            fit = result["native_mock"]
            if not fit["sampling_pass"] or fit["nonblue"] == 0:
                assert fit["log_interval_bf"] is None
            if k == "D1_bt10_1":
                assert fit["contains"] == [False, False]
                assert result["emulator_mock"]["contains"] == [True, True]


def test_trial_weights_are_normalized_per_ensemble():
    from noise_reweight import reduction
    from p0_results import projected

    rng = np.random.default_rng(1357)
    with np.load(INPUTS / "pilot.npz") as f:
        x = f["D0"][:480].reshape(2, 240, 10)
    logw = np.zeros((2, 1, 240))
    logw[1] = 500
    values, errors = reduction(x, logw)
    expected = projected(x, "log", None)
    np.testing.assert_allclose(values[2, 0, 0], expected["pblue"])
    np.testing.assert_allclose(values[2, 0, 1:7].reshape(2, 3), expected["quantiles"], atol=1e-10)
    np.testing.assert_allclose(values[:, 0, 7], [240, 240, 480])
    assert errors.shape == (1,) and np.isfinite(errors).all()
    varied = rng.normal(size=(2, 3, 240))
    shifted = varied + np.array([500, -500])[:, None, None]
    np.testing.assert_allclose(reduction(x, varied)[0], reduction(x, shifted)[0], atol=1e-10)
