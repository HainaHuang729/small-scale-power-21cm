"""Analytic checks of follow-up samplers and the ordered audit."""
import json

import numpy as np
import pytest
from scipy.stats import multivariate_t
from scipy.special import logsumexp

from bt3_bridge import schedules
from frozen_mixture import Mixture
from p0_results import agreement, mixing, truth
from pl_limit import NS
from products import INPUTS, QA, sha
from resample import MATCHED, Target, setup, systematic
from split_tail import split
from stationary import exchange
from tail_results import bar


def test_transformed_prior_and_target_scores():
    like = setup("cpu")
    rng = np.random.default_rng(21221)
    for key in ("D0", "D1_pl_1", "rt_5_0p5", "bt_20_3p0", "bt3"):
        target = Target(like, key)
        u = target.prior(rng, 50000)
        x = target.physical(u)
        np.testing.assert_allclose(target.unit(x), u, atol=1e-14)
        assert abs(x[:, 5].mean() - 0.505) < 0.005
        assert abs(np.log10(x[:, 8]).mean() - 0.5 * np.log10(30)) < 0.01
        sample = np.load(INPUTS / "pilot.npz")["D0"][:5]
        s = target.scores(target.unit(sample))
        c = (
            like.components(sample, benchmark=key)
            if target.historical
            else like.components(sample, mock=target.mock)
        )
        np.testing.assert_allclose(s[:, 0], np.log(sample[:, 5]))
        np.testing.assert_allclose(s[:, 1:].sum(1), c["total"], atol=1e-6)
        aux = target.scores(target.unit(sample), power=False)
        np.testing.assert_allclose(s[:, :2], aux[:, :2])
        assert np.all(aux[:, 2] == 0)


def test_exact_exchange_and_permutations():
    rng = np.random.default_rng(928)
    u = rng.normal(size=(2, 4, 3, 10))
    scores = u[..., :3].copy()
    scores[:, :, :, 2] = 0.0
    copied = np.sort(u[..., 0], axis=2)
    left, rate = exchange(rng, u, scores, np.array([1, 0.5, 0.2, 0]), 0, 2)
    np.testing.assert_array_equal(left, [0, 2])
    np.testing.assert_array_equal(rate, 1.0)
    np.testing.assert_array_equal(np.sort(u[..., 0], axis=2), copied[:, [1, 0, 3, 2]])
    np.testing.assert_array_equal(u[..., :2], scores[..., :2])
    scores[:, 0, :, 2] = -1e5
    scores[:, 1, :, 2] = -1e6
    _, rate = exchange(rng, u, scores, np.tile([1, 0.5, 0.2, 0], (2, 1)), 0, 2)
    assert rate[0] == 0


def test_student_mixture_hastings_factor():
    rng = np.random.default_rng(111)
    bank = rng.normal(0.5, 0.1, (4096, 10))
    q = Mixture(bank, iterations=2)

    def check(x):
        terms = []
        for mu, chol, w in zip(q.mu, q.chol, q.w):
            terms.append(np.log(w) + multivariate_t.logpdf(x, q.center + mu, chol @ chol.T, df=q.df))
        return logsumexp(terms, axis=0)

    for rho in (0, 0.96):
        x = bank[:20]
        y, ratio = q.move(rng, x, rho)
        np.testing.assert_allclose(ratio, check(x) - check(y), atol=1e-8)


def test_bennett_constants_and_exact_discrete_ratio():
    # Prior Bernoulli(1/2), likelihood 1 or 3, posterior Bernoulli(3/4).
    v = np.zeros((48, 2, 4))
    v[:, 0, :3] = np.log(3.0)
    v[:, 1, :2] = np.log(3.0)
    z, error, overlap = bar(np.array([1.0, 0.0]), v)
    assert z == pytest.approx(np.log(2))
    assert overlap[0] > 0.1
    np.testing.assert_allclose(error, 0.0, atol=1e-10)
    for ladder in schedules(dense=True):
        v = np.full((48, len(ladder), 2), -908.0)
        assert bar(ladder, v)[0] == pytest.approx(-908.0)
    with pytest.raises(ValueError):
        bar(np.array([1, 0.01]), v)


def test_splitting_constant_density():
    class Flat:
        lo = np.zeros(10)
        lo[9] = 0.5
        scale = np.ones(10)
        scale[9] = 3.5

        def scores(self, u):
            return np.zeros((len(u), 3))

        def physical(self, u):
            return self.lo + self.scale * u

    rng = np.random.default_rng(164)
    v = rng.random((4096, 10))
    trace, tail, _ = split(rng, Flat(), v, 0.4, 12)
    assert trace[-1]["cut"] == NS and np.all(tail[:, 9] <= NS)
    assert np.exp(trace[-1]["log_p"]) == pytest.approx((NS - 0.5) / 3.5, abs=0.015)
    np.testing.assert_array_equal(systematic(rng, np.array([0.0, 0.0, 1.0, 0.0])), 2)


def test_gates_are_not_replaced_by_recovery():
    rng = np.random.default_rng(601)
    x = rng.normal(size=(1200, 2, 4, 10))
    x[:, 1, :, 3] += 2
    assert not mixing(x)["passed"]
    with pytest.raises(ValueError):
        mixing(x.reshape(-1, 10))
    assert not agreement([dict(pblue=0.9, quantiles=[0, 1, 2]), dict(pblue=0.95, quantiles=[0, 1, 2])])[
        "passed"
    ]
    assert not agreement([dict(pblue=0.9, quantiles=[0, 1, 2]), dict(pblue=0.9, quantiles=[0, 1, 2.2])])[
        "passed"
    ]
    r = json.loads((QA / "p0_matched.json").read_text())
    assert r["sources"]["pilot.npz"] == sha(INPUTS / "pilot.npz")
    assert set(r["targets"]) == set(MATCHED) and r["all_stationary_pass"]
    for key, item in r["targets"].items():
        run = item["production"]
        assert run["sampling_pass"] and run["mixing"]["passed"]
        assert run["mixing"]["max_rhat"] <= 1.01
        assert [s["n"] for s in item["smc"]] == [1024, 2048]
        if key != "D0":
            np.testing.assert_allclose(run["truth"], truth(key))
            for prior in ("log", "linear"):
                assert run[prior]["agreement"]["passed"]
                for b in run[prior]["ensembles"]:
                    for t, q, contains in zip(run["truth"], b["quantiles"], b["contains"]):
                        assert (q[0] <= t <= q[2]) == contains
    assert not r["targets"]["D1_bt3_1"]["production"]["odds_precision_pass"]


def test_production_replay_and_manuscript_table():
    from p0_checkpoints import replay
    from p0_table import rows
    from products import PAPER

    result = replay()
    assert len(result["runs"]) == 17
    assert sum(x["n"] for x in result["runs"].values()) == 272
    assert rows() == (PAPER / "p0_intervals.tex").read_text()


def test_followup_gates_and_unrecovered_red_tilt():
    d = json.loads((QA / "p0_horizons.json").read_text())
    for key, item in d["targets"].items():
        assert not item["training_run"]["mixing"]["passed"]
        for k in ("exchange", "exchange_v4"):
            run = item[k]
            assert run["width"] == (0.0 if k == "exchange_v4" else 0.0875)
            assert run["proposal_sha256"] == item["training_run"]["sha256"]
            assert run["odds_precision_pass"] and run["sampling_pass"]
            assert run["mixing"]["max_rhat"] <= 1.01
            assert (
                min(
                    run["mixing"]["min_length_over_ensemble_iat"], run["mixing"]["min_length_over_walker_iat"]
                )
                > 50
            )
            for prior in ("log", "linear"):
                assert run[prior]["combined"]["contains"][1] == (key != "rt_5_0p5")
                assert run[prior]["precision"]["log_interval_bf_mcse"] <= 0.2


def test_tail_overlap_and_cross_model_check():
    reports = [json.loads((QA / ("p0_tail_" + tag + ".json")).read_text()) for tag in ("v4", "projected")]
    cross = json.loads((QA / "p0_paired_tail.json").read_text())
    for run in reports:
        assert run["bridge_pass"] and run["chain_pass"]
        for p in ("linear", "log"):
            assert run[p]["mid"]["overlap_pass"]
            assert run[p]["tail"]["pass_precision"]
            assert run[p]["tail"]["schedules_agree"]
            assert run[p]["tail"]["combined_mcse"] <= 0.2
            for ladder in run[p]["tail"]["ladders"]:
                assert ladder["mcse"] <= 0.2
        assert run["arms"]["tail"]["sha256"] in cross["sources"].values()
        assert run["arms"]["full"]["sha256"] in cross["sources"].values()
    for p in ("linear", "log"):
        q0, q1 = [r[p]["tail"] for r in reports]
        delta = q1["log_p"] - q0["log_p"]
        assert abs(delta - cross[p]["log_probability_shift"]) < 0.2


def test_sensitivity_uses_the_same_draws():
    d = json.loads((QA / "p0_sensitivity.json").read_text())
    matched = json.loads((QA / "p0_matched.json").read_text())
    for key, s in d.items():
        run = matched["targets"][key]["production"]
        assert s["sha256"] == run["sha256"]
        for prior in ("log", "linear"):
            stable = s["widths"]["0.0875"][prior]
            assert stable["pblue"] == pytest.approx(run[prior]["combined"]["pblue"])
            np.testing.assert_allclose(stable["quantiles"], run[prior]["combined"]["quantiles"], atol=1e-8)
