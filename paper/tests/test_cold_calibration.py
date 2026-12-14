"""Tests for the opt-in X-ray slice and out-of-domain guard."""
from copy import deepcopy
import json

import numpy as np
import pytest
import torch

from cold_calibration import ColdSurface, decompose, inputs, report, summarize
from cold_plan import PLAN, design
from forecast import Likelihood
from products import INPUTS, QA, sha


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return Likelihood()


def test_grid_and_holdout_split():
    plan = design()
    assert plan == json.loads(PLAN.read_text())
    train, test, stress = ([c for c in plan["cases"] if c["arm"] == k] for k in ("train", "test", "stress"))
    assert (len(train), len(test), len(stress)) == (16, 8, 8)

    def seeds(group):
        return {s for c in group for s in c["seeds"]}

    assert (len(seeds(train)), len(seeds(test))) == (2, 16)
    assert not seeds(train) & seeds(test)
    for name in ("thermal", "phase"):
        controls = json.loads((INPUTS / (name + "_plan.json")).read_text())["cases"]
        assert not (seeds(test + train) & seeds(controls))
    for a, b in zip(test, stress, strict=True):
        assert a["seeds"] == b["seeds"]
        diff = np.array(a["theta"]) - b["theta"]
        assert np.flatnonzero(diff).tolist() == [2] and abs(diff[2]) == pytest.approx(0.025)


def test_nonnegative_chunk_surface(model):
    groups = inputs()
    train = groups["train"]
    s = ColdSurface(model.ref, train)
    assert s.pair.low.sum() == 53
    for r in train:
        pred = s._low(*r["theta"][6:8])
        np.testing.assert_allclose(pred, r["ps"].mean(0)[s.pair.low], rtol=1e-10, atol=1e-10)
    for bad in (train[:-1], train[::-1], [groups["test"][0], *train[1:]]):
        with pytest.raises(ValueError):
            ColdSurface(model.ref, bad)
    invalid = deepcopy(train)
    invalid[0]["lc"][0, 2, 2] = -1
    with pytest.raises(ValueError):
        ColdSurface(model.ref, invalid)
    x = groups["test"][0]["theta"]
    y = s.predict(x, model.model)
    assert (y >= 0).all() and not s.pair.violations(y).any()
    base = model.model.predict_ps_and_sig(x)[0][0]
    np.testing.assert_array_equal(base[~s.pair.low], y[~s.pair.low])
    with pytest.raises(ValueError):
        s.predict(groups["stress"][0]["theta"], model.model)
    for j, v in [(6, 39.0), (7, 1300.0), (7, np.nan), (9, 0.968)]:
        altered = list(x)
        altered[j] = v
        with pytest.raises(ValueError):
            s.predict(altered, model.model)


def test_gate_cannot_hide_failures():
    def row(v):
        return dict(
            data={"screen": True},
            scores=dict(
                original=dict(low=2.0, unpaired=0.8),
                nearest=dict(low=1.9, unpaired=0.8),
                local=dict(low=v, unpaired=v / 4),
            ),
        )

    assert summarize([row(1.0)] * 8)["error_gate"]
    assert not summarize([row(1.0)] * 5 + [row(2.5)] * 3)["error_gate"]
    assert not summarize([row(1.95)] * 8)["error_gate"]
    with pytest.raises(ValueError):
        summarize([row(1.0)] * 7)


def test_loss_terms_share_test_variance():
    p, y, r = np.array([12.0, 1.0]), np.array([4.0, 3.0]), np.array([5.0, 1.5])
    parts = decompose(p, r, y, 1.0, 0.4)
    expected = 0.5 * ((p - y) ** 2 / (1.0 + 0.16 + 0.04 * y**2)).sum()
    assert sum(parts.values()) == pytest.approx(expected)
    assert sum(parts.values()) != pytest.approx(parts["interpolation"] + parts["phases"])


def test_reproduce_cold_receipt(model):
    result = report(model)
    stored = json.loads((QA / "cold_calibration.json").read_text())
    for name, digest in stored["sources"].items():
        assert digest == sha(INPUTS / name)
    for key in ("test", "stress", "matched_diagnostic"):
        r = result[key]
        assert r["improved"] == stored[key]["improved"]
        assert r["error_gate"] == stored[key]["error_gate"]
        for value in ("median", "p90", "unpaired"):
            assert r["metrics"]["local"][value] == pytest.approx(stored[key]["metrics"]["local"][value])
        for row in r["rows"]:
            scores = row["scores"]
            np.testing.assert_allclose(
                row["change"],
                scores["local"]["log_normalization"]
                - scores["original"]["log_normalization"]
                - scores["local"]["total"]
                + scores["original"]["total"],
            )
    assert result["test"]["error_gate"] and result["test"]["improved"] == 6
    assert not result["stress"]["error_gate"] and result["stress"]["improved"] == 5
    assert result["matched_diagnostic"]["improved"] == 8
    for control, held in zip(result["matched_diagnostic"]["rows"], result["test"]["rows"], strict=True):
        assert sum(control["independent_loss_terms"].values()) == pytest.approx(
            held["scores"]["local"]["low"]
        )
        assert not set(control["seeds"]) & set(held["seeds"])
    d = result["previous_points"][0]["scores"]
    assert d["original"]["own_low"] == pytest.approx(140.13, abs=0.05)
    assert d["local"]["own_low"] < 2 and d["local"]["own_unpaired"] < 2
