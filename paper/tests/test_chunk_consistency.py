"""Reproduce the chunk correction, its controls and the native centroid shifts."""
import json

import numpy as np
import pytest
import torch

from chunk_consistency import report as chunk_report
from chunk_pair import ChunkPair
from chunk_sensitivity import increments
from forecast import Likelihood, gaussian_terms
from products import INPUTS, QA, sha


@pytest.fixture(scope="module")
def like():
    torch.set_num_threads(1)
    return Likelihood()


def test_nearest_projection_and_mask(like):
    pair = ChunkPair(like.ref)
    assert len(pair.u) == len(pair.v) == 24
    untouched = np.ones(272, dtype=bool)
    untouched[np.r_[pair.u, pair.v]] = False
    assert (untouched & pair.low).sum() == 5
    x = np.arange(272, dtype=float)
    a, b = pair.u[:2], pair.v[:2]
    x[a] = [10, 0]
    x[b] = [0, 12]
    y = pair.apply(x, "nearest")
    np.testing.assert_array_equal(x[untouched], y[untouched])
    np.testing.assert_allclose(pair.apply(y, "nearest"), y)
    np.testing.assert_allclose(y[b] / y[a], pair.bounds)
    # The residual is orthogonal to each active ray in the chosen metric.
    delta = (x - y) / pair.sigma**2
    np.testing.assert_allclose(delta[a] + pair.bounds * delta[b], 0, atol=1e-9)
    assert not pair.violations(y).any()
    assert np.all(pair.apply(x, "raise_lower") >= x)
    with pytest.raises(ValueError):
        pair.apply(-x, "nearest")


def test_fixed_mock_projection_and_reweight(like):
    alt = Likelihood(consistent_chunks=True)
    assert like.model.chunk_pair is None
    x = np.array([c["theta"] for c in json.loads((INPUTS / "native_plan.json").read_text())["cases"][:6]])
    before, scatter = like.model.predict_ps_and_sig(x)
    pair = alt.model.chunk_pair
    after, spread = alt.model.predict_ps_and_sig(x)
    np.testing.assert_array_equal(pair.apply(before, "nearest"), after)
    np.testing.assert_array_equal(scatter, spread)
    pivots = np.repeat(x[1:2], 3, axis=0)
    pivots[:, 8] = [1, 10, 30]
    ys = alt.model.predict_ps_and_sig(pivots)[0]
    np.testing.assert_allclose(ys, np.tile(ys[0], (3, 1)), rtol=2e-5, atol=1e-7)
    mock = like.ref["ref_bt3"]
    old = sum(gaussian_terms(before, mock, pair.sigma, like.model.oof_bin_floor))
    delta, drift = increments(like, pair, x, mock, old)
    assert drift == 0
    np.testing.assert_allclose(
        delta, alt.components(x, mock=mock)["total"] - like.components(x, mock=mock)["total"], atol=1e-7
    )
    with pytest.raises(ValueError):
        increments(like, pair, x, mock, old + 1)


def test_heldout_and_injected_cases():
    audit = chunk_report()
    assert audit["labels"] == {"train": 0, "blind": 0}
    v = audit["checks"]
    assert v["original"]["blind"]["invalid_cases"] > 0
    assert v["nearest"]["blind"]["error_gate"] and not v["raise_lower"]["blind"]["error_gate"]
    assert v["nearest"]["blind"]["invalid_pairs"] == 0
    key = "D1_bt3_1"
    assert (
        140
        < v["nearest"]["injections"][key]["self_variance_penalty"]
        < v["original"]["injections"][key]["self_variance_penalty"]
    )
    saved = json.loads((QA / "chunk_consistency.json").read_text())
    for method, r in v.items():
        np.testing.assert_allclose(
            r["blind"]["low_penalty"], saved["checks"][method]["blind"]["low_penalty"], rtol=5e-4, atol=1e-5
        )


def test_projection_on_native_chains():
    fits = QA / "native_fits.json"
    saved = json.loads((QA / "chunk_sensitivity.json").read_text())
    assert saved["fits"] == sha(fits)
    assert saved["geometry"] == sha(INPUTS / "native_sources.json")
    source = json.loads(fits.read_text())["targets"]
    assert set(source) == set(saved["targets"])
    for key, t in saved["targets"].items():
        raw = source[key][t["folder"]]
        assert raw["sha256"] == t["sha256"] and raw["sampling_pass"]
        assert t["replay_drift"] < 0.01
        for prior in ("log", "linear"):
            b = t[prior]
            assert b["nearest"]["passed"] and b["original"]["passed"]
            assert b["nearest"]["flags"] == b["original"]["flags"]
            np.testing.assert_allclose(
                b["original"]["groups"][2]["quantiles"], raw[prior]["combined"]["quantiles"], atol=0.01
            )
            assert abs(b["change_blue"]) < 0.0001
    assert saved["targets"]["D1_bt10_1"]["linear"]["nearest"]["flags"] == [False] * 3
    assert saved["targets"]["D1_bt3_1"]["log"]["max_change_dex"] == pytest.approx(0.09539, abs=0.0001)
