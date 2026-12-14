"""Controls use real, frozen weights, both LF tables and a known failing v4 case."""
import json
import numpy as np
import pytest
import torch

from forecast import Likelihood
from pl_limit import NS, PIVOT, WIDTH, PLBatch
from products import INPUTS, QA, sha


@pytest.fixture(scope="module")
def models():
    torch.set_num_threads(1)
    return Likelihood(), Likelihood(pl_width=0)


def test_projected_fields_and_components(models):
    like, legacy = models
    assert np.allclose([like.park.dms, like.jwst.dms], WIDTH)
    with np.load(INPUTS / "pilot.npz") as a:
        for i, index in enumerate(a["pl_selected"]):
            x = np.tile(a["pl"][index], (4, 1))
            x[:, 8] = [1, 3, 10, 30]
            mock = a[f"D1_pl_{i}_mock"]
            original = legacy.components(x, mock=mock)
            assert np.ptp(original["total"]) > 1.0
            c = like.components(x, mock=mock)
            fields = (
                *like.model.predict_ps_and_sig(x),
                like.model.predict_history(x),
                like.park.loglike_batch(x),
                *c.values(),
            )
            for field in fields:
                np.testing.assert_allclose(np.ptp(field, axis=0), 0, atol=1e-7)
            np.testing.assert_allclose(c["total"], original["total"][2], rtol=0, atol=1e-6)
            assert np.all(x[:, 8] == [1, 3, 10, 30])
            np.testing.assert_array_equal(PLBatch(x.astype("f4")).x[:, 8], PIVOT)


def test_two_sided_limit_and_unchanged_outside(models):
    like, legacy = models
    x = np.tile(like.ref["truth_pl"], (4, 1))
    x[:, 8] = [1, 3, 10, 30]
    for sign in (-1, 1):
        x[:, 9] = NS + sign * 1e-6
        assert np.ptp(like.components(x, benchmark="pl")["total"]) < 0.002
        x[:, 9] = NS + sign * (WIDTH + 0.001)
        a, b = (model.components(x, benchmark="pl") for model in models)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
    with pytest.raises(ValueError):
        PLBatch(x, -1)


def test_projection_preserves_derivative_and_anchor():
    # A true pivot-dependent slope plus an unwanted pivot-dependent intercept.
    x = np.array([[1.0, NS], [3.0, NS + 1e-7], [30.0, NS - 1e-7], [1.0, NS + WIDTH], [10.0, NS + 0.01]])
    b = PLBatch(x)
    k, m = b.x.T
    y = b.project((k + k * (m - NS))[:, None], 0)[:, 0]
    np.testing.assert_allclose(y[:3], PIVOT + x[:3, 0] * (x[:3, 1] - NS), rtol=0, atol=1e-9)
    np.testing.assert_allclose(y[-2:], [1 + WIDTH, 10.1])


def test_control_receipts():
    report = json.loads((QA / "p0_controls.json").read_text())
    assert report["sha256"] == sha(INPUTS / "p0_controls.npz")
    assert report["legacy"]["control_spans_median_p90_max"]["total"][2] > 4.0
    for v in report["projected"]["control_spans_median_p90_max"].values():
        assert v[-1] < 1e-7
    for d in report["legacy"]["archive"].values():
        assert d["n"] == 144 and d["max_abs_logL_delta"] < 0.05
