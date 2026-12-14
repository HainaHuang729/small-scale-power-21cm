"""Check the native PL controls and the thermal matching thresholds."""
import json

import numpy as np
import pytest
import torch

from forecast import Likelihood
from history_search import observed
from products import QA
from thermal_audit import at, choose, compare, records, report, stage
from thermal_plan import PLAN, CROSS, design, cross
from thermal_fit import BASIS, JOINT, perturbations, plan_joint


@pytest.fixture(scope="module")
def like():
    torch.set_num_threads(1)
    return Likelihood()


def test_history_gates_and_stage():
    # Ascending z, so the highest-redshift crossing is first in time.
    z = np.arange(6, 10)
    np.testing.assert_allclose(stage(z, np.array([0.0, 1.0, 0.0, 1.0]), z[:, None] * 2, 0.25), [8.25, 16.5])
    with pytest.raises(ValueError):
        stage(z, np.zeros(4), z[:, None], 0.5)
    assert observed(-25.5, 0.0544, 0.16)[1]
    assert not observed(-25.5, 0.0544 - 2.01 * 0.0081, 0.16)[1]
    good = dict(observed_ok=True, rms=[0.02, 0.05, 0.05], common_distance=1.0)
    rows = dict(
        ok=good,
        pl_exchange=dict(good, common_distance=0.1),
        fail_data=dict(good, observed_ok=False, common_distance=0.0),
        fail_tk=dict(good, rms=[0, 0.051, 0], common_distance=0.01),
    )
    assert choose(rows) == dict(count=1, best="ok")
    assert choose(rows, thermal=0.04) == dict(count=0, best=None)


def test_matched_parameters_and_inputs(like):
    assert design() == json.loads(PLAN.read_text())
    assert cross() == json.loads(CROSS.read_text())
    assert perturbations() == json.loads(BASIS.read_text())
    assert plan_joint() == json.loads(JOINT.read_text())
    d = records()
    for j in range(2):
        key = f"D1_bt10_{j}"
        t = d[key + "_truth"]
        f = d[key + "_fixed"]
        np.testing.assert_array_equal(t["theta"][:9], f["theta"][:9])
        e = d[key + "_bt_exchange"]
        assert e["theta"][6:8] == d[f"D1_bt10_{1-j}_truth"]["theta"][6:8]
        np.testing.assert_allclose(at(t)[:, :, 0], t["xhi"][:, 2:12], atol=1e-7)
        a = compare(d[key + "_neutral"], t, like)
        assert a["neutral_pass"] and not a["history_pass"]
        with pytest.raises(AssertionError):
            compare(dict(f, seed=f["seed"][::-1]), t, like)
    assert not compare(d["D1_bt10_1_fixed"], d["D1_bt10_1_truth"], like)["observed_ok"]


def test_native_report_and_table(like):
    from thermal_table import rows
    from products import PAPER

    result = report(like)
    saved = json.loads((QA / "thermal_audit.json").read_text())
    assert result["archives"] == saved["archives"]
    assert rows(result) == (PAPER / "thermal_matches.tex").read_text()
    assert all(max(v.values()) < 1e-6 for v in result["anchor_max_abs"].values())
    b = result["bt3"]
    case = b["D1_bt3_1_truth"]
    assert case["low"] == pytest.approx(case["shared"] + case["unpaired"])
    assert case["unpaired"] == pytest.approx(84.46, abs=0.02)
    assert case["low"] == pytest.approx(140.13, abs=0.05)
    assert b["D1_bt3_1_bright"]["low"] < 1 and b["D1_bt3_1_hard"]["low"] > 400
    for key, t in result["targets"].items():
        assert t["best"] == saved["targets"][key]["best"] and t["count"] > 0
        selected = t["rows"][t["best"]]
        assert (
            selected["history_pass"] and selected["common_distance"] < t["rows"]["fixed"]["common_distance"]
        )
        assert len(t["repeat"]) == 2
        assert len(set(s for r in t["repeat"] for s in r["seeds"]) | {2026121241, 2026121242}) == 6
        for v in [*t["rows"].values(), *t["repeat"]]:
            assert v["history_pass"] == (
                v["observed_ok"] and v["rms"][0] <= 0.02 and max(v["rms"][1:3]) <= 0.05
            )
            assert sum(v["d2_by_z"]) == pytest.approx(v["common_distance"] ** 2)
            assert set(v["coeval_stages"]) == {"0.25", "0.5", "0.75"}
            np.testing.assert_allclose(np.sqrt(np.mean(np.square(v["by_z"]), axis=0)), v["rms"])


def test_common_weights_and_native_normalization(like):
    d = records()
    pl = d["D1_bt10_0_spatial"]
    bt = d["D1_bt10_0_truth"]
    r = compare(pl, bt, like)
    mock = bt["ps"].mean(0)
    pred = pl["ps"].mean(0)
    fixed = like.ref["sigma_obs"] ** 2
    base = fixed + (0.2 * mock) ** 2
    changed = fixed + (0.2 * pred) ** 2
    delta = (pred - mock) ** 2
    expected = -0.5 * (delta / changed + np.log(changed / base)).sum()
    assert r["normalized_21cm_delta"] == pytest.approx(expected)
    assert r["common_distance_no_floor"] ** 2 == pytest.approx((delta / base).sum())
    assert r["common_distance"] ** 2 == pytest.approx((delta / (base + like.model.oof_bin_floor**2)).sum())
    assert r["common_distance"] < r["common_distance_no_floor"]
    assert (
        r["history_pass"] and not compare(d["D1_bt10_1_spatial"], d["D1_bt10_1_truth"], like)["history_pass"]
    )


def test_archived_phase_order_and_grid(tmp_path):
    from products import INPUTS
    from thermal_audit import read

    with np.load(INPUTS / "cross_pairs.npz") as f:
        values = dict(f)
    (tmp_path / "cross_sources.json").write_bytes((INPUTS / "cross_sources.json").read_bytes())
    values["seed"][2] = values["seed"][2, ::-1]
    np.savez_compressed(tmp_path / "cross_pairs.npz", **values)
    with pytest.raises(AssertionError):
        read("cross", CROSS, tmp_path)
    values["seed"][2] = values["seed"][0]
    values["z"][1] = values["z"][0]
    np.savez_compressed(tmp_path / "cross_pairs.npz", **values)
    with pytest.raises(ValueError, match="grid"):
        read("cross", CROSS, tmp_path)
