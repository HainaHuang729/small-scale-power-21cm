import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import spherical_jn

from chain_diagnostics import convergence, diagnostics, prior_errors, split_rhat
from compute_10d_dual_prior import K_GRID, NORM_CALC, NS_PL, _eisenstein_hu_transfer, log10_pk_ratio
from power_projection import assemble, projection
from products import INPUTS, PAPER, QA, ROOT, checked
from qa_audit_merged import audit, audit_compiled


@pytest.mark.parametrize("kp,ms", [(1.0, 4.0), (3.0, 2.0), (5.0, 0.5), (13.254, 3.47), (30.0, 0.968)])
def test_direct_top_hat_quadrature(kp, ms):
    # Integrate on an independent dense grid using the spherical Bessel function.
    k = np.geomspace(1.0e-9, 350 / 8, 260001)
    shape = np.maximum(1.0, k / kp) ** (ms - NS_PL)
    integrand = k ** (2 + NS_PL) * (_eisenstein_hu_transfer(k) * 3 * spherical_jn(1, 8 * k) / (8 * k)) ** 2
    expected = np.log10(np.trapezoid(integrand, k) / np.trapezoid(integrand * shape, k))
    assert NORM_CALC.log10_amp_ratio(kp, ms) == pytest.approx(expected, abs=1e-8)


def test_normalization_limit_units_and_sign():
    assert np.all(log10_pk_ratio(K_GRID, np.array([1.0, 10.0, 30.0]), np.full(3, NS_PL)) == 0)
    y = log10_pk_ratio(np.array([1.0, 2.0, 3.0, 6.0]), np.array([3.0]), np.array([2.0]))[0]
    assert y[0] == y[1] == y[2] < 0 and y[3] > 0
    assert y[3] - y[0] == pytest.approx((2 - NS_PL) * np.log10(2))
    with pytest.raises(ValueError):
        NORM_CALC.log10_amp_ratio(0.9, 1.0)
    k = np.geomspace(1.0e-8, 350 / 8, 150000)
    p = NORM_CALC.pl_mpc3(k) * 0.678**3
    assert np.trapezoid(p * k**2 * (3 * spherical_jn(1, 8 * k) / (8 * k)) ** 2, k) / (
        2 * np.pi**2
    ) == pytest.approx(0.815**2, rel=1e-6)


def test_power_bands():
    data, summary = assemble()
    np.testing.assert_allclose(data["k_Mpc_inv"], 0.678 * K_GRID)
    assert len(summary["repeats"]) == 2
    for name, v in data.items():
        if name.endswith("_log10_ratio"):
            assert np.all(np.diff(v, axis=0) >= 0)
            np.testing.assert_allclose(
                data[name.removesuffix("log10_ratio") + "P_Mpc3"], 10**v * data["P_PL_Mpc3"]
            )
    assert np.any(data["above_IC_Nyquist"]) and not np.all(data["above_IC_Nyquist"])
    with pytest.raises(ValueError):
        projection(np.empty((0, 10)), False)


def test_failed_and_absent_diagnostics():
    report = json.loads((QA / "mf10d_v3_norm_mcmc_pl.json").read_text())
    recomputed = json.loads((QA / "ordered_chain_diagnostics.json").read_text())["pl_10d"]
    assert convergence(report, recomputed)["chain_gate_pass"]
    for k, v in [
        ("convergence_established", False),
        ("max_Rhat", 1.011),
        ("min_len_over_walker_iat", 49.0),
        ("min_len_over_ensemble_iat", None),
        ("likelihood_mode", "legacy"),
    ]:
        assert not convergence({**report, k: v}, recomputed)["chain_gate_pass"]
    for r in ({}, {"max_Rhat": None}, {"max_Rhat": np.nan}):
        assert not convergence(report, r)["chain_gate_pass"]
    assert not convergence({}, recomputed)["chain_gate_pass"]
    with pytest.raises(ValueError):
        split_rhat(np.ones((100, 2)))


def test_tail_and_mixing_are_distinct():
    archive = json.loads((QA / "prd_horizon_8pt_10d_summary.json").read_text())
    assert {k for k, r in archive.items() if not r["convergence"]["chain_gate_pass"]} == {
        "rt_5_0p5",
        "bt_20_3p0",
    }
    assert not archive["bt3_10d"]["convergence"]["tail_precision_pass"]
    for name in ("log_uniform_kp_native", "uniform_kp_reweighted"):
        a = archive["bt3_10d"][name]
        assert a["nonblue_draws"] == 0 and a["bf_blue_vs_nonblue"] is None
        assert archive["pl_10d"][name]["truth_2d_hpd_containment"] is None
        b = archive["bt10_10d"][name]
        p = b["p_ms_gt_0p968"]
        assert b["bf_blue_vs_nonblue"] == pytest.approx(p / (1 - p) * (0.968 - 0.5) / (4 - 0.968), rel=2e-4)
    raw = np.ones((48, 2, 3, 10))
    assert prior_errors(raw, np.ones(raw.shape[:-1]))["log_interval_bf_mcse"] is None


@pytest.mark.parametrize("entry", ["compute_10d_dual_prior", "compute_8pt_horizon_summary", "rebuild"])
def test_missing_inputs_do_not_destroy_existing_files(tmp_path, entry):
    flag = "--inputs" if entry == "rebuild" else "--chains"
    out = tmp_path / "dest"
    out.mkdir()
    name = out / ("prd_horizon_8pt_10d_summary.json" if "8pt" in entry else "mf10d_physics_summary.json")
    name.write_text("existing")
    proc = subprocess.run(
        [
            sys.executable,
            PAPER / "scripts" / (entry + ".py"),
            flag,
            tmp_path / "empty",
            "--out",
            name if "dual" in entry else out,
        ],
        cwd=tmp_path,
        capture_output=True,
    )
    assert proc.returncode and b"Missing required artifact" in proc.stderr
    assert name.read_text() == "existing" and list(out.iterdir()) == [name]


def test_bad_hash_and_flat_chain(tmp_path):
    f = tmp_path / "flat.npz"
    np.savez(f, chain=np.zeros((240, 10)), step=240, thin=1, burnin=24)
    with pytest.raises(ValueError, match="SHA-256"):
        checked(tmp_path, {f.name: "invalid"})
    with pytest.raises(ValueError, match="flattened"):
        diagnostics(f, None)


def test_frozen_inputs_and_figure_receipts():
    hashes = json.loads((PAPER / "artifacts.json").read_text())
    checked(ROOT, hashes["repository"])
    checked(INPUTS, hashes["inputs"])
    items = audit(PAPER)
    assert [(i["label"], i["filename"]) for i in items] == [
        ("fig:setup", "fig_park_setup.pdf"),
        ("fig:attribution", "fig_park_attribution.pdf"),
        ("fig:corner", "fig_park_10d_corner.pdf"),
        ("fig:kpms_pk", "fig_park_kpms_pk.pdf"),
        ("fig:native", "fig_park_native_noise.pdf"),
        ("fig:thermal", "fig_thermal_match.pdf"),
    ]
    for item, width in zip(items, (168, 80, 168, 168, 144, 140), strict=True):
        receipt = PAPER / "qa" / Path(item["filename"]).with_suffix(".pdf_audit.json")
        stats = json.loads(receipt.read_text())
        assert stats["minimum_found_pt"] >= stats["minimum_required_pt"] == 7
        assert stats["width_mm"] == pytest.approx(width, abs=0.01)
    audit_compiled(PAPER / "manuscript_prd.pdf", PAPER, items)
