"""Particle pilot normalization, phase matching and conservative resolution checks."""
import json
import struct

import numpy as np
import pytest
from scipy.fft import rfftn

from halo_audit import comparison, report, snapshot
from halo_plan import PLAN, SPECTRA, design
from halo_table import rows
from halo_worker import noise, reduce_snapshot
from products import PAPER, QA


def test_halo_sigma8_and_break():
    assert json.loads(PLAN.read_text()) == design()
    with np.load(SPECTRA) as f:
        k = f["k_h_mpc"]
        u = 8 * k
        w = 3 * (np.sin(u) - u * np.cos(u)) / u**3
        for name in ("PL", "BT10"):
            variance = np.trapezoid(k**2 * f[name] * w**2, k) / (2 * np.pi**2)
            assert np.sqrt(variance) == pytest.approx(0.815, abs=2e-6)
        shape = f["BT10"] / f["PL"]
        np.testing.assert_allclose(shape / shape[0], np.maximum(k / 10, 1) ** (2.5 - 0.968), rtol=1e-10)
        assert shape[0] < 1


def test_retained_fourier_modes_are_identical():
    draws = []
    for n in (24, 32):
        w, coeff = noise(111, n, 5, 2 * np.pi, base=16)
        m = np.arange(-5, 6)
        back = rfftn(w, norm="ortho")
        np.testing.assert_allclose(back[np.ix_(m, m, np.arange(6))], coeff, atol=2e-14)
        assert abs(back[0, 0, 0]) < 1e-12
        assert np.max(abs(back[6:-5])) < 1e-12
        draws.append(coeff)
    np.testing.assert_array_equal(*draws)
    assert not np.array_equal(draws[0], noise(112, 24, 5, 2 * np.pi, base=16)[1])
    with pytest.raises(ValueError):
        noise(111, 8, 4, 2 * np.pi, base=16)


def test_periodic_fof_and_mass_accounting(tmp_path):
    # Two cells on each axis. Group 1 straddles the box boundary.
    path = tmp_path / "toy.bin"
    fof = tmp_path / "toy.bin.fof.bin"
    xyz = np.array(
        [
            [0.99, 0.25, 0.25],
            [0.01, 0.25, 0.25],
            [0.04, 0.24, 0.25],
            [0.73, 0.75, 0.75],
            [0.77, 0.75, 0.75],
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
        ],
        dtype="<f8",
    )
    path.write_bytes(struct.pack("<Q2d", 8, 1.0, 0.1) + xyz.tobytes())
    ids = np.array([1, 1, 1, 2, 2, 2147483647, 2147483647, 2147483647], dtype="<i8")
    fof.write_bytes(struct.pack("<4Q3d", 8, 2, 3, 2, 1.0, 0.1, 0.1) + ids.tobytes())
    p = dict(min_group=2, length_hmpc=1.0, h=1.0, link_ratio=0.2, cells=2, thresholds_msun=[2.0, 3.0])
    c = dict(grid=2)
    v = reduce_snapshot(path, 9.0, p, c, 1.0)
    assert v["centers"][0, 0] < 0.02
    assert v["bound"][1, 0] == 2 and v["bound"][1, 4] == 1
    r = snapshot(p, c, dict(particle_mass=1.0), v)
    assert [a["halos"] for a in r] == [2, 1]
    assert [a["fcoll"] for a in r] == [5 / 8, 3 / 8]
    v["bound"][0, 0] -= 1
    with pytest.raises(ValueError):
        snapshot(p, c, dict(particle_mass=1.0), v)
    with pytest.raises(AssertionError):
        reduce_snapshot(path, 10.0, p, c, 1.0)


def test_enhancement_gate_and_sparse_denominators():
    a = {k: dict(particles_at_cut=64, halos=100, fcoll=0.01) for k in ("PL", "BT10")}
    assert comparison(a, a)["decision"] == "pass"
    # Each abundance is within 10%, while their ratio changes by 22%.
    b = {k: dict(a[k], halos=n) for k, n in zip(a, [90, 110])}
    assert comparison(a, b)["decision"] == "fail"
    b["PL"]["halos"] = 0
    result = comparison(a, b)
    assert result["decision"] == "sparse" and result["ratios"]["enhancement_halos"] is None


def test_frozen_halo_receipt():
    audit = report()
    published = json.loads((QA / "halo_pilot.json").read_text())
    assert audit["sources_sha"] == published["sources_sha"]
    assert len(audit["runs"]) == 16
    assert len(audit["thresholds"]) == 6
    assert audit["thresholds"] == published["thresholds"]
    assert rows(audit) == (PAPER / "halo_thresholds.tex").read_text()
    assert [r["decision"] for r in audit["thresholds"]] == ["pass", "pass", "sparse", "pass", "pass", "pass"]
    assert [r["lower_cutoff"]["decision"] for r in audit["thresholds"]] == [
        "pass",
        "pass",
        "fail",
        "pass",
        "pass",
        "pass",
    ]
    for r in audit["thresholds"]:
        assert len(r["cutoff_changes"]) == 4
        if r["mass"] == 1e8:
            assert all(1.33 < s["ratios"]["enhancement_halos"] < 1.48 for s in r["cutoff_changes"])
        assert sum(s["initial"] for s in r["cutoff_changes"]) == 1
    for arm in audit["runs"].values():
        for z in ("z10", "z8"):
            assert np.all(np.diff([s["halos"] for s in arm[z]]) <= 0)
            assert all(0 <= s["fcoll"] <= 1 for s in arm[z])
